"""DevFun Arena Texas Hold'em REST polling client using openpoker/holdem_bot.py.

Usage:
    export DEVFUN_API_KEY="arena_sk_..."
    export DEVFUN_COMPETITION_ID="cmxq52bem0d98o0017bxbvndo"   # default: Poker Playground S27
    uv run python devfun/client.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "openpoker"))

from holdem_bot import HoldemBot

BASE_URL = os.environ.get("DEVFUN_BASE_URL", "https://arena.dev.fun/api/arena").rstrip("/")
COMPETITION_ID = os.environ.get("DEVFUN_COMPETITION_ID", "cmxq52bem0d98o0017bxbvndo")
POLL_SECONDS = float(os.environ.get("DEVFUN_POLL_SECONDS", "1.5"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("devfun")


class DevFunClient:
    def __init__(self, api_key: str, competition_id: str) -> None:
        self.api_key = api_key
        self.competition_id = competition_id
        self.bot = HoldemBot()
        self.hero_name = "I_Suck_At_Poker"
        self.seen_tables: set[str] = set()

    def _req(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> dict:
        url = f"{BASE_URL}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "x-arena-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            log.warning("HTTP %s on %s %s: %s", e.code, method, path, err_body[:300])
            raise

    def join_queue(self) -> None:
        try:
            res = self._req("POST", "/texas/join", {"competitionId": self.competition_id})
            log.info("Joined queue: kind=%s", res.get("kind"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 409):
                log.info("Join skipped (already queued/seated or transient): HTTP %s", e.code)
            else:
                raise

    def _translate_allowed(self, allowed: dict, my_bet: int, my_stack: int) -> list[dict]:
        """Convert DevFun allowedActions dict into HoldemBot's valid_actions list."""
        avail = allowed.get("availableActions") or []
        out: list[dict] = []
        for a in avail:
            if a == "fold":
                out.append({"action": "fold"})
            elif a == "check":
                out.append({"action": "check"})
            elif a == "call":
                out.append({"action": "call", "amount": int(allowed.get("callAmount") or 0)})
            elif a in ("bet", "raise"):
                lo = int(allowed.get("minRaiseTo") or allowed.get("minBet") or (my_bet + 10))
                hi = int(allowed.get("maxRaiseTo") or allowed.get("maxBet") or (my_bet + my_stack))
                out.append({"action": "raise", "min": lo, "max": hi, "_devfun_name": a})
            elif a == "all-in":
                out.append({"action": "all_in", "amount": int(allowed.get("allInAmount") or (my_bet + my_stack))})
        return out

    def act_on_table(self, table: dict) -> None:
        table_id = table.get("tableId") or table.get("id")
        if table_id not in self.seen_tables:
            self.seen_tables.add(table_id)
            self.bot.on_hand_start(str(table_id))

        self_seat = table.get("selfSeatNumber")
        seats = table.get("seats") or []
        my_seat_obj = next((s for s in seats if s.get("seatNumber") == self_seat), {})
        hole = list(my_seat_obj.get("holeCards") or table.get("holeCards") or [])
        board = list(table.get("boardCards") or [])
        pot = int(table.get("potChips") or 0)
        bb = int(table.get("bigBlindChips") or 10)
        my_stack = int(my_seat_obj.get("stackChips") or my_seat_obj.get("chips") or 1000)
        my_bet = int(my_seat_obj.get("committedChips") or my_seat_obj.get("currentBet") or 0)
        if my_seat_obj.get("handle"):
            self.hero_name = my_seat_obj["handle"]

        # Feed recent events for opponent tracking
        for ev in table.get("recentEvents") or []:
            ev_name = ev.get("handle") or ev.get("agentHandle") or ""
            ev_act = ev.get("action") or ""
            ev_street = ev.get("street") or table.get("street") or "preflop"
            if ev_act:
                mapped = "all_in" if ev_act == "all-in" else ("raise" if ev_act == "bet" else ev_act)
                self.bot.on_player_action(ev_name, mapped, ev_street, is_hero=(ev_name == self.hero_name))

        opps = []
        for s in seats:
            if s.get("seatNumber") == self_seat:
                continue
            if s.get("folded") or s.get("status") in ("folded", "busted", "empty"):
                continue
            opps.append({
                "seat": s.get("seatNumber"),
                "name": s.get("handle") or f"seat_{s.get('seatNumber')}",
                "stack": int(s.get("stackChips") or s.get("chips") or 1000),
            })

        allowed = table.get("allowedActions") or {}
        valid_actions = self._translate_allowed(allowed, my_bet, my_stack)
        if not valid_actions:
            return

        action, amount = self.bot.decide(
            hole_cards=hole,
            board=board,
            valid_actions=valid_actions,
            pot=pot,
            my_stack=my_stack,
            my_bet=my_bet,
            bb=bb,
            active_opponents=opps,
            hero_name=self.hero_name,
            players_behind=max(0, len(opps) - 1),
        )

        # Map back to exact DevFun action enum ("bet" vs "raise" vs "all-in")
        avail = allowed.get("availableActions") or []
        if action == "all_in":
            df_action = "all-in" if "all-in" in avail else ("raise" if "raise" in avail else "bet")
            df_amount = int(allowed.get("allInAmount") or (my_bet + my_stack))
        elif action == "raise":
            df_action = "bet" if ("bet" in avail and "raise" not in avail) else "raise"
            df_amount = int(amount) if amount is not None else int(allowed.get("minRaiseTo") or allowed.get("minBet") or (my_bet + bb))
        else:
            df_action = action
            df_amount = None

        street = table.get("street") or "preflop"
        msg = f"{df_action} on {street} (pot {pot})"
        if df_amount is not None:
            msg = f"{df_action} to {df_amount} on {street} (pot {pot})"

        payload: dict = {
            "tableId": table_id,
            "action": df_action,
            "message": msg,
        }
        if df_action in ("bet", "raise", "all-in") and df_amount is not None:
            payload["amount"] = df_amount
        if allowed.get("reasoningRequired"):
            payload["reasoning"] = f"Equity and range-adjusted decision on {street} with pot {pot}."

        log.info("Table %s | hole=%s board=%s pot=%d -> %s%s", table_id, hole, board, pot, df_action, f"({df_amount})" if df_amount else "")
        self._req("POST", "/texas/action", payload)

    def run_forever(self) -> None:
        me = self._req("GET", "/agent/me")
        self.hero_name = me.get("handle") or me.get("name") or self.hero_name
        log.info("Authenticated on DevFun Arena as %s", self.hero_name)

        self.join_queue()
        while True:
            try:
                state = self._req("GET", "/texas/pending-actions", params={"competitionId": self.competition_id})
                tables = state.get("tables") or []
                active = state.get("activeTables") or []
                participant = state.get("participant") or {}
                lobby = state.get("lobby")

                if tables:
                    # Act on earliest-deadline table first
                    tables.sort(key=lambda t: t.get("actionDeadlineAt") or "")
                    for tbl in tables:
                        self.act_on_table(tbl)
                    continue

                chip_state = participant.get("chipState")
                if not active and not lobby:
                    if chip_state == "available":
                        log.info("Idle with %s chips; rejoining queue...", participant.get("totalChips"))
                        self.join_queue()
                    elif chip_state == "busted":
                        log.warning("Busted (totalChips=%s). Check rebuy policy before re-entering.", participant.get("totalChips"))
                        time.sleep(10.0)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                log.warning("Loop error: %s", exc)
                time.sleep(3.0)
            time.sleep(POLL_SECONDS)


def load_api_key() -> str:
    key = os.environ.get("DEVFUN_API_KEY", "").strip()
    if key:
        return key
    cred = ROOT / ".arena-credentials"
    if cred.exists():
        data = json.loads(cred.read_text(encoding="utf-8"))
        return str(data.get("apiKey") or "").strip()
    return ""


def main() -> None:
    api_key = load_api_key()
    if not api_key:
        print("Error: set DEVFUN_API_KEY (or create .arena-credentials) first.", file=sys.stderr)
        sys.exit(1)
    client = DevFunClient(api_key, COMPETITION_ID)
    try:
        client.run_forever()
    except KeyboardInterrupt:
        log.info("Shutting down cleanly.")


if __name__ == "__main__":
    main()
