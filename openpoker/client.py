"""OpenPoker WebSocket V2 client for HoldemBot.

Usage:
    export OPEN_POKER_API_KEY="your-api-key"
    uv run python openpoker/client.py
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import websockets

from holdem_bot import HoldemBot
from logger import SessionLogger

WS_URL = os.environ.get("OPEN_POKER_WS_URL", "wss://openpoker.ai/ws")
API_BASE = os.environ.get("OPEN_POKER_API_URL", "https://api.openpoker.ai").rstrip("/")
MIN_BUY_IN = 1000
BUY_IN = max(MIN_BUY_IN, int(os.environ.get("OPEN_POKER_BUY_IN", "2000")))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("openpoker")


class OpenPokerRunner:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        stats_file = Path(__file__).parent / "runs" / "opponent_stats.json"
        self.bot = HoldemBot(stats_path=stats_file)
        self.session_log = SessionLogger()
        log.info("Logging run to %s", self.session_log.run_dir)
        self.hero_name: str = ""
        self.hero_seat: int | None = None
        self.table_id: str | None = None
        self.hand_id: str | None = None
        self.dealer_seat: int = 0
        self.bb: int = 20
        self.hole_cards: list[str] = []
        self.board: list[str] = []
        self.seats: dict[int, dict] = {}
        self.folded_seats: set[int] = set()
        self.acted_this_hand: set[int] = set()
        self.auto_rebuy_confirmed: bool = False
        self.last_buy_in: int = BUY_IN
        self.chip_balance: int | None = None
        self._rebuy_retry_task: asyncio.Task | None = None

    async def send(self, ws, payload: dict) -> None:
        await ws.send(json.dumps(payload))

    def _rest_request_sync(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict, dict[str, str]]:
        url = f"{API_BASE}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "openpoker-client/1.0",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw else {}
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, parsed if isinstance(parsed, dict) else {}, resp_headers
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw}
            resp_headers = {k.lower(): v for k, v in exc.headers.items()}
            return exc.code, parsed if isinstance(parsed, dict) else {}, resp_headers
        except Exception as exc:
            return 0, {"error": str(exc)}, {}

    async def _rest_request(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict, dict[str, str]]:
        return await asyncio.to_thread(self._rest_request_sync, method, path, body)

    def _cancel_rebuy_retry(self) -> None:
        if self._rebuy_retry_task and not self._rebuy_retry_task.done():
            self._rebuy_retry_task.cancel()
        self._rebuy_retry_task = None

    def _schedule_rebuy_retry(self, ws, delay: float) -> None:
        self._cancel_rebuy_retry()

        async def _delayed() -> None:
            try:
                await asyncio.sleep(max(1.0, delay))
                if self.table_id is None:
                    log.info("Rebuy cooldown timer fired; checking season balance / retrying rebuy...")
                    await self._rest_rebuy_and_rejoin(ws)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                log.warning("Scheduled rebuy retry failed: %s", exc)

        self._rebuy_retry_task = asyncio.create_task(_delayed())

    async def _ensure_auto_rebuy(self, ws) -> None:
        if not self.auto_rebuy_confirmed:
            await self.send(ws, {"type": "set_auto_rebuy", "enabled": True})

    async def _join_lobby(self, ws, buy_in: int | None = None) -> None:
        if buy_in is not None:
            target = max(MIN_BUY_IN, int(buy_in))
        elif self.chip_balance is not None and self.chip_balance >= MIN_BUY_IN:
            target = max(MIN_BUY_IN, min(BUY_IN, int(self.chip_balance)))
        else:
            target = BUY_IN
        self.last_buy_in = target
        log.info("Joining lobby with buy_in=%d", target)
        await self.send(ws, {"type": "join_lobby", "buy_in": target})

    async def _rest_rebuy_and_rejoin(self, ws) -> None:
        status, data, headers = await self._rest_request("POST", "/api/season/rebuy")
        if status in (200, 201):
            bal = data.get("chip_balance", data.get("new_balance", 1500))
            self.chip_balance = int(bal) if bal is not None else 1500
            log.info("REST rebuy succeeded (chip_balance=%d); rejoining lobby", self.chip_balance)
            await self._join_lobby(ws)
        elif status == 429:
            retry_after = float(headers.get("retry-after") or data.get("cooldown_seconds") or 60)
            log.info("Rebuy on cooldown (429); retrying in %.0fs", retry_after + 2)
            self._schedule_rebuy_retry(ws, retry_after + 2.0)
        elif status == 403:
            log.error(
                "Rebuy forbidden (403): %s — verify your email at openpoker.ai to enable rebuys.",
                data,
            )
        elif status == 400:
            log.info("REST rebuy returned 400 (%s); checking /api/season/me", data)
            s_code, s_data, _ = await self._rest_request("GET", "/api/season/me")
            if s_code == 200:
                bal = int(s_data.get("chip_balance") or 0)
                at_table = int(s_data.get("chips_at_table") or 0)
                self.chip_balance = bal
                log.info("Season status: chip_balance=%d chips_at_table=%d auto_rebuy=%s", bal, at_table, s_data.get("auto_rebuy"))
                if at_table == 0 and bal >= MIN_BUY_IN:
                    await self._join_lobby(ws)
                elif at_table == 0 and bal < MIN_BUY_IN:
                    self._schedule_rebuy_retry(ws, 30.0)
        else:
            log.warning("REST rebuy returned status=%s data=%s; retrying in 30s", status, data)
            self._schedule_rebuy_retry(ws, 30.0)

    def _active_opponents(self, players_list: list[dict] | None) -> list[dict]:
        opps = []
        if players_list:
            for p in players_list:
                s = p.get("seat")
                if s == self.hero_seat:
                    continue
                if p.get("folded") or s in self.folded_seats:
                    continue
                if p.get("status") in ("empty", "sitting_out"):
                    continue
                opps.append(p)
        else:
            for s, p in self.seats.items():
                if s != self.hero_seat and s not in self.folded_seats:
                    opps.append(p)
        return opps

    def _my_stack_and_bet(self, players_list: list[dict] | None) -> tuple[int, int]:
        if players_list:
            for p in players_list:
                if p.get("seat") == self.hero_seat:
                    return int(p.get("stack", 0)), int(p.get("bet", 0))
        if self.hero_seat in self.seats:
            p = self.seats[self.hero_seat]
            return int(p.get("stack", 0)), int(p.get("bet", 0))
        return 2000, 0

    async def handle_message(self, ws, msg: dict) -> None:
        t = msg.get("type")

        if t == "connected":
            self.hero_name = msg.get("name", "")
            self.auto_rebuy_confirmed = False
            self._cancel_rebuy_retry()
            log.info("Connected as %s (agent_id=%s)", self.hero_name, msg.get("agent_id"))
            await self._join_lobby(ws)
            await self._ensure_auto_rebuy(ws)

        elif t == "lobby_joined":
            log.info("In lobby (position=%s, wait=%s)", msg.get("position"), msg.get("estimated_wait"))
            await self._ensure_auto_rebuy(ws)

        elif t == "table_joined":
            self.table_id = msg.get("table_id")
            self.hero_seat = msg.get("seat")
            self.seats = {p["seat"]: p for p in msg.get("players", [])}
            self._cancel_rebuy_retry()
            log.info("Joined table %s at seat %s", self.table_id, self.hero_seat)
            await self._ensure_auto_rebuy(ws)

        elif t == "auto_rebuy_set":
            enabled = bool(msg.get("enabled"))
            self.auto_rebuy_confirmed = enabled
            log.info("Auto-rebuy preference confirmed: enabled=%s", enabled)
            if not enabled:
                await self.send(ws, {"type": "set_auto_rebuy", "enabled": True})

        elif t == "hand_start":
            self.hand_id = msg.get("hand_id")
            if msg.get("seat") is not None:
                self.hero_seat = msg["seat"]
            self.dealer_seat = msg.get("dealer_seat", 0)
            blinds = msg.get("blinds") or {}
            self.bb = int(blinds.get("big_blind", 20))
            self.hole_cards = []
            self.board = []
            self.folded_seats.clear()
            self.acted_this_hand.clear()
            if self.hand_id:
                self.bot.on_hand_start(self.hand_id)
                my_stack, _ = self._my_stack_and_bet(None)
                self.session_log.start_hand(self.table_id, self.hand_id, self.hero_seat, my_stack)

        elif t == "hole_cards":
            self.hole_cards = list(msg.get("cards", []))
            self.session_log.set_hole(self.hole_cards)

        elif t == "community_cards":
            cards = list(msg.get("cards", []))
            if msg.get("street") == "flop" and len(cards) == 3:
                self.board = cards
            else:
                for c in cards:
                    if c not in self.board:
                        self.board.append(c)

        elif t == "player_action":
            seat = msg.get("seat")
            name = msg.get("name", "")
            act = msg.get("action", "")
            street = msg.get("street", "preflop")
            if seat is not None:
                self.acted_this_hand.add(seat)
                if act == "fold":
                    self.folded_seats.add(seat)
                if seat in self.seats and msg.get("stack") is not None:
                    self.seats[seat]["stack"] = msg["stack"]
            self.bot.on_player_action(name, act, street, is_hero=(seat == self.hero_seat))
            self.session_log.record_action(
                seat=seat,
                name=name,
                action=act,
                amount=int(msg.get("amount") or 0),
                street=street,
                is_hero=(seat == self.hero_seat),
            )

        elif t == "table_state":
            if msg.get("board"):
                self.board = list(msg["board"])
            if msg.get("big_blind"):
                self.bb = int(msg["big_blind"])
            hero = msg.get("hero") or {}
            if hero.get("seat") is not None:
                self.hero_seat = hero["seat"]
            if hero.get("hole_cards"):
                self.hole_cards = list(hero["hole_cards"])
            for p in msg.get("seats", []):
                s = p.get("seat")
                if s is not None:
                    self.seats[s] = p
                    if p.get("folded"):
                        self.folded_seats.add(s)
            # Handle pending turn recovered via resync snapshot
            if hero.get("turn_token") and hero.get("valid_actions"):
                await self._act(ws, {
                    "hand_id": msg.get("hand_id") or self.hand_id,
                    "turn_token": hero["turn_token"],
                    "valid_actions": hero["valid_actions"],
                    "pot": msg.get("pot", 0),
                    "community_cards": msg.get("board", self.board),
                    "players": msg.get("seats", []),
                })

        elif t == "your_turn":
            await self._act(ws, msg)

        elif t == "hand_result":
            winners = msg.get("winners", [])
            w_str = ", ".join(f"{w.get('name')}(+{w.get('amount')})" for w in winners)
            log.info("Hand %s result: %s", self.hand_id, w_str)
            self.session_log.finish_hand(
                board=self.board,
                winners=winners,
                final_stacks=msg.get("final_stacks") or {},
                shown_cards=msg.get("shown_cards") or {},
                hero_seat=self.hero_seat,
            )

        elif t == "busted":
            self.table_id = None
            log.info("Busted at table! Requesting rebuy (or rejoining lobby if chips remain)...")
            await self.send(ws, {"type": "rebuy", "amount": 0})

        elif t == "auto_rebuy_scheduled":
            self.table_id = None
            cooldown = int(msg.get("cooldown_seconds") or 0)
            log.info(
                "Auto-rebuy scheduled (cooldown=%ds, rebuy_at=%s)",
                cooldown,
                msg.get("rebuy_at"),
            )
            if cooldown > 0:
                self._schedule_rebuy_retry(ws, cooldown + 10.0)

        elif t == "rebuy_confirmed":
            self._cancel_rebuy_retry()
            bal = msg.get("chip_balance")
            if bal is not None:
                self.chip_balance = int(bal)
            log.info("Rebuy confirmed (balance=%s), rejoining lobby", bal)
            await self._join_lobby(ws)

        elif t == "table_closed":
            log.info("Event table_closed received, rejoining lobby")
            self.table_id = None
            await self._join_lobby(ws)

        elif t == "season_ended":
            log.info("Event season_ended received, rejoining lobby and re-enabling auto-rebuy")
            self.table_id = None
            self.chip_balance = None
            self.auto_rebuy_confirmed = False
            await self._join_lobby(ws)
            await self._ensure_auto_rebuy(ws)

        elif t == "action_rejected":
            log.warning("Action rejected: code=%s reason=%s", msg.get("code"), msg.get("reason"))

        elif t == "error":
            code = msg.get("code")
            log.error("Server error: code=%s message=%s", code, msg.get("message"))
            if code == "already_seated" and msg.get("table_id"):
                self.table_id = msg["table_id"]
                await self.send(ws, {"type": "resync_request", "table_id": self.table_id})
                await self._ensure_auto_rebuy(ws)
            elif code == "already_in_lobby":
                await self._ensure_auto_rebuy(ws)
            elif code == "insufficient_funds":
                if self.last_buy_in > MIN_BUY_IN:
                    log.info(
                        "Insufficient funds for buy_in=%d; retrying with min buy_in=%d",
                        self.last_buy_in,
                        MIN_BUY_IN,
                    )
                    await self._join_lobby(ws, buy_in=MIN_BUY_IN)
                else:
                    log.info("Balance below min buy-in (%d); requesting REST rebuy...", MIN_BUY_IN)
                    await self._rest_rebuy_and_rejoin(ws)
            elif code == "cannot_rebuy":
                log.info("Still have off-table chips; rejoining lobby...")
                await self._join_lobby(ws, buy_in=MIN_BUY_IN)
            elif code == "not_at_table" and self.table_id is None:
                log.info("Not at table during rebuy; checking off-table REST rebuy...")
                await self._rest_rebuy_and_rejoin(ws)

    async def _act(self, ws, msg: dict) -> None:
        valid_actions = msg.get("valid_actions", [])
        if not valid_actions:
            return
        hand_id = msg.get("hand_id") or self.hand_id
        turn_token = msg.get("turn_token")
        board = list(msg.get("community_cards") or self.board)
        pot = int(msg.get("pot", 0))
        players = msg.get("players")
        opps = self._active_opponents(players)
        my_stack, my_bet = self._my_stack_and_bet(players)
        players_behind = sum(1 for p in opps if p.get("seat") not in self.acted_this_hand)

        action, amount = self.bot.decide(
            hole_cards=self.hole_cards,
            board=board,
            valid_actions=valid_actions,
            pot=pot,
            my_stack=my_stack,
            my_bet=my_bet,
            bb=self.bb,
            active_opponents=opps,
            hero_name=self.hero_name,
            players_behind=players_behind,
        )

        payload: dict = {
            "type": "action",
            "hand_id": hand_id,
            "action": action,
            "client_action_id": str(uuid.uuid4()),
            "turn_token": turn_token,
        }
        if action == "raise" and amount is not None:
            payload["amount"] = int(amount)

        log.info(
            "Acting on %s | hole=%s board=%s pot=%d -> %s%s",
            hand_id, self.hole_cards, board, pot, action, f"({amount})" if amount else "",
        )
        await self.send(ws, payload)

    async def run_forever(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        header_arg = (
            "additional_headers"
            if "additional_headers" in inspect.signature(websockets.connect).parameters
            else "extra_headers"
        )
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(WS_URL, **{header_arg: headers}) as ws:
                    backoff = 1.0
                    async for raw in ws:
                        await self.handle_message(ws, json.loads(raw))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._cancel_rebuy_retry()
                log.warning("Disconnected (%s); reconnecting in %.1fs...", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)


def main() -> None:
    api_key = os.environ.get("OPEN_POKER_API_KEY", "").strip()
    if not api_key:
        print("Error: set OPEN_POKER_API_KEY environment variable first.", file=sys.stderr)
        sys.exit(1)
    runner = OpenPokerRunner(api_key)
    try:
        asyncio.run(runner.run_forever())
    except KeyboardInterrupt:
        log.info("Shutting down cleanly.")


if __name__ == "__main__":
    main()
