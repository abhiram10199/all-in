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
import uuid
from pathlib import Path

import websockets

from holdem_bot import HoldemBot
from logger import SessionLogger

WS_URL = os.environ.get("OPEN_POKER_WS_URL", "wss://openpoker.ai/ws")
BUY_IN = int(os.environ.get("OPEN_POKER_BUY_IN", "2000"))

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

    async def send(self, ws, payload: dict) -> None:
        await ws.send(json.dumps(payload))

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
            log.info("Connected as %s (agent_id=%s)", self.hero_name, msg.get("agent_id"))
            await self.send(ws, {"type": "join_lobby", "buy_in": BUY_IN})
            await self.send(ws, {"type": "set_auto_rebuy", "enabled": True})

        elif t == "lobby_joined":
            log.info("In lobby (position=%s, wait=%s)", msg.get("position"), msg.get("estimated_wait"))

        elif t == "table_joined":
            self.table_id = msg.get("table_id")
            self.hero_seat = msg.get("seat")
            self.seats = {p["seat"]: p for p in msg.get("players", [])}
            log.info("Joined table %s at seat %s", self.table_id, self.hero_seat)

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
            log.info("Busted at table! Requesting rebuy (or rejoining lobby if chips remain)...")
            await self.send(ws, {"type": "rebuy", "amount": 0})

        elif t == "rebuy_confirmed":
            log.info("Rebuy confirmed (balance=%s), rejoining lobby", msg.get("chip_balance"))
            await self.send(ws, {"type": "join_lobby", "buy_in": BUY_IN})

        elif t in ("table_closed", "season_ended"):
            log.info("Event %s received, rejoining lobby", t)
            self.table_id = None
            await self.send(ws, {"type": "join_lobby", "buy_in": BUY_IN})

        elif t == "action_rejected":
            log.warning("Action rejected: code=%s reason=%s", msg.get("code"), msg.get("reason"))

        elif t == "error":
            code = msg.get("code")
            log.error("Server error: code=%s message=%s", code, msg.get("message"))
            if code == "already_seated" and msg.get("table_id"):
                self.table_id = msg["table_id"]
                await self.send(ws, {"type": "resync_request", "table_id": self.table_id})
            elif code == "cannot_rebuy":
                log.info("Still have off-table chips; rejoining lobby...")
                await self.send(ws, {"type": "join_lobby", "buy_in": BUY_IN})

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
