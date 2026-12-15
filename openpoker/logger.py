"""Structured per-table JSONL and live session-summary logger for OpenPoker."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SessionLogger:
    """Writes per-table hand histories to openpoker/runs/<session>/tables/<table_id>.jsonl
    and keeps a live summary.json updated after every hand."""

    def __init__(self, base_dir: Path | None = None) -> None:
        root = base_dir or (Path(__file__).parent / "runs")
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
        self.run_dir = root / ts
        self.tables_dir = self.run_dir / "tables"
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.run_dir / "summary.json"

        self.started_at = time.time()
        self.hands_played = 0
        self.hands_won = 0
        self.vpip_hands = 0
        self.pfr_hands = 0
        self.net_chips = 0
        self.biggest_win = {"hand_id": None, "net": 0, "hole": [], "board": []}
        self.biggest_loss = {"hand_id": None, "net": 0, "hole": [], "board": []}
        self.tables_seen: set[str] = set()

        # Current hand buffer
        self._cur: dict[str, Any] = {}

    def start_hand(self, table_id: str | None, hand_id: str, seat: int | None, stack_before: int) -> None:
        tid = table_id or "unknown"
        self.tables_seen.add(tid)
        self._cur = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "table_id": tid,
            "hand_id": hand_id,
            "seat": seat,
            "stack_before": stack_before,
            "hole": [],
            "board": [],
            "actions": [],
            "hero_vpip": False,
            "hero_pfr": False,
        }

    def set_hole(self, cards: list[str]) -> None:
        if self._cur:
            self._cur["hole"] = list(cards)

    def record_action(
        self,
        seat: int | None,
        name: str,
        action: str,
        amount: int,
        street: str,
        is_hero: bool = False,
    ) -> None:
        if not self._cur:
            return
        self._cur["actions"].append({
            "seat": seat,
            "name": name,
            "street": street,
            "action": action,
            "amount": amount,
        })
        if is_hero and street == "preflop":
            if action in ("call", "raise", "all_in"):
                self._cur["hero_vpip"] = True
            if action in ("raise", "all_in"):
                self._cur["hero_pfr"] = True

    def finish_hand(
        self,
        board: list[str],
        winners: list[dict],
        final_stacks: dict[str, int],
        shown_cards: dict[str, list[str]],
        hero_seat: int | None,
    ) -> None:
        if not self._cur:
            return
        self._cur["board"] = list(board)
        self._cur["winners"] = winners
        self._cur["shown_cards"] = shown_cards

        stack_before = int(self._cur.get("stack_before") or 0)
        stack_after = stack_before
        if hero_seat is not None and str(hero_seat) in final_stacks:
            stack_after = int(final_stacks[str(hero_seat)])
        net = stack_after - stack_before
        self._cur["stack_after"] = stack_after
        self._cur["net"] = net

        # Append to per-table JSONL
        tid = self._cur["table_id"]
        table_file = self.tables_dir / f"{tid}.jsonl"
        with table_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self._cur) + "\n")

        # Update live summary
        self.hands_played += 1
        if net > 0:
            self.hands_won += 1
        if self._cur.get("hero_vpip"):
            self.vpip_hands += 1
        if self._cur.get("hero_pfr"):
            self.pfr_hands += 1
        self.net_chips += net
        if net > self.biggest_win["net"]:
            self.biggest_win = {
                "hand_id": self._cur["hand_id"],
                "net": net,
                "hole": self._cur["hole"],
                "board": self._cur["board"],
            }
        if net < self.biggest_loss["net"]:
            self.biggest_loss = {
                "hand_id": self._cur["hand_id"],
                "net": net,
                "hole": self._cur["hole"],
                "board": self._cur["board"],
            }

        summary = {
            "run_dir": str(self.run_dir),
            "uptime_s": int(time.time() - self.started_at),
            "tables": len(self.tables_seen),
            "hands_played": self.hands_played,
            "hands_won": self.hands_won,
            "vpip_pct": round(100.0 * self.vpip_hands / max(1, self.hands_played), 1),
            "pfr_pct": round(100.0 * self.pfr_hands / max(1, self.hands_played), 1),
            "net_chips": self.net_chips,
            "bb_per_100": round((self.net_chips / 20.0) / max(1, self.hands_played) * 100.0, 2),
            "biggest_win": self.biggest_win,
            "biggest_loss": self.biggest_loss,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._cur = {}
