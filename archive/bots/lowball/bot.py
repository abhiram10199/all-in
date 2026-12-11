"""Lowball bot: exact equity tables, opponent tracking, parameters tuned by self-play."""

import json
import os
import random
from itertools import combinations_with_replacement as cwr
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core on the server

import numpy as np

from allin.bot import Action, Bot

HERE = Path(__file__).parent
_T = np.load(HERE / "tables.npz")
S, E3, E4 = _T["S"], _T["E3"], _T["E4"]
VR = _T["VR"].tolist()
PCT = _T["pct"].tolist()
QS = _T["qs"].tolist()
RANGES = _T["ranges"].tolist()

RANK = {r: i for i, r in enumerate("A23456789TJQK")}
HOLES = list(cwr(range(13), 2))
HI = {h: i for i, h in enumerate(HOLES)}
BI = {n: {b: i for i, b in enumerate(cwr(range(13), n))} for n in (3, 4, 5)}
I = np.array([h[0] for h in HOLES])
J = np.array([h[1] for h in HOLES])
PAIRS = I == J
_full = np.where(PAIRS, 6.0, 16.0) / 1326
_pct = np.array(PCT)
START = _pct - _full / 2  # share of hands better than each class
WIDTH = _full

PARAMS = {
    "shove_bb": 11.0,  # push/fold at or below this many big blinds
    "call_q": 0.30,  # assumed calling range against a shove
    "open_btn": 0.40,  # share of hands opened with one player behind
    "open_decay": 0.30,  # tighter with more players behind
    "open_size": 2.5,
    "limp": 1.2,  # limp hands up to this multiple of the opening range
    "adapt": 0.8,  # open wider into tight players
    "range_mult": 1.2,  # scales a raiser's assumed range
    "size_tight": 0.5,  # bigger raises mean tighter ranges
    "reraise_tight": 0.45,
    "commit": 0.30,  # calling this share of our stack is all-or-nothing
    "call_margin": 0.04,
    "threebet": 0.63,
    "three_size": 3.0,
    "defend_margin": 0.10,
    "mw_pre": 0.85,
    "risk": 0.15,  # extra price on chips at risk (places pay, not chips)
    "range_raiser": 1.4,  # which table range a preflop raiser gets (0 any, 1 top 45%, 2 top 18%)
    "range_caller": 0.8,
    "mw": 0.8,  # equity falls as eq ** (1 + mw * extra opponents)
    "value_eq": 0.60,
    "bet_small": 0.45,
    "bet_big": 0.90,
    "bluff": 0.20,
    "bluff_size": 0.60,
    "aggr_bonus": 1.5,  # bluff more as the preflop raiser
    "bet_disc": 0.60,  # how much a bet lowers our equity on flop and turn
    "river_beta": 0.40,  # share of a range that bets the river
    "river_bluff": 0.12,
    "raise_eq": 0.82,
    "raise_frac": 0.80,
    "post_margin": 0.02,
}
if (HERE / "params.json").exists():
    PARAMS.update(json.loads((HERE / "params.json").read_text()))


def vs_range(h, q):
    """Preflop equity of hole class h against the top q of hands."""
    row = VR[h]
    if q <= QS[0]:
        return row[0]
    for i in range(1, len(QS)):
        if q <= QS[i]:
            w = (q - QS[i - 1]) / (QS[i] - QS[i - 1])
            return row[i - 1] * (1 - w) + row[i] * w
    return row[-1]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class LowBot(Bot):
    def __init__(self, params=None):
        self.p = dict(PARAMS, **(params or {}))
        self.rng = random.Random(random.getrandbits(64))
        # per seat: preflop chances, entered, raised, postflop bets, postflop calls, faced bet, folded to bet
        self.stats = [[0] * 7 for _ in range(6)]
        self.hand = -1
        self.read = 0
        self.seen = set()
        self.street = None
        self.bet_out = False

    # ---------- opponent tracking ----------
    def track(self, s):
        if s.hand_number != self.hand:
            self.hand, self.read, self.seen, self.street, self.bet_out = s.hand_number, 0, set(), None, False
        hist = s.history
        for k in range(self.read, len(hist)):
            m = hist[k]
            if m.street != self.street:
                self.street, self.bet_out = m.street, False
            kind = m.action.kind
            st = self.stats[m.seat]
            if m.street == "preflop":
                if m.seat not in self.seen:
                    self.seen.add(m.seat)
                    st[0] += 1
                    if kind in ("call", "raise"):
                        st[1] += 1
                    if kind == "raise":
                        st[2] += 1
            else:
                if self.bet_out and kind in ("fold", "call", "raise"):
                    st[5] += 1
                    if kind == "fold":
                        st[6] += 1
                if kind == "raise":
                    st[3] += 1
                    self.bet_out = True
                elif kind == "call":
                    st[4] += 1
        self.read = len(hist)

    def vpip(self, i):
        st = self.stats[i]
        return (st[1] + 0.35 * 8) / (st[0] + 8)

    def pfr(self, i):
        st = self.stats[i]
        return (st[2] + 0.20 * 8) / (st[0] + 8)

    def aggr(self, i):
        st = self.stats[i]
        return (st[3] + 0.3 * 8) / (st[3] + st[4] + st[6] + 8)

    def fold_to_bet(self, i):
        st = self.stats[i]
        return (st[6] + 0.45 * 6) / (st[5] + 6)

    # ---------- actions ----------
    @staticmethod
    def passive(s):
        return Action.check() if s.to_call == 0 else Action.fold()

    @staticmethod
    def raise_to(s, amount):
        if s.min_raise_to is None:
            return Action.call()
        amount = int(clip(amount, s.min_raise_to, s.max_raise_to))
        if amount > 0.75 * s.max_raise_to:  # nearly all in anyway
            amount = s.max_raise_to
        return Action.raise_to(amount)

    def act(self, state):
        try:
            self.track(state)
            a, b = RANK[state.hole_cards[0][0]], RANK[state.hole_cards[1][0]]
            h = HI[(a, b) if a <= b else (b, a)]
            if state.street == "preflop":
                return self.preflop(state, h)
            return self.postflop(state, h)
        except Exception:
            return self.passive(state)

    # ---------- preflop ----------
    def preflop(self, s, h):
        p = self.p
        me, bb = s.seat, s.big_blind
        mine = s.stacks[me] + s.bets[me]
        others = [i for i in range(len(s.stacks)) if i != me and s.in_hand[i]]
        if not others:
            return Action.call()
        alive = sum(1 for i in range(len(s.stacks)) if s.stacks[i] > 0 or s.in_hand[i])
        risk = p["risk"] if alive > 2 else 0.0
        eff = min(mine, max(s.stacks[i] + s.bets[i] for i in others))
        eff_bb = eff / bb
        raisers, acted = [], set()
        for m in s.history:
            acted.add(m.seat)
            if m.action.kind == "raise":
                raisers.append(m.seat)
        pc = PCT[h]

        if not raisers:
            behind = [i for i in others if i not in acted and s.stacks[i] > 0]
            if eff_bb <= p["shove_bb"]:
                if self.shove_ev(s, h, others, eff, risk) > 0:
                    return self.raise_to(s, s.max_raise_to or 0)
                return self.passive(s)
            width = p["open_btn"] / (1 + p["open_decay"] * max(0, len(behind) - 1))
            if alive == 2:
                width *= 1.5
            if behind:
                loose = sum(self.vpip(i) for i in behind) / len(behind)
                width *= clip(1 + p["adapt"] * (0.35 - loose), 0.5, 1.5)
            if pc < width:
                limpers = sum(1 for m in s.history if m.action.kind == "call")
                return self.raise_to(s, bb * (p["open_size"] + limpers))
            if pc < width * p["limp"] and s.to_call <= bb:
                return Action.call()
            return self.passive(s)

        last = raisers[-1]
        top = max(s.bets)
        q = self.pfr(last) * p["range_mult"]
        q *= clip((3 * bb / max(top, bb)) ** p["size_tight"], 0.3, 1.3)
        q *= p["reraise_tight"] ** (len(raisers) - 1)
        q = clip(q, 0.03, 1.0)
        eq = vs_range(h, q)
        extra = sum(1 for i in others if i != last and i in acted)
        if extra:
            eq *= p["mw_pre"] ** extra
        cost = min(s.to_call, s.stacks[me])
        need = cost / (s.pot + cost) if cost else 0.0
        frac = cost / max(1, mine)
        if frac >= p["commit"] or eff_bb <= p["shove_bb"] * 1.4:
            if eq > need + p["call_margin"] + risk * frac:
                if s.min_raise_to is not None:
                    return self.raise_to(s, s.max_raise_to)
                return Action.call()
            return self.passive(s)
        if eq > p["threebet"] and len(raisers) < 4 and s.min_raise_to is not None:
            return self.raise_to(s, top * p["three_size"])
        if s.to_call == 0:
            return Action.check()
        if eq > need + p["defend_margin"] + risk * frac:
            return Action.call()
        return Action.fold()

    def shove_ev(self, s, h, others, eff, risk):
        me = s.seat
        add = max(0, min(s.stacks[me], eff - s.bets[me]))
        nobody = 1.0
        ev = 0.0
        for i in others:
            q = clip(self.p["call_q"] * self.vpip(i) / 0.35, 0.04, 1.0)
            theirs = s.stacks[i] + s.bets[i]
            if theirs < eff / 2:
                q = min(1.0, q * 1.5)
            eq = vs_range(h, q)
            risked = max(0, min(s.stacks[me], theirs - s.bets[me]))
            pot = s.pot + risked + min(risked, s.stacks[i])
            ev += nobody * q * (eq * pot - risked * (1 + risk))
            nobody *= 1 - q
        return ev + nobody * s.pot if add else 1.0

    # ---------- postflop ----------
    def postflop(self, s, h):
        p = self.p
        me = s.seat
        others = [i for i in range(len(s.stacks)) if i != me and s.in_hand[i]]
        if not others:
            return Action.call()
        nopp = len(others)
        alive = sum(1 for i in range(len(s.stacks)) if s.stacks[i] > 0 or s.in_hand[i])
        risk = p["risk"] if alive > 2 else 0.0
        board = tuple(sorted(RANK[c[0]] for c in s.board))

        pre_raiser, pre_in = None, set()
        for m in s.history:
            if m.street != "preflop":
                break
            if m.action.kind == "raise":
                pre_raiser = m.seat
                pre_in.add(m.seat)
            elif m.action.kind == "call":
                pre_in.add(m.seat)
        if pre_raiser in others:
            level = p["range_raiser"]
        elif any(i in pre_in for i in others):
            level = p["range_caller"]
        else:
            level = 0.0
        level = clip(level, 0.0, 2.0)

        facing = s.to_call > 0
        cost = min(s.to_call, s.stacks[me])
        size = cost / max(1, s.pot - s.to_call)
        bettor = max(others, key=lambda i: s.bets[i]) if facing else None

        if len(board) == 5:
            eq = self.river_equity(board, h, level, bettor, size)
        else:
            table = E3 if len(board) == 3 else E4
            row = table[BI[len(board)][board], h]
            k = min(1, int(level))
            w = level - k
            eq = (int(row[k]) * (1 - w) + int(row[k + 1]) * w) / 255
        eq = max(eq, 0.0) ** (1 + p["mw"] * (nopp - 1))
        mine = s.stacks[me]

        if facing:
            if len(board) < 5:
                lean = clip(1.6 - 2 * self.aggr(bettor), 0.2, 1.5)
                eq = eq ** (1 + p["bet_disc"] * lean * min(size, 2.0))
            need = cost / (s.pot + cost)
            frac = cost / max(1, mine + s.bets[me])
            if eq > p["raise_eq"] and s.min_raise_to is not None:
                return self.raise_to(s, max(s.bets) + p["raise_frac"] * (s.pot + s.to_call))
            if eq > need + p["post_margin"] + risk * frac:
                return Action.call()
            return Action.fold()

        if s.min_raise_to is None:
            return Action.check()
        value = p["value_eq"]
        if eq > value:
            strong = clip((eq - value) / max(0.05, 1 - value), 0, 1)
            bet = s.pot * (p["bet_small"] + (p["bet_big"] - p["bet_small"]) * strong)
            return self.raise_to(s, max(s.bets) + max(bet, s.big_blind))
        if nopp <= 2:
            chance = p["bluff"]
            for i in others:
                chance *= clip((self.fold_to_bet(i) / 0.45) ** 2, 0.0, 2.0)
            if pre_raiser == me:
                chance *= p["aggr_bonus"]
            if nopp == 2:
                chance *= 0.5
            if self.rng.random() < chance:
                return self.raise_to(s, max(s.bets) + max(s.pot * p["bluff_size"], s.big_blind))
        return Action.check()

    def river_equity(self, board, h, level, bettor, size):
        """Exact equity on the river against a range, narrowed if they bet."""
        left = [4] * 13
        for r in board:
            left[r] -= 1
        for r in HOLES[h]:
            left[r] -= 1
        left = np.maximum(np.array(left, np.float64), 0)
        a = left[I]
        w = np.where(PAIRS, a * (a - 1) / 2, a * left[J])
        k = min(1, int(level))
        t = level - k
        q = RANGES[k] * (1 - t) + RANGES[k + 1] * t
        w = w * np.clip((q - START) / WIDTH, 0.03, 1.0)
        row = S[BI[5][board]]
        if bettor is not None:
            p = self.p
            beta = p["river_beta"] * clip(self.aggr(bettor) / 0.3, 0.3, 2.5) / (1 + 0.5 * min(size, 3.0))
            order = np.argsort(row, kind="stable")
            cum = np.cumsum(w[order])
            total = cum[-1]
            value = np.zeros(91)
            value[order] = cum <= beta * total + w[order]
            w = w * (value + p["river_bluff"] * (1 - value))
        mine = row[h]
        total = w.sum()
        if total <= 0:
            return 0.5
        return float((w[row > mine].sum() + 0.5 * w[row == mine].sum()) / total)
