"""GeminiHybrid lowball bot: starts from lowball_tuned's exact equity & tuned params,
adds Anti-AI River Board-Lock / Nut Freeroll, River Lowball Blockers + Capped-Range Stabbing,
and a 14->16->4 residual MLP (nn.npz) trained by Antithetic Evolution Strategies."""

import json
import math
import os
import random
from itertools import combinations_with_replacement as cwr
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core on the server

import numpy as np

from allin.bot import Action, Bot

HERE = Path(__file__).parent
DATA = HERE / "data" if (HERE / "data").exists() else HERE
_T = np.load(DATA / "tables.npz")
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
_full = np.where(PAIRS, 6.0, 16.0) / 1326.0
_pct = np.array(PCT)
START = _pct - _full / 2.0
WIDTH = _full

NN_IN, NN_HID, NN_OUT = 14, 16, 4
NN_SIZE = NN_IN * NN_HID + NN_HID + NN_HID * NN_OUT + NN_OUT


def unpack_nn(vec):
    p1 = NN_IN * NN_HID
    p2 = p1 + NN_HID
    p3 = p2 + NN_HID * NN_OUT
    return (
        vec[:p1].reshape(NN_HID, NN_IN),
        vec[p1:p2],
        vec[p2:p3].reshape(NN_OUT, NN_HID),
        vec[p3:],
    )


_DEFAULT_NN = None
if (DATA / "nn.npz").exists():
    _DEFAULT_NN = unpack_nn(np.load(DATA / "nn.npz")["weights"].astype(np.float64))

PARAMS = {
    "shove_bb": 11.0, "call_q": 0.30, "open_btn": 0.40, "open_decay": 0.30,
    "open_size": 2.5, "limp": 1.2, "adapt": 0.8, "range_mult": 1.2,
    "size_tight": 0.5, "reraise_tight": 0.45, "commit": 0.30, "call_margin": 0.04,
    "threebet": 0.63, "three_size": 3.0, "defend_margin": 0.10, "mw_pre": 0.85,
    "risk": 0.15, "range_raiser": 1.4, "range_caller": 0.8, "mw": 0.8,
    "value_eq": 0.60, "bet_small": 0.45, "bet_big": 0.90, "bluff": 0.20,
    "bluff_size": 0.60, "aggr_bonus": 1.5, "bet_disc": 0.60, "river_beta": 0.40,
    "river_bluff": 0.12, "raise_eq": 0.82, "raise_frac": 0.80, "post_margin": 0.02,
}
if (DATA / "params.json").exists():
    PARAMS.update(json.loads((DATA / "params.json").read_text()))


def vs_range(h, q):
    row = VR[h]
    if q <= QS[0]:
        return row[0]
    for i in range(1, len(QS)):
        if q <= QS[i]:
            w = (q - QS[i - 1]) / (QS[i] - QS[i - 1])
            return row[i - 1] * (1.0 - w) + row[i] * w
    return row[-1]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class GeminiBot(Bot):
    def __init__(self, params=None, nn_weights=None):
        self.p = dict(PARAMS, **(params or {}))
        if nn_weights is not None:
            self.nn = unpack_nn(np.asarray(nn_weights, dtype=np.float64))
        else:
            self.nn = _DEFAULT_NN
        self.rng = random.Random(random.getrandbits(64))
        self.stats = [[0] * 7 for _ in range(6)]
        self.hand = -1
        self.read = 0
        self.seen = set()
        self.street = None
        self.bet_out = False
        self.opp_checked = [False] * 6

    def nn_nudge(self, feats):
        if self.nn is None:
            return 0.0, 0.0, 0.0, 0.0
        W1, b1, W2, b2 = self.nn
        x = np.array(feats, dtype=np.float64)
        h = np.tanh(W1 @ x + b1)
        o = np.tanh(W2 @ h + b2)
        return float(o[0] * 0.16), float(o[1] * 0.14), float(o[2] * 0.90), float(o[3] * 0.40)

    def track(self, s):
        if s.hand_number != self.hand:
            self.hand = s.hand_number
            self.read = 0
            self.seen = set()
            self.street = None
            self.bet_out = False
            self.opp_checked = [False] * 6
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
                elif kind == "check":
                    self.opp_checked[m.seat] = True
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

    @staticmethod
    def passive(s):
        return Action.check() if s.to_call == 0 else Action.fold()

    @staticmethod
    def raise_to(s, amount):
        if s.min_raise_to is None:
            return Action.call()
        amount = int(clip(amount, s.min_raise_to, s.max_raise_to))
        if amount > 0.75 * s.max_raise_to:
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
        d_call, _, _, d_size = self.nn_nudge([
            eq, need, eq - need, 0.0, 1.0,
            min(cost / max(1, s.pot), 2.5) / 2.5,
            min(eff_bb, 40.0) / 40.0,
            min(s.pot / bb, 30.0) / 30.0,
            (len(others) - 1) / 4.0,
            (alive - 2) / 4.0,
            self.vpip(last), self.aggr(last), self.fold_to_bet(last), -1.0,
        ])
        if frac >= p["commit"] or eff_bb <= p["shove_bb"] * 1.4:
            if eq > need + p["call_margin"] + risk * frac + d_call:
                if s.min_raise_to is not None:
                    return self.raise_to(s, s.max_raise_to)
                return Action.call()
            return self.passive(s)
        if eq > p["threebet"] + d_call * 0.5 and len(raisers) < 4 and s.min_raise_to is not None:
            return self.raise_to(s, top * p["three_size"] * math.exp(d_size))
        if s.to_call == 0:
            return Action.check()
        if eq > need + p["defend_margin"] + risk * frac + d_call:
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

    def postflop(self, s, h):
        p = self.p
        me, bb = s.seat, s.big_blind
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

        lose_p, win_p = 1.0, 0.0
        if len(board) == 5:
            eq, win_p, lose_p = self.river_equity(board, h, level, bettor, size)
        else:
            table = E3 if len(board) == 3 else E4
            row = table[BI[len(board)][board], h]
            k = min(1, int(level))
            w = level - k
            eq = (int(row[k]) * (1 - w) + int(row[k + 1]) * w) / 255

        # Anti-AI River Board-Lock / Absolute Nuts Freeroll
        if len(board) == 5 and lose_p <= 1e-6:
            if s.min_raise_to is not None:
                if win_p <= 1e-6:
                    return self.raise_to(s, s.max_raise_to if facing else max(s.bets) + int(s.pot * 1.5))
                return self.raise_to(s, max(s.bets) + max(int(s.pot * 1.2), bb))
            return Action.call()

        eq = max(eq, 0.0) ** (1 + p["mw"] * (nopp - 1))
        mine = s.stacks[me]
        ref_opp = bettor if facing else others[0]
        eff = min(mine + s.bets[me], max(s.stacks[i] + s.bets[i] for i in others))
        need = cost / (s.pot + cost) if facing else 0.0
        is_pfr = 1.0 if pre_raiser == me else (-1.0 if pre_raiser in others else 0.0)
        d_call, d_value, d_bluff, d_size = self.nn_nudge([
            eq, need, eq - need, (len(board) - 2) / 3.0, 1.0 if facing else 0.0,
            min(size, 2.5) / 2.5,
            min(eff / bb, 40.0) / 40.0,
            min(s.pot / bb, 30.0) / 30.0,
            (nopp - 1) / 4.0,
            (alive - 2) / 4.0,
            self.vpip(ref_opp), self.aggr(ref_opp), self.fold_to_bet(ref_opp), is_pfr,
        ])

        if facing:
            if len(board) < 5:
                lean = clip(1.6 - 2 * self.aggr(bettor), 0.2, 1.5)
                eq = eq ** (1 + p["bet_disc"] * lean * min(size, 2.0))
            if len(board) == 5 and lose_p < 0.05:
                return Action.call()
            frac = cost / max(1, mine + s.bets[me])
            if eq > p["raise_eq"] + d_value and s.min_raise_to is not None:
                return self.raise_to(s, max(s.bets) + p["raise_frac"] * math.exp(d_size) * (s.pot + s.to_call))
            if eq > need + p["post_margin"] + risk * frac + d_call:
                return Action.call()
            return Action.fold()

        if s.min_raise_to is None:
            return Action.check()
        value = p["value_eq"] + d_value
        if eq > value:
            strong = clip((eq - value) / max(0.05, 1 - value), 0, 1)
            bet = s.pot * (p["bet_small"] + (p["bet_big"] - p["bet_small"]) * strong) * math.exp(d_size)
            return self.raise_to(s, max(s.bets) + max(bet, bb))
        if nopp <= 2:
            chance = p["bluff"] * math.exp(d_bluff)
            for i in others:
                chance *= clip((self.fold_to_bet(i) / 0.45) ** 2, 0.0, 2.5)
            if pre_raiser == me:
                chance *= p["aggr_bonus"]
            if all(self.opp_checked[i] for i in others):
                chance *= 1.20
            if len(board) == 5:
                r1, r2 = HOLES[h]
                if r1 <= 3 or r2 <= 3:
                    chance *= 1.25
            if nopp == 2:
                chance *= 0.5
            if self.rng.random() < chance:
                return self.raise_to(s, max(s.bets) + max(s.pot * p["bluff_size"] * math.exp(d_size), bb))
        return Action.check()

    def river_equity(self, board, h, level, bettor, size):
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
            return 0.5, 0.0, 0.0
        win_p = float(w[row > mine].sum() / total)
        tie_p = float(w[row == mine].sum() / total)
        lose_p = float(w[row < mine].sum() / total)
        return win_p + 0.5 * tie_p, win_p, lose_p
