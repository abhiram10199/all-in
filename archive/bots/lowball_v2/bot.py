"""Lowball v2 bot: exact equity tables, fast ICM, multi-street range tracking,
polarized bluffing with lowball blockers, and anti-AI board-lock freeroll."""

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
_full = np.where(PAIRS, 6.0, 16.0) / 1326.0
_pct = np.array(PCT)
START = _pct - _full / 2.0
WIDTH = _full

POINTS = (40.0, 25.0, 15.0, 10.0, 6.0, 4.0)

PARAMS = {
    # Preflop
    "shove_bb": 11.5,
    "call_q": 0.28,
    "open_btn": 0.48,
    "open_decay": 0.28,
    "open_size": 2.4,
    "limp_sb": 1.35,
    "adapt": 0.90,
    "range_mult": 1.15,
    "size_tight": 0.45,
    "reraise_tight": 0.48,
    "commit": 0.32,
    "call_margin": 0.025,
    "threebet": 0.64,
    "three_size": 2.9,
    "defend_margin": 0.045,
    "mw_pre": 0.85,
    # ICM weight (1.0 = full Malmuth-Harville ICM)
    "icm_weight": 0.85,
    # Postflop
    "range_raiser": 1.45,
    "range_caller": 0.75,
    "mw": 0.78,
    "value_eq": 0.59,
    "bet_small": 0.45,
    "bet_big": 0.85,
    "bluff": 0.24,
    "bluff_size": 0.58,
    "aggr_bonus": 1.45,
    "capped_bonus": 1.55,
    "bet_disc": 0.52,
    "river_beta": 0.40,
    "river_bluff": 0.14,
    "raise_eq": 0.81,
    "raise_frac": 0.78,
    "post_margin": 0.02,
    "trap_rate": 0.22,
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
            return row[i - 1] * (1.0 - w) + row[i] * w
    return row[-1]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def icm_me(stacks, me):
    """Fast Malmuth-Harville ICM equity for seat `me` (exact for <=4 alive, fast approx for 5-6)."""
    s_me = stacks[me]
    alive = [s for s in stacks if s > 0]
    n = len(alive)
    if s_me <= 0:
        return POINTS[min(n, 5)]
    if n == 1:
        return POINTS[0]
    total = float(sum(alive))
    if n == 2:
        return POINTS[1] + (POINTS[0] - POINTS[1]) * (s_me / total)
    if n <= 4:
        # Exact Malmuth-Harville for 3 or 4 players
        others = [s for i, s in enumerate(stacks) if i != me and s > 0]
        arr = [float(s_me)] + [float(x) for x in others]

        def rec(rem_idx, place, prob, tot):
            if place == n - 1:
                return prob * POINTS[place] if 0 in rem_idx else 0.0
            ev = 0.0
            for idx in rem_idx:
                p = prob * (arr[idx] / tot)
                if idx == 0:
                    ev += p * POINTS[place]
                else:
                    nxt = tuple(j for j in rem_idx if j != idx)
                    ev += rec(nxt, place + 1, p, tot - arr[idx])
            return ev

        return rec(tuple(range(n)), 0, 1.0, total)

    # n == 5 or 6: exact 1st & 2nd place + smooth proportional for 3rd..n
    p1 = s_me / total
    p2 = 0.0
    for i, s in enumerate(stacks):
        if i != me and s > 0:
            p2 += (s / total) * (s_me / (total - s))
    rem = max(0.0, 1.0 - p1 - p2)
    avg_other = (total - s_me) / (n - 1)
    share = s_me / (s_me + avg_other)
    rest_ev = POINTS[n - 1] + (POINTS[2] - POINTS[n - 1]) * share
    return p1 * POINTS[0] + p2 * POINTS[1] + rem * rest_ev


class LowBotV2(Bot):
    def __init__(self, params=None):
        self.p = dict(PARAMS, **(params or {}))
        self.rng = random.Random(random.getrandbits(64))
        # per seat: [0:pre_chances, 1:vpip, 2:pfr, 3:post_bets, 4:post_calls, 5:faced_bet, 6:folded_to_bet]
        self.stats = [[0] * 7 for _ in range(6)]
        self.hand = -1
        self.read = 0
        self.seen = set()
        self.street = None
        self.bet_out = False
        # per-hand postflop tracking
        self.opp_aggr_streets = [0] * 6
        self.opp_checked = [False] * 6

    # ---------- opponent tracking ----------
    def track(self, s):
        if s.hand_number != self.hand:
            self.hand = s.hand_number
            self.read = 0
            self.seen = set()
            self.street = None
            self.bet_out = False
            self.opp_aggr_streets = [0] * 6
            self.opp_checked = [False] * 6
        hist = s.history
        for k in range(self.read, len(hist)):
            m = hist[k]
            if m.street != self.street:
                self.street = m.street
                self.bet_out = False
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
                    self.opp_aggr_streets[m.seat] += 1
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
        return (st[3] + 0.30 * 8) / (st[3] + st[4] + st[6] + 8)

    def fold_to_bet(self, i):
        st = self.stats[i]
        return (st[6] + 0.45 * 6) / (st[5] + 6)

    # ---------- ICM helper ----------
    def icm_call_need(self, s, cost, pot_after_call, opp=None):
        """Required equity to call `cost` for `pot_after_call`, blended with Malmuth-Harville ICM."""
        chip_need = cost / pot_after_call if pot_after_call > 0 else 0.0
        alive = sum(1 for i in range(len(s.stacks)) if s.stacks[i] > 0 or s.in_hand[i])
        if alive <= 2 or cost <= 0:
            return chip_need
        me = s.seat
        mine = s.stacks[me] + s.bets[me]
        if cost < 0.12 * mine:
            return chip_need
        # Build approximate stacks for fold / win / lose
        base = [s.stacks[i] for i in range(len(s.stacks))]
        st_fold = list(base)
        st_win = list(base)
        st_win[me] += pot_after_call - cost
        st_lose = list(base)
        st_lose[me] = max(0, st_lose[me] - cost)
        if opp is not None:
            st_lose[opp] += pot_after_call - cost
        ev_fold = icm_me(st_fold, me)
        ev_win = icm_me(st_win, me)
        ev_lose = icm_me(st_lose, me)
        denom = ev_win - ev_lose
        if denom <= 1e-6:
            return chip_need
        icm_need = clip((ev_fold - ev_lose) / denom, 0.0, 0.99)
        w = self.p["icm_weight"]
        return chip_need * (1.0 - w) + icm_need * w

    # ---------- actions ----------
    @staticmethod
    def passive(s):
        return Action.check() if s.to_call == 0 else Action.fold()

    @staticmethod
    def raise_to(s, amount):
        if s.min_raise_to is None:
            return Action.call()
        amount = int(clip(amount, s.min_raise_to, s.max_raise_to))
        if amount > 0.78 * s.max_raise_to:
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
                if self.shove_ev(s, h, others, eff, alive) > 0:
                    return self.raise_to(s, s.max_raise_to or 0)
                return self.passive(s)
            width = p["open_btn"] / (1.0 + p["open_decay"] * max(0, len(behind) - 1))
            if alive == 2:
                width *= 1.45
            if behind:
                loose = sum(self.vpip(i) for i in behind) / len(behind)
                width *= clip(1.0 + p["adapt"] * (0.35 - loose), 0.55, 1.65)
            limpers = sum(1 for m in s.history if m.action.kind == "call")
            if pc < width:
                return self.raise_to(s, bb * (p["open_size"] + limpers))
            # Only complete from SB or limp behind an existing limper (never open-limp from EP/MP/BTN)
            if s.to_call <= bb and (limpers > 0 or len(behind) == 1) and pc < width * p["limp_sb"]:
                return Action.call()
            return self.passive(s)

        last = raisers[-1]
        top = max(s.bets)
        q = self.pfr(last) * p["range_mult"]
        q *= clip((3.0 * bb / max(top, bb)) ** p["size_tight"], 0.30, 1.35)
        q *= p["reraise_tight"] ** (len(raisers) - 1)
        q = clip(q, 0.03, 1.0)
        eq = vs_range(h, q)
        extra = sum(1 for i in others if i != last and i in acted)
        if extra:
            eq *= p["mw_pre"] ** extra
        cost = min(s.to_call, s.stacks[me])
        need = self.icm_call_need(s, cost, s.pot + cost, opp=last)
        frac = cost / max(1, mine)
        if frac >= p["commit"] or eff_bb <= p["shove_bb"] * 1.35:
            if eq > need + p["call_margin"]:
                if s.min_raise_to is not None:
                    return self.raise_to(s, s.max_raise_to)
                return Action.call()
            return self.passive(s)
        if eq > p["threebet"] and len(raisers) < 4 and s.min_raise_to is not None:
            return self.raise_to(s, top * p["three_size"])
        if s.to_call == 0:
            return Action.check()
        # Better pot-odds defense in BB vs small opens
        margin = p["defend_margin"] * (0.65 if s.to_call <= 2.5 * bb and extra == 0 else 1.0)
        if eq > need + margin:
            return Action.call()
        return Action.fold()

    def shove_ev(self, s, h, others, eff, alive):
        me = s.seat
        add = max(0, min(s.stacks[me], eff - s.bets[me]))
        if not add:
            return 1.0
        base = [s.stacks[i] for i in range(len(s.stacks))]
        icm_fold = icm_me(base, me) if alive > 2 else 0.0
        st_steal = list(base)
        st_steal[me] += s.pot
        icm_steal = icm_me(st_steal, me) - icm_fold if alive > 2 else float(s.pot)

        nobody = 1.0
        ev = 0.0
        for i in others:
            q = clip(self.p["call_q"] * self.vpip(i) / 0.35, 0.05, 1.0)
            theirs = s.stacks[i] + s.bets[i]
            if theirs < eff * 0.5:
                q = min(1.0, q * 1.5)
            eq = vs_range(h, q)
            risked = max(0, min(s.stacks[me], theirs - s.bets[me]))
            call_amt = min(risked, s.stacks[i])
            pot = s.pot + risked + call_amt
            if alive > 2:
                st_w = list(base)
                st_w[me] += pot - risked
                st_w[i] = max(0, st_w[i] - call_amt)
                st_l = list(base)
                st_l[me] = max(0, st_l[me] - risked)
                st_l[i] += pot - call_amt
                gain = icm_me(st_w, me) - icm_fold
                loss = icm_fold - icm_me(st_l, me)
                ev += nobody * q * (eq * gain - (1.0 - eq) * loss)
            else:
                ev += nobody * q * (eq * pot - risked)
            nobody *= 1.0 - q
        return ev + nobody * icm_steal

    # ---------- postflop ----------
    def postflop(self, s, h):
        p = self.p
        me = s.seat
        others = [i for i in range(len(s.stacks)) if i != me and s.in_hand[i]]
        if not others:
            return Action.call()
        nopp = len(others)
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

        # Multi-street range narrowing: opponents who bet/raised earlier streets have tighter ranges
        max_aggr_st = max(self.opp_aggr_streets[i] for i in others)
        if max_aggr_st >= 2:
            level += 0.45
        elif max_aggr_st == 1:
            level += 0.20
        level = clip(level, 0.0, 2.0)

        facing = s.to_call > 0
        cost = min(s.to_call, s.stacks[me])
        size = cost / max(1, s.pot - s.to_call)
        bettor = max(others, key=lambda i: s.bets[i]) if facing else None

        lose_p = 1.0
        win_p = 0.0
        if len(board) == 5:
            eq, win_p, lose_p = self.river_equity(board, h, level, bettor, size)
        else:
            table = E3 if len(board) == 3 else E4
            row = table[BI[len(board)][board], h]
            k = min(1, int(level))
            w = level - k
            eq = (int(row[k]) * (1.0 - w) + int(row[k + 1]) * w) / 255.0

        # ANTI-AI EXPLOIT: River Board-Lock / Absolute Nuts Freeroll!
        # If lose_p == 0 on the river, we CANNOT LOSE (100% win or tie).
        if len(board) == 5 and lose_p <= 1e-6:
            if s.min_raise_to is not None:
                if win_p <= 1e-6:
                    # Board lock (e.g. A-2-3-4-5 on board): shove/overbet freeroll against bots that fold the board!
                    return self.raise_to(s, s.max_raise_to if facing else max(s.bets) + int(s.pot * 1.5))
                # Absolute nuts that beats some hands and ties the rest: value raise/shove!
                return self.raise_to(s, max(s.bets) + max(int(s.pot * 1.2), s.big_blind))
            return Action.call()

        eq = max(eq, 0.0) ** (1.0 + p["mw"] * (nopp - 1))

        if facing:
            if len(board) < 5:
                lean = clip(1.6 - 2.0 * self.aggr(bettor), 0.2, 1.5)
                eq = eq ** (1.0 + p["bet_disc"] * lean * min(size, 2.0))
            need = self.icm_call_need(s, cost, s.pot + cost, opp=bettor)
            if len(board) == 5 and lose_p < 0.05:
                # Nearly impossible to lose: never fold to a bet (only risk is tiny lose_p)
                return Action.call()
            if eq > p["raise_eq"] and s.min_raise_to is not None:
                return self.raise_to(s, max(s.bets) + p["raise_frac"] * (s.pot + s.to_call))
            if eq > need + p["post_margin"]:
                return Action.call()
            return Action.fold()

        # Checked to us (not facing a bet)
        if s.min_raise_to is None:
            return Action.check()

        # Adapt value threshold to opponent's calling tendency
        avg_fold = sum(self.fold_to_bet(i) for i in others) / nopp
        value = p["value_eq"] + clip((avg_fold - 0.45) * 0.20, -0.07, 0.06)

        if eq > value:
            # Occasional trap / slowplay on flop or turn with monsters vs aggressive opponent
            if len(board) < 5 and nopp == 1 and eq > 0.88 and self.aggr(others[0]) > 0.34:
                if self.rng.random() < p["trap_rate"]:
                    return Action.check()
            strong = clip((eq - value) / max(0.05, 1.0 - value), 0.0, 1.0)
            bet_mult = p["bet_small"] + (p["bet_big"] - p["bet_small"]) * strong
            # Bet slightly bigger for value against calling stations
            if avg_fold < 0.32:
                bet_mult *= 1.15
            return self.raise_to(s, max(s.bets) + max(s.pot * bet_mult, s.big_blind))

        # Polarized bluffing: check back medium showdown value, bluff/semi-bluff weak & draw hands
        bluff_cap = 0.28 if len(board) == 5 else 0.38
        if nopp <= 2 and eq < bluff_cap and avg_fold > 0.28:
            chance = p["bluff"]
            for i in others:
                chance *= clip((self.fold_to_bet(i) / 0.45) ** 2, 0.0, 3.5)
            if pre_raiser == me:
                chance *= p["aggr_bonus"]
            # Capped-range exploit: opponent already checked earlier in this hand
            if all(self.opp_checked[i] and self.opp_aggr_streets[i] == 0 for i in others):
                chance *= p["capped_bonus"]
            # Lowball blocker bonus on river: holding a low card (A-4) that is paired/blocked
            if len(board) == 5:
                r1, r2 = HOLES[h]
                if r1 <= 3 or r2 <= 3:
                    chance *= 1.35
            if nopp == 2:
                chance *= 0.45
            if self.rng.random() < chance:
                return self.raise_to(s, max(s.bets) + max(s.pot * p["bluff_size"], s.big_blind))
        return Action.check()

    def river_equity(self, board, h, level, bettor, size):
        """Exact equity on the river against a range, returning (eq, win_p, lose_p)."""
        left = [4] * 13
        for r in board:
            left[r] -= 1
        for r in HOLES[h]:
            left[r] -= 1
        left = np.maximum(np.array(left, np.float64), 0.0)
        a = left[I]
        w = np.where(PAIRS, a * (a - 1.0) / 2.0, a * left[J])
        k = min(1, int(level))
        t = level - k
        q = RANGES[k] * (1.0 - t) + RANGES[k + 1] * t
        w = w * np.clip((q - START) / WIDTH, 0.03, 1.0)
        row = S[BI[5][board]]
        if bettor is not None:
            p = self.p
            beta = p["river_beta"] * clip(self.aggr(bettor) / 0.30, 0.3, 2.5) / (1.0 + 0.5 * min(size, 3.0))
            order = np.argsort(row, kind="stable")
            cum = np.cumsum(w[order])
            total = cum[-1]
            value = np.zeros(91)
            value[order] = cum <= beta * total + w[order]
            w = w * (value + p["river_bluff"] * (1.0 - value))
        mine = row[h]
        total = w.sum()
        if total <= 0:
            return 0.5, 0.0, 0.0
        win_p = float(w[row > mine].sum() / total)
        tie_p = float(w[row == mine].sum() / total)
        lose_p = float(w[row < mine].sum() / total)
        return win_p + 0.5 * tie_p, win_p, lose_p
