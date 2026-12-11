"""v1: table-driven, ICM-aware, exploits tight bots. Ship bot.py + features.py + tables.json."""

import json
import random
from itertools import combinations
from pathlib import Path

from allin.bot import Action, Bot

from features import CARD, bucket, hand_class

T = json.loads(Path(__file__).with_name("tables.json").read_text())
PRE, PCT, QS, VR, POST = T["pre"], T["pct"], T["qs"], T["vr"], T["post"]

CONFIG = {
    "bounty": 0,  # TWIST: value of knocking a player out, in chips (0 = no bounties)
    "shove_bb": 13,  # at or below this many big blinds, play push/fold
    "risk": 0.15,  # extra weight on chips lost (ICM: busting costs more than doubling gains)
    "open": {5: 0.15, 4: 0.19, 3: 0.26, 2: 0.36, 1: 0.48},  # open range by players left behind
    "open_size": 2.5,  # big blinds
    "threebet_eq": 0.62,  # equity vs raiser's range to reraise
    "call_eq": 0.50,  # equity vs raiser's range to flat call (with good price)
    "value_eq": 0.55,  # postflop equity to bet for value
    "raise_eq": 0.80,  # postflop equity to raise a bet
    "bet_frac": 0.65,  # bet size as a fraction of pot (over half pot folds tag's pairs)
    "cbet": 0.75,  # c-bet frequency as preflop raiser vs 1-2 opponents
    "bet_discount": 1.2,  # how much a bet from a tight seat cuts our equity
}


def vs_range(cls, q):
    """Heads-up equity of a hand class against the top q of hands."""
    row = VR[cls]
    if q <= QS[0]:
        return row[0]
    for i in range(1, len(QS)):
        if q <= QS[i]:
            w = (q - QS[i - 1]) / (QS[i] - QS[i - 1])
            return row[i - 1] * (1 - w) + row[i] * w
    return row[-1]


class Seat:
    __slots__ = ("seen", "vpip", "pfr", "pacts", "paggr")

    def __init__(self):
        self.seen = self.vpip = self.pfr = self.pacts = self.paggr = 0


class V1Bot(Bot):
    def __init__(self):
        self.rng = random.Random()
        self.stats = {}
        self.hand = -1
        self.read = 0
        self.counted = set()
        self.aggressor = False

    # ---------- opponent tracking ----------
    def seat(self, s):
        st = self.stats.get(s)
        if st is None:
            st = self.stats[s] = Seat()
        return st

    def track(self, state):
        if state.hand_number != self.hand:
            self.hand, self.read, self.counted, self.aggressor = state.hand_number, 0, set(), False
        for m in state.history[self.read:]:
            if m.seat == state.seat:
                continue
            st = self.seat(m.seat)
            k = m.action.kind
            if m.street == "preflop":
                key = (m.seat, 0)
                if key not in self.counted:
                    self.counted.add(key)
                    st.seen += 1
                if k in ("call", "raise") and (m.seat, 1) not in self.counted:
                    self.counted.add((m.seat, 1))
                    st.vpip += 1
                if k == "raise" and (m.seat, 2) not in self.counted:
                    self.counted.add((m.seat, 2))
                    st.pfr += 1
            else:
                st.pacts += 1
                if k == "raise":
                    st.paggr += 1
        self.read = len(state.history)

    def vpip(self, s):
        st = self.stats.get(s)
        return 0.3 if st is None or st.seen < 8 else (st.vpip + 1) / (st.seen + 3)

    def pfr(self, s):
        st = self.stats.get(s)
        return 0.15 if st is None or st.seen < 8 else (st.pfr + 0.5) / (st.seen + 3)

    def aggr(self, s):
        st = self.stats.get(s)
        return 0.25 if st is None or st.pacts < 6 else (st.paggr + 1) / (st.pacts + 4)

    # ---------- helpers ----------
    @staticmethod
    def raise_to(state, amount):
        if state.min_raise_to is None or state.max_raise_to is None:
            return Action.call()
        return Action.raise_to(int(min(max(amount, state.min_raise_to), state.max_raise_to)))

    @staticmethod
    def passive(state):
        return Action.check() if state.to_call == 0 else Action.fold()

    def act(self, state):
        try:
            self.track(state)
            if state.street == "preflop":
                return self.preflop(state)
            return self.postflop(state)
        except Exception:
            return self.passive(state)

    @staticmethod
    def two_cards(s):
        """Our hole cards as (rank, suit). With more than two, the best pair of them."""
        cards = [CARD[c] for c in s.hole_cards]
        if len(cards) == 2:
            return cards
        pairs = [list(p) for p in combinations(cards, 2)]
        if not s.board:
            return min(pairs, key=lambda p: PCT[hand_class(p)])
        board = [CARD[c] for c in s.board]
        nopp = max(1, min(5, sum(s.in_hand) - 1))

        def strength(p):
            made, draw = bucket(p, board)
            return POST[s.street][made][draw][nopp - 1]

        return max(pairs, key=strength)

    # ---------- preflop ----------
    def preflop(self, s):
        me = s.seat
        n = len(s.stacks)
        bb = s.big_blind
        mychips = s.stacks[me] + s.bets[me]
        others = [i for i in range(n) if i != me and s.in_hand[i]]
        if not others:
            return Action.check() if s.to_call == 0 else Action.call()
        eff = min(mychips, max(s.stacks[i] + s.bets[i] for i in others))
        antes = max(0, s.pot - sum(s.bets))  # dead money preflop; 0 without antes
        eff_bb = eff / (bb + antes / 1.5)
        hole = self.two_cards(s)
        cls = hand_class(hole)
        pct = PCT[cls]
        raisers = [m.seat for m in s.history if m.street == "preflop" and m.action.kind == "raise"]
        # seats still to act after me this round (still in, with chips, haven't acted)
        acted = {m.seat for m in s.history if m.street == "preflop"}
        behind = [i for i in others if i not in acted and s.stacks[i] > 0]

        if not raisers:
            if eff_bb <= CONFIG["shove_bb"]:
                if self.shove_ev(s, cls, behind, eff) > 0:
                    return self.raise_to(s, s.max_raise_to or 0)
                return self.passive(s)
            width = CONFIG["open"].get(len(behind), 0.5)
            # widen vs tight blinds, tighten vs loose ones
            if behind:
                loose = sum(self.vpip(i) for i in behind) / len(behind)
                width *= 1.3 - loose
            if pct < width:
                self.aggressor = True
                limpers = sum(1 for i in others if s.bets[i] >= bb) - (1 if s.bets[me] < bb else 0)
                return self.raise_to(s, bb * (CONFIG["open_size"] + max(0, limpers)))
            return self.passive(s)

        # facing a raise
        last = raisers[-1]
        q = max(0.03, min(1.0, self.pfr(last) * (0.6 if len(raisers) > 1 else 1.0)))
        eq = vs_range(cls, q)
        if len(others) > 1:
            eq *= 0.92 ** (len(others) - 1)
        call_amt = min(s.to_call, s.stacks[me])
        pot_after = s.pot + call_amt
        prize = CONFIG["bounty"] if s.stacks[last] == 0 and mychips >= s.bets[last] else 0
        need = call_amt / (pot_after + prize) if pot_after else 0
        risk = CONFIG["risk"] * (call_amt / max(1, mychips))
        if eff_bb <= CONFIG["shove_bb"] * 1.6 or call_amt >= 0.35 * mychips:
            # commit or fold
            if eq > need * (1 + risk) + 0.02 and eq > 0.4:
                self.aggressor = True
                return self.raise_to(s, s.max_raise_to or 0) if s.min_raise_to else Action.call()
            return self.passive(s)
        if eq > CONFIG["threebet_eq"] and len(raisers) < 3:
            self.aggressor = True
            return self.raise_to(s, max(s.bets) * 3 + (s.pot - sum(s.bets)))
        if eq > CONFIG["call_eq"] and need < 0.4 and call_amt <= 0.12 * mychips:
            return Action.call()
        if s.to_call == 0:
            return Action.check()
        return Action.fold()

    def shove_ev(self, s, cls, behind, eff):
        """Chip EV of moving all in, in chips, losses weighted up for ICM."""
        me = s.seat
        add = min(s.stacks[me], eff - s.bets[me])
        if add <= 0:
            return 1
        pfold = 1.0
        ev_called = 0.0
        for i in behind:
            q = max(0.04, min(1.0, self.vpip(i) ** 1.6))
            # shorter opponents call wider, covering ones a little wider too
            if s.stacks[i] + s.bets[i] < eff:
                q = min(1.0, q * 1.5)
            eq = vs_range(cls, q)
            pot = s.pot + add + min(add, s.stacks[i])
            if s.stacks[me] + s.bets[me] >= s.stacks[i] + s.bets[i]:
                pot += CONFIG["bounty"]  # we cover them, so winning knocks them out
            ev_called += pfold * q * (eq * pot - add * (1 + CONFIG["risk"]))
            pfold *= 1 - q
        return pfold * s.pot + ev_called

    # ---------- postflop ----------
    def postflop(self, s):
        me = s.seat
        n = len(s.stacks)
        others = [i for i in range(n) if i != me and s.in_hand[i]]
        nopp = max(1, min(5, len(others)))
        board = [CARD[c] for c in s.board]
        made, draw = bucket(self.two_cards(s), board)
        eq = POST[s.street][made][draw][nopp - 1]
        mychips = s.stacks[me]
        pot = s.pot

        if s.to_call == 0:
            if eq > CONFIG["value_eq"] or made >= 7:
                return self.raise_to(s, max(s.bets) + pot * CONFIG["bet_frac"])
            if self.aggressor and nopp <= 2 and s.street == "flop":
                loose = max(self.vpip(i) for i in others)
                if loose < 0.55 and self.rng.random() < CONFIG["cbet"]:
                    return self.raise_to(s, max(s.bets) + pot * 0.6)
            if draw >= 3 and nopp <= 2 and s.street != "river" and self.rng.random() < 0.5:
                return self.raise_to(s, max(s.bets) + pot * 0.6)  # semi-bluff
            return Action.check()

        # facing a bet
        bettor = max(others, key=lambda i: s.bets[i])
        size = s.to_call / max(1, pot - s.to_call)
        tight = 1.0 - min(0.8, self.aggr(bettor) * 1.5)
        eq_adj = eq ** (1 + CONFIG["bet_discount"] * tight * min(1.5, size))
        call_amt = min(s.to_call, mychips)
        need = call_amt / (pot + call_amt)
        need *= 1 + CONFIG["risk"] * call_amt / max(1, mychips + s.bets[me])
        if eq_adj > CONFIG["raise_eq"] or made >= 8 and eq_adj > 0.65:
            return self.raise_to(s, max(s.bets) * 2 + pot)
        if eq_adj > need:
            return Action.call()
        # drawing hands get implied odds against callers on flop/turn
        if draw >= 2 and s.street != "river" and need < 0.25:
            return Action.call()
        return Action.fold()
