"""Standard 6-max No-Limit Texas Hold'em bot adapted from the Liverpool All In winner.

Architecture:
- Exact 7-card Hold'em hand evaluator + fast Monte Carlo equity (~400 rollouts, ~15ms)
- Position-aware preflop ranges (169 hand classes) with 3-betting, 4-betting, and BB defense
- Persistent per-player Bayesian opponent profiling (VPIP, PFR, aggression, fold-to-bet, capped ranges)
- Polarized postflop value betting, capped-range stabbing, and nut protection
- Cash-game EV (fixed 10/20 blinds on OpenPoker)
"""

from __future__ import annotations

import random
from collections import Counter

RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}  # 0 ('2') .. 12 ('A')
SUITS = "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]
DECK_INT = [(RANK_VAL[c[0]], SUITS.index(c[1])) for c in DECK]


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def eval_7(cards: list[tuple[int, int]]) -> tuple[int, ...]:
    """Exact 5-of-7 Texas Hold'em hand rank tuple (higher is better)."""
    suit_ranks: list[list[int]] = [[], [], [], []]
    counts = [0] * 13
    for r, s in cards:
        suit_ranks[s].append(r)
        counts[r] += 1

    # Check flush / straight flush
    flush_suit = -1
    for s in range(4):
        if len(suit_ranks[s]) >= 5:
            flush_suit = s
            break

    if flush_suit != -1:
        fr = sorted(set(suit_ranks[flush_suit]), reverse=True)
        sf_high = _straight_high(fr)
        if sf_high >= 0:
            return (8, sf_high)

    # Group by multiplicity
    quads, trips, pairs, singles = [], [], [], []
    for r in range(12, -1, -1):
        c = counts[r]
        if c == 4:
            quads.append(r)
        elif c == 3:
            trips.append(r)
        elif c == 2:
            pairs.append(r)
        elif c == 1:
            singles.append(r)

    if quads:
        kicker = max([r for r in range(12, -1, -1) if counts[r] > 0 and r != quads[0]])
        return (7, quads[0], kicker)

    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = trips[1] if len(trips) >= 2 else pairs[0]
        return (6, t, p)

    if flush_suit != -1:
        top5 = sorted(suit_ranks[flush_suit], reverse=True)[:5]
        return (5, *top5)

    present = [r for r in range(12, -1, -1) if counts[r] > 0]
    st_high = _straight_high(present)
    if st_high >= 0:
        return (4, st_high)

    if trips:
        k = (pairs + singles)[:2]
        return (3, trips[0], *k)

    if len(pairs) >= 2:
        kicker = max(pairs[2:] + singles)
        return (2, pairs[0], pairs[1], kicker)

    if pairs:
        return (1, pairs[0], *singles[:3])

    return (0, *singles[:5])


def _straight_high(desc_unique_ranks: list[int]) -> int:
    """Return highest rank of a 5-card straight (3 for A-2-3-4-5 wheel), or -1."""
    if len(desc_unique_ranks) < 5:
        return -1
    run = 1
    for i in range(len(desc_unique_ranks) - 1):
        if desc_unique_ranks[i] - 1 == desc_unique_ranks[i + 1]:
            run += 1
            if run >= 5:
                return desc_unique_ranks[i - 3]
        else:
            run = 1
    # Wheel: A-5-4-3-2 -> ranks [12, 3, 2, 1, 0]
    if desc_unique_ranks[0] == 12 and all(r in desc_unique_ranks for r in (3, 2, 1, 0)):
        return 3
    return -1


def parse_card(c: str) -> tuple[int, int]:
    return (RANK_VAL[c[0].upper()], SUITS.index(c[1].lower()))


# Exact 6-max Texas Hold'em preflop hand ordering (strongest -> weakest, 169 classes)
_PREFLOP_ORDER = [
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AQs", "AJs", "KQs", "AKo",
    "99", "ATs", "KJs", "QJs", "JTs", "AQo", "88", "KTs", "QTs", "A9s",
    "AJo", "KQo", "77", "T9s", "A8s", "A5s", "K9s", "J9s", "Q9s", "A7s",
    "A4s", "ATo", "KJo", "66", "98s", "A6s", "A3s", "A2s", "T8s", "QJo",
    "KTo", "55", "87s", "K8s", "J8s", "Q8s", "K7s", "97s", "76s", "JTo",
    "QTo", "44", "K6s", "K5s", "86s", "65s", "T7s", "A9o", "33", "K4s",
    "75s", "54s", "Q7s", "J7s", "96s", "K3s", "22", "A8o", "K2s", "64s",
    "85s", "Q6s", "T9o", "K9o", "A7o", "A5o", "53s", "Q5s", "74s", "J9o",
    "Q9o", "T6s", "A4o", "A6o", "Q4s", "J6s", "43s", "95s", "A3o", "63s",
    "Q3s", "84s", "J5s", "98o", "A2o", "Q2s", "J4s", "52s", "73s", "T8o",
    "K8o", "J3s", "T5s", "87o", "42s", "J2s", "T4s", "94s", "62s", "K7o",
    "T3s", "J8o", "Q8o", "83s", "32s", "T2s", "93s", "76o", "K6o", "97o",
    "86o", "92s", "82s", "72s", "K5o", "65o", "T7o", "K4o", "75o", "54o",
    "Q7o", "J7o", "96o", "K3o", "K2o", "64o", "85o", "Q6o", "53o", "Q5o",
    "74o", "T6o", "Q4o", "J6o", "43o", "95o", "63o", "Q3o", "84o", "J5o",
    "Q2o", "J4o", "52o", "73o", "J3o", "T5o", "42o", "J2o", "T4o", "94o",
    "62o", "T3o", "83o", "32o", "T2o", "93o", "92o", "82o", "72o",
]


def _build_preflop_pct() -> dict[str, float]:
    out: dict[str, float] = {}
    seen = 0.0
    for name in _PREFLOP_ORDER:
        combos = 6.0 if len(name) == 2 else (4.0 if name[2] == "s" else 12.0)
        out[name] = (seen + combos * 0.5) / 1326.0
        seen += combos
    return out


PREFLOP_PCT = _build_preflop_pct()


def preflop_percentile(c1: str, c2: str) -> float:
    """Return exact 6-max hand percentile in [0.0, 1.0] (0.002 = AA, 0.025 = AKo, 0.99 = 72o)."""
    r1, s1 = parse_card(c1)
    r2, s2 = parse_card(c2)
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    if hi == lo:
        key = RANKS[hi] + RANKS[lo]
    else:
        key = RANKS[hi] + RANKS[lo] + ("s" if s1 == s2 else "o")
    return PREFLOP_PCT.get(key, 0.95)


class HoldemBot:
    """Cash-game 6-max No-Limit Texas Hold'em bot for OpenPoker."""

    def __init__(self) -> None:
        self.rng = random.Random()
        # Persistent per-player-name stats: [pre_chances, vpip, pfr, post_bets, post_calls, faced_bet, folded_to_bet]
        self.stats: dict[str, list[int]] = {}
        # Per-hand tracking
        self.hand_id: str | None = None
        self.seen_preflop: set[str] = set()
        self.pre_raiser: str | None = None
        self.pre_callers: set[str] = set()
        self.street: str = "preflop"
        self.bet_out: bool = False
        self.raises_this_street: int = 0
        self.postflop_opp_raises: int = 0
        self.opp_raised_this_street: bool = False
        self.opp_raised_last_street: bool = False
        self.opp_checked: set[str] = set()
        self.opp_aggr_streets: Counter[str] = Counter()

    def _st(self, name: str) -> list[int]:
        if name not in self.stats:
            self.stats[name] = [0] * 7
        return self.stats[name]

    def vpip(self, name: str) -> float:
        st = self._st(name)
        return (st[1] + 0.28 * 10) / (st[0] + 10)

    def pfr(self, name: str) -> float:
        st = self._st(name)
        return (st[2] + 0.18 * 10) / (st[0] + 10)

    def aggr(self, name: str) -> float:
        st = self._st(name)
        return (st[3] + 0.32 * 10) / (st[3] + st[4] + st[6] + 10)

    def fold_to_bet(self, name: str) -> float:
        st = self._st(name)
        return (st[6] + 0.45 * 8) / (st[5] + 8)

    def on_hand_start(self, hand_id: str) -> None:
        self.hand_id = hand_id
        self.seen_preflop.clear()
        self.pre_raiser = None
        self.pre_callers.clear()
        self.street = "preflop"
        self.bet_out = False
        self.raises_this_street = 0
        self.postflop_opp_raises = 0
        self.opp_raised_this_street = False
        self.opp_raised_last_street = False
        self.opp_checked.clear()
        self.opp_aggr_streets.clear()

    def on_player_action(self, name: str, action: str, street: str, is_hero: bool = False) -> None:
        if not name:
            return
        if street != self.street:
            if self.street != "preflop":
                self.opp_raised_last_street = self.opp_raised_this_street
            else:
                self.opp_raised_last_street = False
            self.street = street
            self.bet_out = False
            self.raises_this_street = 0
            self.opp_raised_this_street = False
        st = self._st(name)
        if street == "preflop":
            if name not in self.seen_preflop:
                self.seen_preflop.add(name)
                st[0] += 1
                if action in ("call", "raise", "all_in"):
                    st[1] += 1
                if action in ("raise", "all_in"):
                    st[2] += 1
            if action in ("raise", "all_in"):
                self.pre_raiser = name
                self.raises_this_street += 1
            elif action == "call":
                self.pre_callers.add(name)
        else:
            if self.bet_out and action in ("fold", "call", "raise", "all_in"):
                st[5] += 1
                if action == "fold":
                    st[6] += 1
            if action in ("raise", "all_in"):
                st[3] += 1
                if self.bet_out and not is_hero:
                    # Opponent raised an existing postflop bet (not just opening a street)
                    self.postflop_opp_raises += 1
                    self.opp_raised_this_street = True
                self.bet_out = True
                self.raises_this_street += 1
                self.opp_aggr_streets[name] += 1
            elif action == "call":
                st[4] += 1
            elif action == "check":
                self.opp_checked.add(name)

    def monte_carlo_equity(
        self,
        hole: list[str],
        board: list[str],
        n_opp: int,
        samples: int = 350,
    ) -> tuple[float, float, float]:
        """Fast Monte Carlo equity returning (equity, win_prob, lose_prob)."""
        hero_cards = [parse_card(c) for c in hole]
        board_cards = [parse_card(c) for c in board]
        dead = set(hero_cards) | set(board_cards)
        rem = [c for c in DECK_INT if c not in dead]
        need_board = 5 - len(board_cards)
        need_total = need_board + 2 * n_opp

        wins = 0.0
        ties = 0.0
        losses = 0.0
        sample_fn = self.rng.sample
        for _ in range(samples):
            draw = sample_fn(rem, need_total)
            full_board = board_cards + draw[:need_board]
            hero_rank = eval_7(hero_cards + full_board)
            best_opp = (-1,)
            idx = need_board
            for _ in range(n_opp):
                r = eval_7([draw[idx], draw[idx + 1]] + full_board)
                idx += 2
                if r > best_opp:
                    best_opp = r
            if hero_rank > best_opp:
                wins += 1.0
            elif hero_rank == best_opp:
                ties += 1.0
            else:
                losses += 1.0
        inv = 1.0 / samples
        win_p = wins * inv
        tie_p = ties * inv
        lose_p = losses * inv
        return win_p + 0.5 * tie_p, win_p, lose_p

    def decide(
        self,
        hole_cards: list[str],
        board: list[str],
        valid_actions: list[dict],
        pot: int,
        my_stack: int,
        my_bet: int,
        bb: int,
        active_opponents: list[dict],
        hero_name: str,
        players_behind: int,
    ) -> tuple[str, int | None]:
        """Return (action_name, amount_or_None) guaranteed to be legal in valid_actions."""
        acts = {a["action"]: a for a in valid_actions}

        def passive() -> tuple[str, int | None]:
            if "check" in acts:
                return ("check", None)
            if "fold" in acts:
                return ("fold", None)
            if "call" in acts:
                return ("call", None)
            return (next(iter(acts)), None)

        def make_raise(target: int) -> tuple[str, int | None]:
            if "raise" in acts:
                lo = int(acts["raise"].get("min", target))
                hi = int(acts["raise"].get("max", target))
                amt = int(clip(target, lo, hi))
                if amt >= int(0.80 * hi) and "all_in" in acts:
                    return ("all_in", None)
                return ("raise", amt)
            if "all_in" in acts:
                return ("all_in", None)
            if "call" in acts:
                return ("call", None)
            return passive()

        if not hole_cards or len(hole_cards) < 2:
            return passive()

        to_call = int(acts["call"].get("amount", 0)) if "call" in acts else 0
        facing = to_call > 0
        n_opp = max(1, len(active_opponents))
        opp_names = [p.get("name") or f"seat_{p.get('seat', i)}" for i, p in enumerate(active_opponents)]
        eff_stack = min(my_stack + my_bet, max((p.get("stack", my_stack) for p in active_opponents), default=my_stack))
        eff_bb = eff_stack / max(1, bb)

        # ================= PREFLOP =================
        if len(board) == 0:
            pc = preflop_percentile(hole_cards[0], hole_cards[1])
            top_bet = my_bet + to_call

            # Unopened pot (no raise yet, to_call <= bb)
            if not facing or (to_call <= bb and self.pre_raiser is None):
                # Short-stack push/fold (< 12 BB)
                if eff_bb <= 12.0:
                    shove_thresh = clip(0.32 - 0.04 * max(0, players_behind - 1), 0.14, 0.45)
                    if pc < shove_thresh:
                        return make_raise(my_bet + my_stack)
                    return passive()

                # Position-based opening range: BTN ~42%, CO ~30%, MP ~22%, UTG ~17%
                open_width = 0.42 / (1.0 + 0.35 * max(0, players_behind - 1))
                if n_opp == 1:
                    open_width = 0.62
                # Adapt to tight/loose opponents
                avg_vpip = sum(self.vpip(n) for n in opp_names) / n_opp
                open_width *= clip(1.0 + 0.8 * (0.28 - avg_vpip), 0.65, 1.40)

                if pc < open_width:
                    limpers = len(self.pre_callers)
                    return make_raise(int(bb * (2.5 + limpers)))
                return passive()

            # Facing a preflop raise
            raiser = self.pre_raiser or opp_names[0]
            raiser_pfr = self.pfr(raiser)
            pot_odds = to_call / max(1, pot + to_call)

            # 3-bet / 4-bet with premiums
            threebet_thresh = clip(0.08 * (raiser_pfr / 0.18), 0.04, 0.14)
            if pc < threebet_thresh and top_bet < 15 * bb:
                return make_raise(int(top_bet * 3.0))
            if pc < 0.035:  # AA, KK, QQ, AKs
                return make_raise(my_bet + my_stack)

            # Call with playable hands getting good pot odds
            defend_thresh = clip(0.30 * (raiser_pfr / 0.18) - 0.35 * pot_odds, 0.06, 0.38)
            if to_call <= 3.0 * bb and pc < defend_thresh:
                return ("call", None)
            if to_call <= 8.0 * bb and pc < 0.14:
                return ("call", None)
            if pc < 0.06:  # Strong premiums call shoves
                return ("call", None)
            return passive()

        # ================= POSTFLOP =================
        samples = 450 if len(board) == 5 else 320
        eq, win_p, lose_p = self.monte_carlo_equity(hole_cards, board, n_opp, samples=samples)

        # Hard-protected River Nut / Board-Lock Freeroll (lose_p == 0 -> never fold!)
        if len(board) == 5 and lose_p <= 0.005:
            if win_p <= 0.005:
                # Board lock (guaranteed split): overbet/shove freeroll
                return make_raise(my_bet + max(int(pot * 1.25), bb))
            return make_raise(my_bet + max(int(pot * 0.90), bb))

        avg_fold = sum(self.fold_to_bet(n) for n in opp_names) / n_opp
        avg_aggr = sum(self.aggr(n) for n in opp_names) / n_opp

        # Determine our actual made hand category (0=high, 1=pair, 2=two-pair, 3=trips, 4=straight, 5=flush, 6=FH+)
        hero_cat = eval_7([parse_card(c) for c in hole_cards + board])[0]

        # Check scary board textures (3+ of one suit on turn/river)
        b_cards = [parse_card(c) for c in board]
        suit_cnts = Counter(s for _, s in b_cards)
        flush_board = max(suit_cnts.values()) >= 3

        if facing:
            bet_ratio = to_call / max(1, pot - to_call)
            to_call_bb = to_call / max(1, bb)

            # Never hero-call river bets with High Card (nothing)
            if len(board) == 5 and hero_cat == 0:
                return passive()

            # Deep-stack BB-based commitment guards (prevents bleeding 500-1000 BB with 1-pair/2-pair when deep!)
            if hero_cat <= 1:
                if to_call_bb > 60.0:
                    return passive()
                if (self.postflop_opp_raises >= 1 or self.raises_this_street >= 2) and to_call_bb > 25.0:
                    return passive()
            elif hero_cat == 2:
                if self.postflop_opp_raises >= 2 and to_call_bb > 120.0:
                    return passive()
                if flush_board and self.raises_this_street >= 2 and to_call_bb > 60.0:
                    return passive()
            elif hero_cat == 3:
                if flush_board and self.postflop_opp_raises >= 2 and to_call_bb > 150.0:
                    return passive()

            # Cumulative range discount across ALL postflop opponent raises
            lean = clip(1.4 - 1.6 * avg_aggr, 0.4, 1.3)
            raise_pen = 0.50 * max(self.postflop_opp_raises, max(0, self.raises_this_street - 1))
            if flush_board and len(board) == 5 and self.raises_this_street >= 2 and hero_cat <= 2:
                raise_pen += 0.90
            adj_eq = eq ** (1.0 + (0.35 * lean + raise_pen) * min(bet_ratio, 2.5))
            pot_odds = to_call / max(1, pot + to_call)

            # Never re-raise more than once on a street unless we have straight/flush/full house+
            can_value_raise = (
                ("raise" in acts or "all_in" in acts)
                and (self.raises_this_street <= 1 or hero_cat >= 4)
            )
            if can_value_raise and adj_eq > 0.82:
                return make_raise(my_bet + to_call + int(0.75 * (pot + to_call)))

            if adj_eq > pot_odds + 0.03:
                return ("call", None)
            return passive()

        # Checked to us (not facing a bet)
        # Never donk-bet into an opponent who raised us on the previous street unless we have a monster (straight+)
        if self.opp_raised_last_street and hero_cat < 4:
            return passive()

        value_thresh = 0.58 + clip((avg_fold - 0.45) * 0.15, -0.06, 0.06)
        if self.postflop_opp_raises >= 1 and hero_cat <= 2:
            value_thresh += 0.14  # Pot-control medium hands after facing earlier postflop raise
        if eq > value_thresh:
            strong = clip((eq - value_thresh) / max(0.05, 1.0 - value_thresh), 0.0, 1.0)
            bet_mult = 0.42 + 0.45 * strong
            if avg_fold < 0.32:
                bet_mult *= 1.15  # Value bet bigger vs calling stations
            return make_raise(my_bet + max(int(pot * bet_mult), bb))

        # C-bet dry flops as the preflop raiser heads-up with high-equity unpaired hands (e.g. AK on Q-5-2)
        if len(board) == 3 and n_opp == 1 and self.pre_raiser == hero_name and eq > 0.44:
            if self.rng.random() < 0.60:
                return make_raise(my_bet + max(int(pot * 0.38), bb))

        # Polarized bluffing / c-betting / capped-range stabbing
        bluff_cap = 0.24 if len(board) == 5 else 0.34
        if n_opp <= 2 and eq < bluff_cap and avg_fold > 0.30:
            chance = 0.16 * clip((avg_fold / 0.45) ** 2, 0.0, 2.5)
            if self.pre_raiser == hero_name:
                chance *= 1.45
            if all(n in self.opp_checked and self.opp_aggr_streets[n] == 0 for n in opp_names):
                chance *= 1.40
            if n_opp == 2:
                chance *= 0.45
            if self.rng.random() < chance:
                return make_raise(my_bet + max(int(pot * 0.58), bb))

        return passive()
