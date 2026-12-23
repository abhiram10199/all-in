"""Standard 6-max No-Limit Texas Hold'em bot for OpenPoker (v2.6 — 16k-Hand River Calibration).

Upgrades in v2.6 (calibrated from 16,264 real OpenPoker hands):
- Fixes the -200k chip river:call leak (1-pair river calls in >15 BB pots won only 16-23% of the time!)
- Adds 4-straight board detection alongside 3+/4-flush and paired board detection
- Tightens river calling discipline for cat=1/2/3 on big river bets/raises while preserving
  full value-betting/overbetting (+465k across flop/turn/river raises!)
"""

from __future__ import annotations

import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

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
        kicker = max(r for r in range(12, -1, -1) if counts[r] > 0 and r != quads[0])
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


def combo_pct(c1: tuple[int, int], c2: tuple[int, int]) -> float:
    """Fast percentile lookup for two parsed (rank, suit) cards."""
    r1, s1 = c1
    r2, s2 = c2
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    if hi == lo:
        key = RANKS[hi] + RANKS[lo]
    else:
        key = RANKS[hi] + RANKS[lo] + ("s" if s1 == s2 else "o")
    return PREFLOP_PCT.get(key, 0.95)


def preflop_percentile(c1: str, c2: str) -> float:
    return combo_pct(parse_card(c1), parse_card(c2))


def is_pair_or_suited_connector(c1: str, c2: str) -> bool:
    r1, s1 = parse_card(c1)
    r2, s2 = parse_card(c2)
    if r1 == r2:
        return True
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    if s1 == s2 and (hi - lo <= 2 or hi == 12):  # suited connectors/gappers & suited aces
        return True
    return False


def has_4_straight(board_cards: list[tuple[int, int]]) -> bool:
    """Return True if the board contains 4 distinct ranks within any 5-rank straight window."""
    ranks = sorted({r for r, _ in board_cards})
    if 12 in ranks:
        ranks = [-1] + ranks  # Ace plays low for A-2-3-4-5
    if len(ranks) < 4:
        return False
    for i in range(len(ranks) - 3):
        if ranks[i + 3] - ranks[i] <= 4:
            return True
    return False


def effective_category(hole_cards: list[str], board: list[str]) -> int:
    """Return effective hand strength category (0..8), downgrading fake two-pair on paired boards
    and weak (< J-high) flushes on 4-flush boards so commitment guards don't overvalue them."""
    h_cards = [parse_card(c) for c in hole_cards]
    b_cards = [parse_card(c) for c in board]
    raw_rank = eval_7(h_cards + b_cards)
    cat = raw_rank[0]

    # Paired board: if we have "two pair" (cat == 2) only because the board is paired,
    # it plays like one pair (cat = 1), not real two pair!
    b_rank_counts = Counter(r for r, _ in b_cards)
    board_paired = max(b_rank_counts.values(), default=0) >= 2
    if cat == 2 and board_paired:
        return 1

    # 4-flush board: a flush using only 1 hole card below Jack (< rank 9) is a weak bluff-catcher
    b_suit_counts = Counter(s for _, s in b_cards)
    if cat == 5 and max(b_suit_counts.values(), default=0) >= 4:
        f_suit = max(b_suit_counts, key=lambda s: b_suit_counts[s])
        hero_f_ranks = [r for r, s in h_cards if s == f_suit]
        if not hero_f_ranks or max(hero_f_ranks) < 9:  # below Jack
            return 1

    return cat


class HoldemBot:
    """Range-vs-range 6-max No-Limit Texas Hold'em bot for OpenPoker."""

    def __init__(self, stats_path: Path | None = None) -> None:
        self.rng = random.Random()
        self.stats_path = stats_path
        # Persistent per-player stats: [0:pre_chances, 1:vpip, 2:pfr, 3:post_bets, 4:post_calls, 5:faced_bet, 6:folded_to_bet]
        self.stats: dict[str, list[int]] = {}
        self._hands_since_save = 0
        if self.stats_path and self.stats_path.exists():
            try:
                loaded = json.loads(self.stats_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.stats = {k: list(v) for k, v in loaded.items() if isinstance(v, list) and len(v) == 7}
            except Exception:
                pass

        # Per-hand state
        self.hand_id: str | None = None
        self.seen_preflop: set[str] = set()
        self.pre_raiser: str | None = None
        self.pre_raises: int = 0
        self.pre_callers: set[str] = set()
        self.street: str = "preflop"
        self.bet_out: bool = False
        self.raises_this_street: int = 0
        self.postflop_opp_raises: int = 0
        self.opp_raised_this_street: bool = False
        self.opp_raised_last_street: bool = False
        self.opp_checked: set[str] = set()
        self.opp_aggr_streets: Counter[str] = Counter()

    def save_stats(self) -> None:
        if not self.stats_path:
            return
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            self.stats_path.write_text(json.dumps(self.stats), encoding="utf-8")
        except Exception:
            pass

    def _st(self, name: str) -> list[int]:
        if name not in self.stats:
            self.stats[name] = [0] * 7
        return self.stats[name]

    def seed_hud_stats(
        self,
        name: str,
        sample_size: int,
        vpip: float | None,
        pfr: float | None,
        af: float | None,
        wtsd: float | None,
        bluff_pct: float | None = None,
    ) -> None:
        if not name or sample_size < 10:
            return
        n = min(int(sample_size), 60)
        st = self._st(name)
        if vpip is not None:
            st[0] = n
            st[1] = int(round(clip(vpip, 0.05, 0.95) * n))
        if pfr is not None:
            st[2] = int(round(clip(pfr, 0.02, 0.90) * n))
        if af is not None:
            aggr_p = clip(af / (af + 1.5), 0.10, 0.85)
            if bluff_pct is not None and bluff_pct > 0.25:
                aggr_p = clip(aggr_p + 0.12, 0.10, 0.90)
            st[3] = int(round(aggr_p * n))
            st[4] = int(round((1.0 - aggr_p) * n * 0.6))
        if wtsd is not None:
            fold_p = clip(0.72 - 1.15 * wtsd, 0.15, 0.78)
            st[5] = n
            st[6] = int(round(fold_p * n))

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
        self.pre_raises = 0
        self.pre_callers.clear()
        self.street = "preflop"
        self.bet_out = False
        self.raises_this_street = 0
        self.postflop_opp_raises = 0
        self.opp_raised_this_street = False
        self.opp_raised_last_street = False
        self.opp_checked.clear()
        self.opp_aggr_streets.clear()
        self._hands_since_save += 1
        if self._hands_since_save >= 10:
            self._hands_since_save = 0
            self.save_stats()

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
                self.pre_raises += 1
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
                    self.postflop_opp_raises += 1
                    self.opp_raised_this_street = True
                self.bet_out = True
                self.raises_this_street += 1
                self.opp_aggr_streets[name] += 1
            elif action == "call":
                st[4] += 1
            elif action == "check":
                self.opp_checked.add(name)

    def _estimate_opp_range(self, name: str) -> float:
        """Estimate top-q preflop range width for opponent `name` based on preflop & postflop actions."""
        if self.pre_raiser == name:
            if self.pre_raises >= 2:
                q = clip(self.pfr(name) * 0.55, 0.05, 0.16)
            else:
                q = clip(self.pfr(name) * 1.25, 0.12, 0.42)
        elif name in self.pre_callers:
            q = clip(self.vpip(name) * 1.15, 0.18, 0.55)
        else:
            q = clip(self.vpip(name) * 1.35, 0.30, 0.85)
        aggr_st = self.opp_aggr_streets.get(name, 0)
        if aggr_st >= 2:
            q *= 0.72
        elif aggr_st == 1:
            q *= 0.86
        return clip(q, 0.05, 1.0)

    def exact_river_equity(
        self,
        hole: list[str],
        board: list[str],
        opp_name: str,
        facing: bool,
        bet_ratio: float,
    ) -> tuple[float, float, float]:
        """Exact deterministic 100% river equity vs opponent's estimated range (heads-up)."""
        hero_cards = [parse_card(c) for c in hole]
        board_cards = [parse_card(c) for c in board]
        dead = set(hero_cards) | set(board_cards)
        rem = [c for c in DECK_INT if c not in dead]
        hero_rank = eval_7(hero_cards + board_cards)

        q = self._estimate_opp_range(opp_name)
        opp_ranks = []
        for c1, c2 in combinations(rem, 2):
            pc = combo_pct(c1, c2)
            w = 1.0 if pc <= q else (0.12 if pc <= q + 0.15 else 0.02)
            opp_ranks.append((eval_7([c1, c2] + board_cards), w))

        if facing:
            opp_ranks.sort(key=lambda x: x[0], reverse=True)
            total_w = sum(w for _, w in opp_ranks)
            # 16,264-hand OpenPoker calibration: opponents heavily under-bluff river bets & raises
            aggr_factor = clip(self.aggr(opp_name) / 0.34, 0.38, 1.9)
            raise_shrink = 0.35 ** max(0, self.raises_this_street - 1)
            beta = clip(0.32 * aggr_factor * raise_shrink / (1.0 + 0.60 * min(bet_ratio, 3.0)), 0.04, 0.65)
            bluff_w = clip(0.05 * aggr_factor * raise_shrink, 0.01, 0.16)

            cum = 0.0
            narrowed = []
            for rk, w in opp_ranks:
                in_val = cum <= beta * total_w
                cum += w
                narrowed.append((rk, w if in_val else w * bluff_w))
            opp_ranks = narrowed

        win_w = tie_w = lose_w = 0.0
        for rk, w in opp_ranks:
            if hero_rank > rk:
                win_w += w
            elif hero_rank == rk:
                tie_w += w
            else:
                lose_w += w
        tot = win_w + tie_w + lose_w
        if tot <= 0:
            return 0.5, 0.0, 0.0
        return (win_w + 0.5 * tie_w) / tot, win_w / tot, lose_w / tot

    def range_monte_carlo_equity(
        self,
        hole: list[str],
        board: list[str],
        opp_names: list[str],
        samples: int = 320,
    ) -> tuple[float, float, float]:
        """Range-weighted Monte Carlo equity (samples opponent hands from their estimated top-q range)."""
        hero_cards = [parse_card(c) for c in hole]
        board_cards = [parse_card(c) for c in board]
        dead = set(hero_cards) | set(board_cards)
        rem = [c for c in DECK_INT if c not in dead]
        need_board = 5 - len(board_cards)
        opp_qs = [self._estimate_opp_range(n) for n in opp_names]

        all_combos = list(combinations(rem, 2))
        opp_pools: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []
        for q in opp_qs:
            pool = [ab for ab in all_combos if combo_pct(ab[0], ab[1]) <= q]
            if len(pool) < 15:
                pool = all_combos
            opp_pools.append(pool)

        wins = ties = losses = 0.0
        choice = self.rng.choice
        sample_fn = self.rng.sample
        valid_samples = 0

        for _ in range(samples):
            used: set[tuple[int, int]] = set()
            opp_hands = []
            ok = True
            for pool in opp_pools:
                for _attempt in range(8):
                    c1, c2 = choice(pool)
                    if c1 not in used and c2 not in used:
                        used.add(c1)
                        used.add(c2)
                        opp_hands.append((c1, c2))
                        break
                else:
                    ok = False
                    break
            if not ok:
                continue

            if need_board > 0:
                avail_board = [c for c in rem if c not in used]
                full_board = board_cards + sample_fn(avail_board, need_board)
            else:
                full_board = board_cards

            hero_rank = eval_7(hero_cards + full_board)
            best_opp = (-1,)
            for c1, c2 in opp_hands:
                r = eval_7([c1, c2] + full_board)
                if r > best_opp:
                    best_opp = r
            if hero_rank > best_opp:
                wins += 1.0
            elif hero_rank == best_opp:
                ties += 1.0
            else:
                losses += 1.0
            valid_samples += 1

        if valid_samples == 0:
            return 0.5, 0.5, 0.5
        inv = 1.0 / valid_samples
        return (wins + 0.5 * ties) * inv, wins * inv, losses * inv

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
                if amt >= int(0.82 * hi) and "all_in" in acts:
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

            if not facing or (to_call <= bb and self.pre_raiser is None):
                if eff_bb <= 12.0:
                    shove_thresh = clip(0.34 - 0.04 * max(0, players_behind - 1), 0.14, 0.48)
                    if pc < shove_thresh:
                        return make_raise(my_bet + my_stack)
                    return passive()

                open_width = 0.44 / (1.0 + 0.34 * max(0, players_behind - 1))
                if n_opp == 1:
                    open_width = 0.65
                avg_vpip = sum(self.vpip(n) for n in opp_names) / n_opp
                open_width *= clip(1.0 + 0.85 * (0.28 - avg_vpip), 0.65, 1.45)

                limpers = len(self.pre_callers)
                if pc < open_width:
                    size_mult = (3.2 + limpers) if limpers > 0 else 2.5
                    return make_raise(int(bb * size_mult))
                return passive()

            raiser = self.pre_raiser or opp_names[0]
            raiser_pfr = self.pfr(raiser)
            pot_odds = to_call / max(1, pot + to_call)
            to_call_bb = to_call / max(1, bb)

            # 3-bet / 4-bet: tighter on 4-bets (pre_raises >= 2) so we don't 4-bet AJo to 30 BB!
            if self.pre_raises <= 1:
                threebet_thresh = clip(0.08 * (raiser_pfr / 0.18), 0.04, 0.14)
            else:
                threebet_thresh = 0.032  # Only 4-bet AA, KK, QQ, AKs, AKo
            if pc < threebet_thresh and top_bet < 18 * bb:
                return make_raise(int(min(top_bet * 3.0, my_bet + 120 * bb)))
            if pc < 0.005:  # Pocket Aces: always go for stacks
                return make_raise(my_bet + my_stack)
            if pc < 0.020 and to_call_bb <= 250.0:  # KK, QQ, AKs up to 250 BB
                return make_raise(my_bet + my_stack)

            # Deep-stack implied-odds set-mining & suited connectors (when >= 50 BB deep vs <= 3.5 BB open)
            if eff_bb >= 50.0 and to_call <= 3.5 * bb and self.pre_raises <= 1:
                if is_pair_or_suited_connector(hole_cards[0], hole_cards[1]) and pc < 0.45:
                    return ("call", None)

            # Calling huge (> 350 BB) preflop shoves: only AA, or KK vs loose-aggressive raiser
            if to_call_bb > 350.0:
                if pc < 0.005 or (pc < 0.010 and raiser_pfr > 0.24):
                    return ("call", None)
                return passive()

            defend_thresh = clip(0.32 * (raiser_pfr / 0.18) - 0.35 * pot_odds, 0.06, 0.40)
            if to_call <= 3.0 * bb and pc < defend_thresh:
                return ("call", None)
            if to_call <= 10.0 * bb and pc < 0.12:
                return ("call", None)
            if pc < 0.040 and to_call_bb <= 180.0:
                return ("call", None)
            return passive()

        # ================= POSTFLOP =================
        bet_ratio = to_call / max(1, pot - to_call) if facing else 0.0
        if len(board) == 5 and n_opp == 1:
            eq, win_p, lose_p = self.exact_river_equity(hole_cards, board, opp_names[0], facing, bet_ratio)
        else:
            samples = 340 if len(board) == 5 else 280
            eq, win_p, lose_p = self.range_monte_carlo_equity(hole_cards, board, opp_names, samples=samples)

        if len(board) == 5 and lose_p <= 0.005:
            if win_p <= 0.005:
                return make_raise(my_bet + max(int(pot * 1.25), bb))
            return make_raise(my_bet + max(int(pot * 1.20), bb))

        avg_fold = sum(self.fold_to_bet(n) for n in opp_names) / n_opp
        avg_aggr = sum(self.aggr(n) for n in opp_names) / n_opp
        hero_cat = effective_category(hole_cards, board)

        b_cards = [parse_card(c) for c in board]
        suit_cnts = Counter(s for _, s in b_cards)
        flush_board = max(suit_cnts.values()) >= 3
        straight_board = has_4_straight(b_cards)
        scary_board = flush_board or straight_board

        if facing:
            to_call_bb = to_call / max(1, bb)
            on_river = len(board) == 5

            if on_river and hero_cat == 0:
                return passive()

            # 16k-hand calibrated river & deep-stack commitment guards
            if hero_cat <= 1:
                if on_river:
                    # 1-pair river calls in >15 BB pots won only 16-23% across 16k hands (-167k bleed!)
                    if self.raises_this_street >= 2:
                        return passive()
                    if to_call_bb > 12.0 and not (to_call <= 0.25 * pot and eq > 0.60):
                        return passive()
                    if scary_board and to_call_bb > 8.0:
                        return passive()
                else:
                    if to_call_bb > 80.0:
                        return passive()
                    if (self.postflop_opp_raises >= 1 or self.raises_this_street >= 2) and to_call_bb > 35.0 and eq < 0.84:
                        return passive()
            elif hero_cat == 2:
                if on_river:
                    if self.raises_this_street >= 2 and to_call_bb > 35.0:
                        return passive()
                    if scary_board and to_call_bb > 28.0:
                        return passive()
                if self.postflop_opp_raises >= 2 and to_call_bb > 100.0:
                    return passive()
            elif hero_cat == 3:
                if on_river and scary_board and (self.raises_this_street >= 2 or self.postflop_opp_raises >= 2) and to_call_bb > 55.0:
                    return passive()
                if scary_board and self.postflop_opp_raises >= 2 and to_call_bb > 120.0:
                    return passive()

            if on_river and n_opp == 1:
                adj_eq = eq
            else:
                lean = clip(1.3 - 1.4 * avg_aggr, 0.4, 1.25)
                raise_pen = 0.42 * max(self.postflop_opp_raises, max(0, self.raises_this_street - 1))
                adj_eq = eq ** (1.0 + (0.28 * lean + raise_pen) * min(bet_ratio, 2.5))
            pot_odds = to_call / max(1, pot + to_call)

            can_value_raise = (
                ("raise" in acts or "all_in" in acts)
                and (self.raises_this_street <= 1 or hero_cat >= 4)
            )
            if can_value_raise and adj_eq > 0.80:
                raise_mult = 1.05 if (hero_cat >= 3 and avg_fold < 0.40) else 0.75
                return make_raise(my_bet + to_call + int(raise_mult * (pot + to_call)))

            # Calibrated river calling margin (OpenPoker bots under-bluff rivers)
            if on_river:
                call_margin = 0.085 if to_call_bb > 10.0 else 0.04
            else:
                call_margin = 0.025
            if adj_eq > pot_odds + call_margin:
                return ("call", None)
            return passive()

        # Never donk-bet into an opponent who raised us on the previous street unless we have a real monster (straight+)
        if self.opp_raised_last_street and hero_cat < 4:
            return passive()

        value_thresh = 0.56 + clip((avg_fold - 0.45) * 0.16, -0.07, 0.06)
        if self.postflop_opp_raises >= 1 and hero_cat <= 2:
            value_thresh += 0.12
        if eq > value_thresh:
            strong = clip((eq - value_thresh) / max(0.05, 1.0 - value_thresh), 0.0, 1.0)
            bet_mult = 0.42 + 0.48 * strong
            if len(board) >= 4 and eq > 0.86 and hero_cat >= 2 and avg_fold < 0.42:
                bet_mult = clip(1.15 + 0.35 * (0.42 - avg_fold) / 0.25, 1.15, 1.50)
            elif avg_fold < 0.34:
                bet_mult *= 1.15
            elif avg_fold > 0.56:
                bet_mult *= 0.82
            return make_raise(my_bet + max(int(pot * bet_mult), bb))

        if len(board) == 3 and n_opp == 1 and self.pre_raiser == hero_name and eq > 0.42:
            if self.rng.random() < 0.65:
                return make_raise(my_bet + max(int(pot * 0.38), bb))

        bluff_cap = 0.24 if len(board) == 5 else 0.34
        if n_opp <= 2 and eq < bluff_cap and avg_fold > 0.32:
            chance = 0.17 * clip((avg_fold / 0.45) ** 2, 0.0, 2.6)
            if self.pre_raiser == hero_name:
                chance *= 1.45
            if all(n in self.opp_checked and self.opp_aggr_streets[n] == 0 for n in opp_names):
                chance *= 1.45
            if n_opp == 2:
                chance *= 0.45
            if self.rng.random() < chance:
                return make_raise(my_bet + max(int(pot * 0.55), bb))

        return passive()
