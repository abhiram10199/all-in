"""Build tables.json for the bot. Needs eval7 (offline only): pip install eval7
Run: python gen_tables.py [scale]   (scale 1 = quick, 4 = better)"""

import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import eval7

from features import CARD, N_DRAW, N_MADE, RANKS, SUITS, bucket, hand_class

DECK = [r + s for r in RANKS for s in SUITS]
E7 = {c: eval7.Card(c) for c in DECK}
SCALE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
QS = [0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]


def class_combo(idx):
    a, b = divmod(idx, 13)
    if a == b:
        return RANKS[a] + "s", RANKS[a] + "h"
    if a > b:
        return RANKS[a] + "s", RANKS[b] + "s"
    return RANKS[b] + "s", RANKS[a] + "h"


def class_combos(idx):
    a, b = divmod(idx, 13)
    out = []
    for i, s1 in enumerate(SUITS):
        for j, s2 in enumerate(SUITS):
            if a == b and j > i:
                out.append((RANKS[a] + s1, RANKS[a] + s2))
            elif a > b and i == j:
                out.append((RANKS[a] + s1, RANKS[b] + s2))
            elif a < b and i != j:
                out.append((RANKS[b] + s1, RANKS[a] + s2))
    return out


def share(mine, others):
    """Equity share of one showdown vs a list of opponent scores."""
    best = max(others)
    if mine > best:
        return 1.0
    if mine < best:
        return 0.0
    return 1.0 / (1 + sum(1 for o in others if o == mine))


def preflop_job(idx, trials=4000):
    rng = random.Random(idx)
    hole = class_combo(idx)
    rest = [c for c in DECK if c not in hole]
    h = [E7[c] for c in hole]
    tot = [0.0] * 5
    for _ in range(trials):
        d = rng.sample(rest, 15)
        board = [E7[c] for c in d[10:]]
        me = eval7.evaluate(h + board)
        opp = [eval7.evaluate([E7[d[2 * k]], E7[d[2 * k + 1]]] + board) for k in range(5)]
        for n in range(1, 6):
            tot[n - 1] += share(me, opp[:n])
    return [t / trials for t in tot]


def vsrange_job(args):
    idx, ranked = args
    hole = [eval7.Card(c) for c in class_combo(idx)]
    out = []
    for q in QS:
        k = max(1, sum(1 for _ in ranked[: int(round(q * 169))]))
        rng_str = ",".join(name for name in ranked[:k])
        hr = eval7.HandRange(rng_str)
        out.append(eval7.py_hand_vs_range_monte_carlo(hole, hr, [], 3000 * SCALE))
    return out


def class_name(idx):
    a, b = divmod(idx, 13)
    if a == b:
        return RANKS[a] * 2
    if a > b:
        return RANKS[a] + RANKS[b] + "s"
    return RANKS[b] + RANKS[a] + "o"


def postflop_job(args):
    street, seed, trials = args
    nb = {"flop": 3, "turn": 4, "river": 5}[street]
    rng = random.Random(seed)
    tot = [[[0.0] * 5 for _ in range(N_DRAW)] for _ in range(N_MADE)]
    cnt = [[0] * N_DRAW for _ in range(N_MADE)]
    for _ in range(trials):
        d = rng.sample(DECK, 17)
        hole, board = d[:2], d[2:7]
        made, draw = bucket([CARD[c] for c in hole], [CARD[c] for c in board[:nb]])
        b = [E7[c] for c in board]
        me = eval7.evaluate([E7[c] for c in hole] + b)
        opp = [eval7.evaluate([E7[d[7 + 2 * k]], E7[d[8 + 2 * k]]] + b) for k in range(5)]
        cnt[made][draw] += 1
        for n in range(1, 6):
            tot[made][draw][n - 1] += share(me, opp[:n])
    return tot, cnt


if __name__ == "__main__":
    with Pool() as pool:
        pre = pool.starmap(preflop_job, [(i, 4000 * SCALE) for i in range(169)])
        # rank hands by equity vs 2 random hands, weighted
        order = sorted(range(169), key=lambda i: -(pre[i][0] + pre[i][1] + pre[i][2]))
        combos = [len(class_combos(i)) for i in range(169)]
        pct = [0.0] * 169
        acc = 0
        for i in order:
            pct[i] = (acc + combos[i] / 2) / 1326  # combo-weighted percentile, 0 = best
            acc += combos[i]
        ranked = [class_name(i) for i in order]
        vr = pool.map(vsrange_job, [(i, ranked) for i in range(169)])
        post = {}
        for street in ("flop", "turn", "river"):
            parts = pool.map(postflop_job, [(street, s, 60000 * SCALE) for s in range(4)])
            tot = [[[0.0] * 5 for _ in range(N_DRAW)] for _ in range(N_MADE)]
            cnt = [[0] * N_DRAW for _ in range(N_MADE)]
            for t, c in parts:
                for m in range(N_MADE):
                    for dr in range(N_DRAW):
                        cnt[m][dr] += c[m][dr]
                        for n in range(5):
                            tot[m][dr][n] += t[m][dr][n]
            post[street] = [
                [[round(tot[m][dr][n] / cnt[m][dr], 4) if cnt[m][dr] >= 30 else None for n in range(5)]
                 for dr in range(N_DRAW)]
                for m in range(N_MADE)
            ]
            post[street + "_n"] = cnt
    # fill sparse buckets from the nearest made level with the same opponent count
    for street in ("flop", "turn", "river"):
        t = post[street]
        for m in range(N_MADE):
            for dr in range(N_DRAW):
                for n in range(5):
                    if t[m][dr][n] is None:
                        t[m][dr][n] = t[m][0][n] if t[m][0][n] is not None else round(0.5 + 0.05 * m, 4)
    out = {
        "pre": [[round(x, 4) for x in row] for row in pre],
        "pct": [round(x, 4) for x in pct],
        "qs": QS,
        "vr": [[round(x, 4) for x in row] for row in vr],
        "post": {s: post[s] for s in ("flop", "turn", "river")},
    }
    Path(__file__).with_name("tables.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote tables.json; top 10:", ranked[:10])
