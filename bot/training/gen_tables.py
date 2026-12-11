"""Build tables.npz: lowball equities. Suits never matter, so everything is keyed by ranks.

Ranks are 0..12 for A,2..K.  uv run python bots/lowball/gen_tables.py
"""

from itertools import combinations_with_replacement as cwr
from math import comb
from pathlib import Path

import numpy as np

from allin.cards import low_rank

R = "A23456789TJQK"
HOLES = list(cwr(range(13), 2))
BOARDS = {n: list(cwr(range(13), n)) for n in (3, 4, 5)}
INDEX = {n: {b: i for i, b in enumerate(BOARDS[n])} for n in (3, 4, 5)}


def counts(sets):
    out = np.zeros((len(sets), 13), np.int64)
    for i, s in enumerate(sets):
        for r in s:
            out[i, r] += 1
    return out


HC = counts(HOLES)
I = np.array([h[0] for h in HOLES])
J = np.array([h[1] for h in HOLES])
CHOOSE = np.array([[comb(n, k) for k in range(6)] for n in range(5)], np.float64)


def combos(rem):
    """rem: (..., 13) cards left of each rank. Ways to deal each of the 91 holes."""
    a, b = rem[..., I], rem[..., J]
    return np.where(I == J, a * (a - 1) / 2, a * b)


def strengths():
    keys = np.zeros((len(BOARDS[5]), 91), np.int64)
    for bi, board in enumerate(BOARDS[5]):
        for hi, hole in enumerate(HOLES):
            cards = [R[r] + "s" for r in board + hole]
            if max(cards.count(c) for c in cards) > 4:
                continue
            k = low_rank(cards)
            v = 0
            for x in (list(k) + [0] * 6)[:6]:
                v = v * 16 + x
            keys[bi, hi] = v
    _, inv = np.unique(keys, return_inverse=True)
    return inv.reshape(keys.shape).astype(np.uint16)  # lower is better


def main():
    S = strengths()
    print("strengths done", flush=True)
    full = combos(np.full(13, 4))

    # preflop: M[h, o] = equity of h against o
    BC = counts(BOARDS[5])
    M = np.zeros((91, 91))
    for h in range(91):
        rem = 4 - HC[h] - HC  # (91 opp, 13)
        ok = (rem >= 0).all(1)
        rem = np.clip(rem, 0, 4)
        w = np.ones((91, len(BC)))
        for r in range(13):
            w *= CHOOSE[rem[:, r]][:, BC[:, r]]
        win = (S[:, [h]] < S).T + 0.5 * (S[:, [h]] == S).T
        tot = w.sum(1)
        M[h] = np.where(ok & (tot > 0), (w * win).sum(1) / np.maximum(tot, 1), 0.5)
    pair_w = combos(np.clip(4 - HC, 0, 4))  # (h, o) card removal
    vs_random = (M * pair_w).sum(1) / pair_w.sum(1)
    order = np.argsort(-vs_random)
    pct = np.zeros(91)  # share of dealt hands that are better (midpoint)
    seen = 0.0
    for h in order:
        pct[h] = (seen + full[h] / 2) / full.sum()
        seen += full[h]
    print("preflop done; best:", [R[HOLES[h][0]] + R[HOLES[h][1]] for h in order[:10]], flush=True)

    def top(q):
        """Fraction of each hole class that is inside the top q of hands."""
        start = pct - full / full.sum() / 2
        return np.clip((q - start) / (full / full.sum()), 0, 1)

    QS = [0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.32, 0.4, 0.5, 0.65, 0.8, 1.0]
    VR = np.stack([(M * pair_w * top(q)).sum(1) / np.maximum((pair_w * top(q)).sum(1), 1e-9) for q in QS], 1)

    RANGES = [1.0, 0.45, 0.18]
    weights = [top(q) for q in RANGES]
    E5 = np.zeros((len(BOARDS[5]), 91, len(RANGES)))
    for bi, board in enumerate(BOARDS[5]):
        bc = np.bincount(board, minlength=13)
        c = combos(np.clip(4 - bc - HC, 0, 4))
        s = S[bi]
        win = (s[:, None] < s[None, :]) + 0.5 * (s[:, None] == s[None, :])
        for k, rw in enumerate(weights):
            w = c * rw
            E5[bi, :, k] = (w * win).sum(1) / np.maximum(w.sum(1), 1e-9)
    print("river done", flush=True)

    def back(n, later):
        """Average the next street's equity over the card to come."""
        out = np.zeros((len(BOARDS[n]), 91, len(RANGES)))
        for bi, board in enumerate(BOARDS[n]):
            bc = np.bincount(board, minlength=13)
            left = np.clip(4 - bc - HC, 0, 4).astype(float)  # (91, 13)
            nxt = [INDEX[n + 1][tuple(sorted(board + (r,)))] for r in range(13)]
            out[bi] = np.einsum("hr,rhk->hk", left, later[nxt]) / left.sum(1)[:, None]
        return out

    E4 = back(4, E5)
    E3 = back(3, E4)
    q = lambda a: np.round(a * 255).astype(np.uint8)
    np.savez(Path(__file__).with_name("tables.npz"), S=S, E3=q(E3), E4=q(E4), VR=VR.astype(np.float32),
             pct=pct.astype(np.float32), qs=np.array(QS, np.float32), ranges=np.array(RANGES, np.float32))
    print("written")


if __name__ == "__main__":
    main()
