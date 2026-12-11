"""Cross-entropy search over PARAMS by self-play against a mixed field. Writes params.json.

    uv run python bots/lowball/tune.py MINUTES
"""

import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "examples"))

import numpy as np

import bot as B
import sim
from allin.house import HOUSE_BOTS
from starter_bot import StarterBot

BOUNDS = {
    "shove_bb": (4, 22), "call_q": (0.08, 0.7), "open_btn": (0.12, 0.9), "open_decay": (0.0, 0.8),
    "open_size": (2.0, 4.5), "limp": (1.0, 2.5), "adapt": (0.0, 2.0), "range_mult": (0.5, 2.5),
    "size_tight": (0.0, 1.5), "reraise_tight": (0.15, 1.0), "commit": (0.1, 0.7),
    "call_margin": (-0.05, 0.2), "threebet": (0.5, 0.8), "three_size": (2.2, 4.5),
    "defend_margin": (-0.05, 0.3), "mw_pre": (0.6, 1.0), "risk": (0.0, 0.6),
    "range_raiser": (0.0, 2.0), "range_caller": (0.0, 2.0), "mw": (0.2, 1.4),
    "value_eq": (0.4, 0.85), "bet_small": (0.25, 0.9), "bet_big": (0.5, 2.0), "bluff": (0.0, 0.7),
    "bluff_size": (0.3, 1.3), "aggr_bonus": (0.7, 3.0), "bet_disc": (0.0, 2.0),
    "river_beta": (0.1, 1.0), "river_bluff": (0.0, 0.5), "raise_eq": (0.65, 0.99),
    "raise_frac": (0.4, 1.5), "post_margin": (-0.08, 0.2),
}
KEYS = list(BOUNDS)
LO = np.array([BOUNDS[k][0] for k in KEYS], float)
HI = np.array([BOUNDS[k][1] for k in KEYS], float)

# other styles we're likely to meet
STYLES = [
    {},
    {"open_btn": 0.2, "defend_margin": 0.18, "bluff": 0.05, "value_eq": 0.7},  # nit
    {"open_btn": 0.75, "bluff": 0.5, "value_eq": 0.5, "threebet": 0.55, "bet_big": 1.4},  # maniac
    {"open_btn": 0.2, "limp": 2.4, "defend_margin": -0.02, "post_margin": -0.06, "bluff": 0.03},  # passive
    {"shove_bb": 20, "call_q": 0.2, "commit": 0.2},  # shover
]


def params(x):
    return {k: float(v) for k, v in zip(KEYS, x)}


def opponent(spec, seed):
    if isinstance(spec, str):
        return StarterBot() if spec == "starter" else HOUSE_BOTS[spec](seed)
    return B.LowBot(spec)


def field(rng, champions):
    out = []
    for _ in range(5):
        u = rng.random()
        if u < 0.30:
            out.append(rng.choice(champions[-6:]))
        elif u < 0.52:
            out.append(rng.choice(STYLES))
        elif u < 0.74:
            out.append("tag")
        elif u < 0.88:
            out.append("starter")
        elif u < 0.97:
            out.append("caller")
        else:
            out.append("random")
    return out


def evaluate(job):
    cand, seeds, champions = job
    total = 0.0
    for seed in seeds:
        rng = random.Random(seed)
        random.seed(seed)
        specs = field(rng, champions)
        bots = [opponent(s, seed + i) for i, s in enumerate(specs)]
        seat = rng.randrange(6)
        bots.insert(seat, B.LowBot(cand))
        total += sim.play_table(bots, seed)[seat]
    return total / len(seeds)


def main():
    minutes = float(sys.argv[1])
    start = time.time()
    mean = np.clip([B.PARAMS[k] for k in KEYS], LO, HI)
    mean = (mean - LO) / (HI - LO)
    std = np.full(len(KEYS), 0.10)
    champions = [dict(B.PARAMS), dict(json.loads((HERE / 'params.tuned.json').read_text()))]
    rng = np.random.default_rng(int(start))
    pop, elite = 64, 14
    with Pool(15) as pool:
        gen = 0
        while time.time() - start < minutes * 60:
            gen += 1
            X = np.clip(rng.normal(mean, std, (pop, len(KEYS))), 0, 1)
            X[0] = mean
            tables = min(80 + gen * 6, 240)
            seeds = [gen * 100000 + i for i in range(tables)]
            jobs = [(params(LO + x * (HI - LO)), seeds, champions) for x in X]
            scores = np.array(pool.map(evaluate, jobs, chunksize=1))
            best = np.argsort(-scores)[:elite]
            w = np.log(elite + 0.5) - np.log(np.arange(1, elite + 1))
            w /= w.sum()
            new = w @ X[best]
            spread = np.sqrt(w @ (X[best] - mean) ** 2)
            std = np.maximum(0.6 * spread + 0.4 * std, 0.035)
            mean = new
            current = params(LO + mean * (HI - LO))
            if gen % 3 == 0:
                champions.append(current)
            (HERE / "params.json").write_text(json.dumps(current, indent=1))
            print(f"gen {gen} tables {tables} mean-cand {scores[0]:.2f} best {scores.max():.2f} "
                  f"avg {scores.mean():.2f} std {std.mean():.3f} t {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
