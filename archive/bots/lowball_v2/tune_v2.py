"""Cross-entropy search over LowBotV2 PARAMS against a realistic mixed tournament field
(V2 champions + V1 tuned + V1 untuned + diverse AI styles + house bots).
Writes bots/lowball_v2/params.json.

    uv run python bots/lowball_v2/tune_v2.py MINUTES
"""

import importlib.util
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "bots" / "lowball"))
sys.path.insert(0, str(ROOT / "examples"))

import numpy as np

import bot as B1
import sim
from allin.house import HOUSE_BOTS
from starter_bot import StarterBot

# Load LowBotV2 cleanly
_spec = importlib.util.spec_from_file_location("bot_v2", HERE / "bot.py")
B2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B2)

# Snapshot V1 untuned defaults and V1 tuned params
V1_TUNED = dict(B1.PARAMS)
V1_UNTUNED = {
    "shove_bb": 11.0, "call_q": 0.30, "open_btn": 0.40, "open_decay": 0.30,
    "open_size": 2.5, "limp": 1.2, "adapt": 0.8, "range_mult": 1.2,
    "size_tight": 0.5, "reraise_tight": 0.45, "commit": 0.30, "call_margin": 0.04,
    "threebet": 0.63, "three_size": 3.0, "defend_margin": 0.10, "mw_pre": 0.85,
    "risk": 0.15, "range_raiser": 1.4, "range_caller": 0.8, "mw": 0.8,
    "value_eq": 0.60, "bet_small": 0.45, "bet_big": 0.90, "bluff": 0.20,
    "bluff_size": 0.60, "aggr_bonus": 1.5, "bet_disc": 0.60, "river_beta": 0.40,
    "river_bluff": 0.12, "raise_eq": 0.82, "raise_frac": 0.80, "post_margin": 0.02,
}

BOUNDS = {
    "shove_bb": (6.0, 22.0), "call_q": (0.08, 0.55), "open_btn": (0.16, 0.70), "open_decay": (0.05, 0.70),
    "open_size": (2.0, 3.8), "limp_sb": (1.0, 2.2), "adapt": (0.0, 1.8), "range_mult": (0.6, 2.2),
    "size_tight": (0.0, 1.2), "reraise_tight": (0.20, 0.90), "commit": (0.15, 0.60),
    "call_margin": (-0.04, 0.15), "threebet": (0.55, 0.82), "three_size": (2.3, 4.0),
    "defend_margin": (0.0, 0.25), "mw_pre": (0.65, 1.0), "icm_weight": (0.0, 1.2),
    "range_raiser": (0.4, 2.0), "range_caller": (0.0, 1.8), "mw": (0.3, 1.3),
    "value_eq": (0.45, 0.78), "bet_small": (0.25, 0.80), "bet_big": (0.55, 1.60), "bluff": (0.0, 0.60),
    "bluff_size": (0.35, 1.10), "aggr_bonus": (0.8, 2.5), "capped_bonus": (1.0, 2.5),
    "bet_disc": (0.1, 1.6), "river_beta": (0.15, 0.85), "river_bluff": (0.02, 0.35),
    "raise_eq": (0.70, 0.96), "raise_frac": (0.45, 1.35), "post_margin": (-0.02, 0.18),
    "trap_rate": (0.0, 0.45),
}
KEYS = list(BOUNDS)
LO = np.array([BOUNDS[k][0] for k in KEYS], float)
HI = np.array([BOUNDS[k][1] for k in KEYS], float)

STYLES = [
    {"open_btn": 0.22, "defend_margin": 0.16, "bluff": 0.05, "value_eq": 0.68},  # nit AI
    {"open_btn": 0.70, "bluff": 0.45, "value_eq": 0.50, "threebet": 0.56, "bet_big": 1.35},  # maniac AI
    {"open_btn": 0.25, "defend_margin": 0.0, "post_margin": -0.02, "bluff": 0.03},  # passive calling AI
    {"shove_bb": 18.0, "call_q": 0.20, "commit": 0.22},  # shover AI
]


def params(x):
    return {k: float(v) for k, v in zip(KEYS, x)}


def opponent(spec, seed):
    if isinstance(spec, str):
        if spec == "starter":
            return StarterBot()
        if spec == "v1_tuned":
            return B1.LowBot(V1_TUNED)
        if spec == "v1_untuned":
            return B1.LowBot(V1_UNTUNED)
        return HOUSE_BOTS[spec](seed)
    return B2.LowBotV2(spec)


def field(rng, champions):
    out = []
    for _ in range(5):
        u = rng.random()
        if u < 0.30:
            out.append(rng.choice(champions[-6:]))
        elif u < 0.50:
            out.append("v1_tuned")
        elif u < 0.65:
            out.append("v1_untuned")
        elif u < 0.80:
            out.append(rng.choice(STYLES))
        elif u < 0.90:
            out.append("tag")
        elif u < 0.95:
            out.append("starter")
        elif u < 0.98:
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
        bots.insert(seat, B2.LowBotV2(cand))
        total += sim.play_table(bots, seed)[seat]
    return total / len(seeds)


def main():
    minutes = float(sys.argv[1])
    start = time.time()
    mean = np.clip([B2.PARAMS[k] for k in KEYS], LO, HI)
    mean = (mean - LO) / (HI - LO)
    std = np.full(len(KEYS), 0.18)
    champions = [dict(B2.PARAMS)]
    rng = np.random.default_rng(int(start))
    pop, elite = 48, 12
    ncpu = max(1, min(12, (os.cpu_count() or 4) - 1))
    with Pool(ncpu) as pool:
        gen = 0
        while time.time() - start < minutes * 60:
            gen += 1
            X = np.clip(rng.normal(mean, std, (pop, len(KEYS))), 0, 1)
            X[0] = mean
            tables = min(72 + gen * 8, 180)
            seeds = [gen * 100000 + i for i in range(tables)]
            jobs = [(params(LO + x * (HI - LO)), seeds, champions) for x in X]
            scores = np.array(pool.map(evaluate, jobs, chunksize=1))
            best = np.argsort(-scores)[:elite]
            w = np.log(elite + 0.5) - np.log(np.arange(1, elite + 1))
            w /= w.sum()
            new = w @ X[best]
            spread = np.sqrt(w @ (X[best] - mean) ** 2)
            std = np.maximum(0.6 * spread + 0.4 * std, 0.04)
            mean = new
            current = params(LO + mean * (HI - LO))
            if gen % 2 == 0:
                champions.append(current)
            (HERE / "params.json").write_text(json.dumps(current, indent=1))
            print(
                f"gen {gen} tables {tables} mean-cand {scores[0]:.2f} best {scores.max():.2f} "
                f"avg {scores.mean():.2f} std {std.mean():.3f} t {time.time() - start:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
