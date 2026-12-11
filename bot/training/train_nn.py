"""Train the 14->16->4 residual MLP (nn.npz) for GeminiBot via Antithetic Evolution Strategies.
Never modifies bots/lowball/. Uses 4 cores by default to share CPU cleanly.

    uv run python bots/gemini/train_nn.py MINUTES [CORES]
"""

import importlib.util
import json
import os
import random
import sys
import time
import zipfile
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

_spec = importlib.util.spec_from_file_location("gemini_bot", HERE / "bot.py")
BG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BG)

# Snapshot lowball_tuned.zip params without touching bots/lowball/
with zipfile.ZipFile(ROOT / "bots" / "lowball_tuned.zip") as zf:
    TUNED_PARAMS = json.loads(zf.read("params.json"))


def make_opp(spec, seed):
    if isinstance(spec, str):
        if spec == "tuned":
            return B1.LowBot(TUNED_PARAMS)
        if spec == "starter":
            return StarterBot()
        return HOUSE_BOTS[spec](seed)
    return BG.GeminiBot(nn_weights=spec)


def sample_field(rng, theta):
    out = []
    for _ in range(5):
        u = rng.random()
        if u < 0.35:
            out.append(theta)
        elif u < 0.70:
            out.append("tuned")
        elif u < 0.85:
            out.append("tag")
        elif u < 0.93:
            out.append("starter")
        elif u < 0.97:
            out.append("caller")
        else:
            out.append("random")
    return out


def eval_pair(job):
    theta, eps, sigma, seeds = job
    w_pos = theta + sigma * eps
    w_neg = theta - sigma * eps
    s_pos, s_neg = 0.0, 0.0
    for seed in seeds:
        rng = random.Random(seed)
        random.seed(seed)
        specs = sample_field(rng, theta)
        seat = rng.randrange(6)

        bots_p = [make_opp(sp, seed + i) for i, sp in enumerate(specs)]
        bots_p.insert(seat, BG.GeminiBot(nn_weights=w_pos))
        s_pos += sim.play_table(bots_p, seed)[seat]

        bots_n = [make_opp(sp, seed + i) for i, sp in enumerate(specs)]
        bots_n.insert(seat, BG.GeminiBot(nn_weights=w_neg))
        s_neg += sim.play_table(bots_n, seed)[seat]

    n = len(seeds)
    return s_pos / n, s_neg / n


def eval_h2h_chunk(job):
    theta, seeds = job
    g_pts, t_pts = 0.0, 0.0
    for seed in seeds:
        bots = [BG.GeminiBot(nn_weights=theta) for _ in range(3)] + [B1.LowBot(TUNED_PARAMS) for _ in range(3)]
        res = sim.play_table(bots, seed)
        g_pts += sum(res[:3]) / 3.0
        t_pts += sum(res[3:]) / 3.0
    return g_pts, t_pts


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    ncpu = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    start = time.time()

    nn_path = HERE / "nn.npz"
    if nn_path.exists():
        theta = np.load(nn_path)["weights"].astype(np.float64)
        print(f"Resumed nn.npz (norm={np.linalg.norm(theta):.4f})", flush=True)
    else:
        theta = np.zeros(BG.NN_SIZE, dtype=np.float64)
        print(f"Starting fresh from zeros (dim={BG.NN_SIZE})", flush=True)

    # Adam state for ES
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    lr = 0.03
    sigma = 0.08
    pairs = 16  # 32 antithetic evaluations per step
    rng = np.random.default_rng(int(start))

    # Held-out validation seeds (completely disjoint from training seeds 1_000_000+)
    val_seeds = list(range(900000, 900120))
    best_val = -1.0

    with Pool(ncpu) as pool:
        # Baseline validation at step 0
        chunks = [val_seeds[i::ncpu] for i in range(ncpu)]
        res = pool.map(eval_h2h_chunk, [(theta, c) for c in chunks])
        g0 = sum(r[0] for r in res) / len(val_seeds)
        t0 = sum(r[1] for r in res) / len(val_seeds)
        best_val = g0
        print(f"step 0 baseline H2H (120 fresh tables): Gemini={g0:.2f} vs lowball_tuned={t0:.2f}", flush=True)

        step = 0
        while time.time() - start < minutes * 60:
            step += 1
            eps_list = [rng.standard_normal(BG.NN_SIZE) for _ in range(pairs)]
            seeds = [1000000 + step * 1000 + i for i in range(40)]
            jobs = [(theta, eps, sigma, seeds) for eps in eps_list]
            out = pool.map(eval_pair, jobs)

            diffs = np.array([p - n for p, n in out], dtype=np.float64)
            std_d = diffs.std() + 1e-8
            norm_d = diffs / std_d
            grad = sum(d * eps for d, eps in zip(norm_d, eps_list)) / (pairs * sigma)

            # Adam ascent step with mild L2 weight decay
            grad -= 0.01 * theta
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            m_hat = m / (1.0 - 0.9 ** step)
            v_hat = v / (1.0 - 0.999 ** step)
            theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            avg_score = float(np.mean([(p + n) / 2.0 for p, n in out]))
            print(
                f"step {step} avg {avg_score:.2f} |diff| {np.mean(np.abs(diffs)):.2f} "
                f"norm {np.linalg.norm(theta):.3f} t {time.time() - start:.0f}s",
                flush=True,
            )

            if step % 3 == 0:
                res = pool.map(eval_h2h_chunk, [(theta, c) for c in chunks])
                gv = sum(r[0] for r in res) / len(val_seeds)
                tv = sum(r[1] for r in res) / len(val_seeds)
                tag = ""
                if gv > best_val:
                    best_val = gv
                    np.savez(nn_path, weights=theta.astype(np.float32))
                    tag = " *SAVED*"
                print(f"  val H2H (120 fresh): Gemini={gv:.2f} vs lowball_tuned={tv:.2f}{tag}", flush=True)


if __name__ == "__main__":
    main()
