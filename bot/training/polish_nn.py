"""Low-LR polish of bots/gemini/nn.npz against BOTH strong bots (lowball_tuned2, Ultra-Nit, Maniac, Gemini)
AND weak/house bots (tag, starter, caller, random). Never modifies bots/lowball/.

    uv run python bots/gemini/polish_nn.py MINUTES CORES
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

tuned_zip = ROOT / "bots" / "lowball_tuned2.zip"
if not tuned_zip.exists():
    tuned_zip = ROOT / "bots" / "lowball_tuned.zip"
with zipfile.ZipFile(tuned_zip) as zf:
    TUNED_P = json.loads(zf.read("params.json"))

NIT_P = dict(TUNED_P, open_btn=0.14, defend_margin=0.25, post_margin=0.18, bluff=0.04, value_eq=0.68)
MANIAC_P = dict(TUNED_P, open_btn=0.65, threebet=0.55, bluff=0.45, bet_big=1.35, defend_margin=0.05)


def make_opp(spec, seed):
    if isinstance(spec, str):
        if spec == "tuned":
            return B1.LowBot(TUNED_P)
        if spec == "nit":
            return B1.LowBot(NIT_P)
        if spec == "maniac":
            return B1.LowBot(MANIAC_P)
        if spec == "starter":
            return StarterBot()
        return HOUSE_BOTS[spec](seed)
    return BG.GeminiBot(nn_weights=spec)


def sample_field(rng, theta):
    out = []
    for _ in range(5):
        u = rng.random()
        if u < 0.25:
            out.append(theta)
        elif u < 0.50:
            out.append("tuned")
        elif u < 0.60:
            out.append("nit")
        elif u < 0.70:
            out.append("maniac")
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


def eval_val_chunk(job):
    theta, seeds = job
    g_h2h, t_h2h, g_house = 0.0, 0.0, 0.0
    for s in seeds:
        # 1. H2H vs tuned2
        bots = [BG.GeminiBot(nn_weights=theta) for _ in range(3)] + [B1.LowBot(TUNED_P) for _ in range(3)]
        res = sim.play_table(bots, s)
        g_h2h += sum(res[:3]) / 3.0
        t_h2h += sum(res[3:]) / 3.0
        # 2. vs house bots
        hbots = [
            BG.GeminiBot(nn_weights=theta),
            HOUSE_BOTS["tag"](s), HOUSE_BOTS["tag"](s + 1), HOUSE_BOTS["tag"](s + 2),
            HOUSE_BOTS["caller"](s), HOUSE_BOTS["random"](s),
        ]
        g_house += sim.play_table(hbots, s + 50000)[0]
    return g_h2h, t_h2h, g_house


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    ncpu = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    start = time.time()

    nn_path = HERE / "nn.npz"
    out_path = HERE / "nn_polished.npz"
    theta = np.load(nn_path)["weights"].astype(np.float64)
    print(f"Polishing from {nn_path.name} (norm={np.linalg.norm(theta):.3f}) vs {tuned_zip.name}", flush=True)

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    lr = 0.012
    sigma = 0.045
    pairs = 20
    rng = np.random.default_rng(int(start))

    val_seeds = list(range(600000, 600120))
    chunks = [val_seeds[i::ncpu] for i in range(ncpu)]

    with Pool(ncpu) as pool:
        res = pool.map(eval_val_chunk, [(theta, c) for c in chunks])
        gh0 = sum(r[0] for r in res) / len(val_seeds)
        th0 = sum(r[1] for r in res) / len(val_seeds)
        gw0 = sum(r[2] for r in res) / len(val_seeds)
        best_combo = gh0 + 0.5 * gw0
        print(f"step 0 baseline: H2H Gemini={gh0:.2f} vs tuned={th0:.2f} | House={gw0:.2f} | combo={best_combo:.2f}", flush=True)

        step = 0
        while time.time() - start < minutes * 60:
            step += 1
            eps_list = [rng.standard_normal(BG.NN_SIZE) for _ in range(pairs)]
            seeds = [2000000 + step * 1000 + i for i in range(44)]
            jobs = [(theta, eps, sigma, seeds) for eps in eps_list]
            out = pool.map(eval_pair, jobs)

            diffs = np.array([p - n for p, n in out], dtype=np.float64)
            norm_d = diffs / (diffs.std() + 1e-8)
            grad = sum(d * eps for d, eps in zip(norm_d, eps_list)) / (pairs * sigma)
            grad -= 0.01 * theta
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * (grad * grad)
            m_hat = m / (1.0 - 0.9 ** step)
            v_hat = v / (1.0 - 0.999 ** step)
            theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            avg_s = float(np.mean([(p + n) / 2.0 for p, n in out]))
            print(f"step {step} avg {avg_s:.2f} |diff| {np.mean(np.abs(diffs)):.2f} norm {np.linalg.norm(theta):.3f} t {time.time()-start:.0f}s", flush=True)

            if step % 3 == 0:
                res = pool.map(eval_val_chunk, [(theta, c) for c in chunks])
                gh = sum(r[0] for r in res) / len(val_seeds)
                th = sum(r[1] for r in res) / len(val_seeds)
                gw = sum(r[2] for r in res) / len(val_seeds)
                combo = gh + 0.5 * gw
                tag = ""
                if combo > best_combo and gh >= gh0 - 0.3:
                    best_combo = combo
                    np.savez(out_path, weights=theta.astype(np.float32))
                    tag = " *SAVED*"
                print(f"  val: H2H Gemini={gh:.2f} vs tuned={th:.2f} | House={gw:.2f} | combo={combo:.2f}{tag}", flush=True)


if __name__ == "__main__":
    main()
