"""Recompute the TCOM solver curves. No imported WSRs enter these results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import EvalConfig, generate_test_set, sinr_metric
from cf_mimo.evaluation.util import _prepare_weights, build_topk_association_batch
from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@torch.inference_mode()
def solve(task):
    name, sid, h, s, a, noise = task
    h = torch.from_numpy(h).to(torch.complex128)
    s = torch.from_numpy(s).float()
    a = torch.from_numpy(a).double()
    kwargs = dict(H=h, S=s, P_max=.2, noise=noise, max_iter=100,
                  user_weights=a, V_init=None, delta=1e-6, return_trace=True)
    if name == "G-R-WMMSE":
        v, trace = grwmmse_solver_fixedS(**kwargs, mode="parallel", beta=.7,
                                        beta_decay=.1, rho_tilde=None)
    else:
        v, trace = wmmse_solver_fixedS_jt(**kwargs)
    power = float(v.abs().square().sum((1, 2)).max())
    leak = float((v * (1 - s[:, None])).abs().max())
    rates = torch.log2(1 + sinr_metric(None, h[None], v[None], s[None], a[None], noise)[0])
    score = float((a * rates).sum())
    if (not np.isfinite(trace).all() or not torch.isfinite(rates).all()
            or power > .2 * (1 + 1e-6) or leak > 1e-10
            or abs(score - trace[-1]) > 1e-5):
        raise ValueError((name, sid, power, leak, score, trace[-1]))
    return sid, rates.numpy(), np.asarray(trace), power, leak


def collect(k, name):
    cfg = EvalConfig(K_list=[k], num_maps=100, test_size=10, seed=42, use_hotspot=True)
    tasks = []
    hashes = [hashlib.sha256() for _ in range(3)]
    for m in range(100):
        cf, h = generate_test_set(cfg, k, m)
        n = float(cf.config.noise_power)
        s = build_topk_association_batch(h, cf)
        a = _prepare_weights(h * (1 / math.sqrt(n)))
        for digest, x in zip(hashes, (h, s, a)):
            digest.update(x.numpy().tobytes())
        for j in range(10):
            tasks.append((name, m * 10 + j, h[j].numpy(), s[j].numpy(), a[j].numpy(), n))
    return tasks, dict(zip(("channels", "supports", "weights"), [x.hexdigest() for x in hashes]))


def evaluate(pool, dest, k, name):
    start = time.perf_counter()
    folder = dest / f"{name}_K{k}"
    folder.mkdir(exist_ok=True)
    tasks, hashes = collect(k, name)
    evidence = dict(K=k, algorithm=name, seed=42, maps=100, fades=10,
                    max_iter=100, delta=1e-6, noise=tasks[0][-1], **hashes)
    for rel in ("src/cf_mimo/solvers/wmmse.py", "src/cf_mimo/evaluation/heads.py",
                "scripts/evaluate/supplement_solvers.py"):
        evidence[rel] = hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()
    path = folder / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != evidence:
        raise ValueError(f"Protocol or solver changed in {folder}")
    path.write_text(json.dumps(evidence, indent=2))
    pending = [t for t in tasks if not (folder / f"{t[1]:04d}.npz").exists()]
    for i, (sid, rates, trace, power, leak) in enumerate(
            pool.imap_unordered(solve, pending, chunksize=1), 1001 - len(pending)):
        tmp = folder / f"{sid:04d}.tmp"
        with tmp.open("wb") as stream:
            np.savez(stream, rates=rates, trace=trace, max_power=power, leak=leak)
        tmp.replace(tmp.with_suffix(".npz"))
        if i % 50 == 0:
            print(f"{name} K={k} {i}/1000 {time.perf_counter()-start:.1f}s", flush=True)
    rows = []
    for _, sid, _, _, a, _ in tasks:
        with np.load(folder / f"{sid:04d}.npz") as f:
            t = f["trace"]
            score = float(a.astype(float) @ f["rates"])
            if not np.isfinite(score) or abs(score - t[-1]) > 1e-5:
                raise ValueError((name, k, sid))
            for budget in ([1, 2, 3, 5, 10, 20, 50, 100] if k == 30 else [100]):
                executed = min(budget, len(t) - 1)
                rows.append((name, k, budget, sid, sid // 10, sid % 10,
                             score if budget == 100 else t[executed], executed,
                             float(f["max_power"]) if budget == 100 else None))
    data = pd.DataFrame(rows, columns=["algorithm", "K", "budget", "sample_id", "map_idx",
                                      "fade_idx", "wsr", "executed", "final_max_power"])
    data.to_csv(folder / "samples.csv", index=False)
    print(name, k, data.groupby("budget").wsr.agg(["mean", "std", "count"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(1)
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
        for name in ["G-R-WMMSE", "WMMSE"]:
            for k in ([20, 40, 50, 30, 10] if name == "G-R-WMMSE" else [30, 10, 20, 40, 50]):
                evaluate(pool, args.output, k, name)


if __name__ == "__main__":
    main()
