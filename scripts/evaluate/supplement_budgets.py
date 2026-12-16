"""Re-score short K=30 runs through the same SINR head as the 100-step rows."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from supplement_solvers import collect, init_worker
from cf_mimo.evaluation.supplement import check_and_score
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt


SHORT = (1, 2, 3, 5, 10, 20, 50)


@torch.inference_mode()
def score_budgets(task):
    name, sid, h, s, a, noise = task
    cf = SimpleNamespace(noise_power=noise, P_max=.2)
    h = torch.from_numpy(h).to(torch.complex128)
    s = torch.from_numpy(s).float()
    a = torch.from_numpy(a).double()
    rows = []
    for n in SHORT:
        kwargs = dict(H=h, S=s, P_max=.2, noise=noise, max_iter=n,
                      user_weights=a, V_init=None, delta=1e-6, return_trace=True)
        if name == "G-R-WMMSE":
            v, t = grwmmse_solver_fixedS(**kwargs, mode="parallel", beta=.7,
                                        beta_decay=.1, rho_tilde=None)
        else:
            v, t = wmmse_solver_fixedS_jt(**kwargs)
        w, p, leak = check_and_score(cf, h[None], s[None], a[None], v[None])
        rows.append(dict(algorithm=name, K=30, budget=n, sample_id=sid,
                         map_idx=sid//10, fade_idx=sid%10, wsr=w.item(),
                         executed=len(t)-1, final_max_power=p.item(), leakage=leak.item(),
                         internal_wsr=t[-1]))
    return rows


def evaluate(pool, output, name):
    folder = output / f"{name}_K30"
    tasks, hashes = collect(30, name)
    meta = json.loads((folder / "inputs.json").read_text())
    if any(meta[k] != v for k, v in hashes.items()):
        raise RuntimeError("The input panel differs from the 100-iteration run")
    target = folder / "short_budgets.csv"
    if target.exists():
        raise FileExistsError(target)
    rows = []
    for i, batch in enumerate(pool.imap_unordered(score_budgets, tasks), 1):
        rows.extend(batch)
        if i % 100 == 0:
            print(name, i, "of 1000", flush=True)
    d = pd.DataFrame(rows).sort_values(["sample_id", "budget"])
    ref = pd.read_csv(folder / "samples.csv").query("budget < 100")
    keys = ["sample_id", "budget", "executed", "algorithm", "K", "map_idx", "fade_idx"]
    pair = d.merge(ref, on=keys, validate="one_to_one")
    if (len(pair) != 7000 or not np.allclose(pair.internal_wsr, pair.wsr_y, atol=1e-10, rtol=0)
            or (pair.wsr_x - pair.wsr_y).abs().max() > 1e-5):
        raise ValueError("Short run does not match the corresponding 100-iteration trace")
    d.to_csv(target, index=False)
    print(name, "maximum head vs. trace delta", (pair.wsr_x - pair.wsr_y).abs().max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solvers", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--methods", nargs="+", default=["G-R-WMMSE", "WMMSE"],
                        choices=["G-R-WMMSE", "WMMSE"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
        for key in args.methods:
            evaluate(pool, args.solvers, key)
