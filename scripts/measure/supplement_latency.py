"""One process, one shared C=24 measurement, one warm-up and 20 timed samples."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.supplement import check_and_score, head, load_method, methods, samples
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt
from measure_parallel_latency_K30 import grwmmse_parallel_vectorized


def solver(key, n, h, s, a, noise):
    kw = dict(H=h, S=s, P_max=.2, noise=noise, max_iter=n, user_weights=a,
              delta=1e-6, V_init=None)
    if key == "WMMSE":
        return wmmse_solver_fixedS_jt(**kw)
    if key == "G-R-WMMSE":
        return grwmmse_solver_fixedS(**kw, mode="parallel", beta=.7, beta_decay=.1)
    if key == "GR-vectorized":
        return grwmmse_parallel_vectorized(**kw, beta=.7, beta_decay=.1)[0]
    raise ValueError(key)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def vector_quality(cf, h, s, a, dest, device):
    # Batch size only affects this additional equivalence test, never timing.
    rows = []
    for i in range(0, len(h), 20):
        hh = h[i:i+20].to(device, dtype=torch.complex128)
        ss = s[i:i+20].to(device)
        aa = a[i:i+20].to(device, dtype=torch.float64)
        v, snaps, _ = grwmmse_parallel_vectorized(
            hh, ss, .2, cf.noise_power, 100, aa, delta=1e-6, snapshot_steps=[10])
        for budget, beam in [(10, snaps[10]), (100, v)]:
            scores, power, leak = check_and_score(cf, hh, ss, aa, beam)
            rows.append(pd.DataFrame(dict(device=device, budget=budget,
                sample_id=np.arange(i, i+len(hh)), wsr=scores.cpu().numpy(),
                power=power.cpu().numpy(), leakage=leak.cpu().numpy())))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(dest / f"vector_quality_{device}.csv", index=False)
    return table


@torch.inference_mode()
def benchmark(args):
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    cf, h, s, a = samples(30)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    run_id = datetime.now(timezone.utc).isoformat()
    meta = dict(run_id=run_id, cpu=platform.processor(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if "cuda" in devices else None,
                batch=1, torch_threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), warmup=1, timed=20,
                seed=42, samples="maps 0-1 in order, all 10 fades, warm-up reuses #0",
                scope="Resident inputs. Solver including initializer or inference head including mask and projection. No scoring, association or I/O.",
                models={})
    rows = []
    for device in devices:
        jobs = [(key, 0) for key in methods(30)]
        if device == "cpu":
            jobs += [(key, n) for key in ("WMMSE", "G-R-WMMSE")
                     for n in (1, 2, 3, 5, 10, 20, 50, 100)]
        jobs += [("GR-vectorized", n) for n in (10, 100)]
        for key, n in jobs:
            if n == 0:
                model, provenance = load_method(key, cf, args.root, device)
                if meta["models"].setdefault(key, provenance) != provenance:
                    raise RuntimeError("Checkpoint changed during timing")
                hp = (h[:20] * (1/math.sqrt(cf.noise_power))).to(device)
                sp, ap = s[:20].to(device), a[:20].to(device)
                def call(i):
                    return head(key, model, hp[i:i+1], sp[i:i+1], ap[i:i+1], cf.P_max)
            else:
                hp = h[:20].to(device, dtype=torch.complex128)
                sp, ap = s[:20].to(device), a[:20].to(device, dtype=torch.float64)
                def call(i):
                    return solver(key, n, hp[i], sp[i], ap[i], cf.noise_power)
            call(0)
            beams, times = [], []
            for sid in range(20):
                sync(device)
                start = time.perf_counter_ns()
                beam = call(sid)
                sync(device)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                beams.append(beam)
                times.append(elapsed)
            v = torch.stack(beams) if n else torch.cat(beams)
            scores, p, leak = check_and_score(cf, h[:20].to(device, dtype=v.dtype), sp, ap, v)
            for sid, t in enumerate(times):
                rows.append(dict(run_id=run_id, device=device, method=key, budget=n,
                                 sample_id=sid, ms=t, wsr=float(scores[sid]),
                                 power=float(p[sid]), leakage=float(leak[sid])))
            pd.DataFrame(rows).to_csv(dest / "latency_samples.csv", index=False)
            print(f"{device} {key} {n} {np.mean(times):.5f} ms", flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby(["device", "method", "budget"]).ms.agg(
        ["count", "mean", "median", "std", "min", "max"]).reset_index()
    summary.to_csv(dest / "latency.csv", index=False)
    for device in devices:
        vec = vector_quality(cf, h, s, a, dest, device)
        ref = pd.read_csv(args.solvers / "G-R-WMMSE_K30" / "samples.csv")
        pairs = vec.merge(ref, on=["budget", "sample_id"], validate="one_to_one")
        if len(pairs) != 2000:
            raise RuntimeError("Incomplete vectorization audit")
        meta[f"vector_max_abs_delta_{device}"] = float((pairs.wsr_x - pairs.wsr_y).abs().max())
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    (dest / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "solvers", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    benchmark(parser.parse_args())
