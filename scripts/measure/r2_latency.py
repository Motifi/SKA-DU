"""R2: same batch-1 timing scope as supplement_latency, all main GR points vectorized."""
from datetime import datetime, timezone
import json
import math
import os
import platform
import time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r2 import GRID, OUT, TIMED, model_root, quality
from cf_mimo.evaluation.supplement import samples, load_method, head, check_and_score
from measure_parallel_latency_K30 import grwmmse_parallel_vectorized
from supplement_latency import sync, solver


def jobs(device):
    for key in TIMED:
        yield key, 0, torch.complex64
    if device == "cpu":
        for it in GRID:
            yield "WMMSE", it, torch.complex128
    for dtype in (torch.complex128, torch.complex64):
        for it in GRID:
            yield "G-R-WMMSE", it, dtype


@torch.inference_mode()
def benchmark():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available()
    dest = OUT / "timing"
    dest.mkdir(exist_ok=False, parents=True)
    cf, h, s, a = samples(30)
    run_id = datetime.now(timezone.utc).isoformat()
    meta = dict(run_id=run_id, cpu=platform.processor(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), batch=1, torch_threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), warmup=1, timed=20,
                seed=42, samples="maps 0-1 in order, all 10 fades, warm-up reuses #0",
                scope="Resident inputs. Solver including initializer or inference head including mask and projection. No scoring, association or I/O.",
                gr="grwmmse_parallel_vectorized", delta=1e-6, beta=.7, beta_decay=.1, models={})
    rows = []
    for device in ("cpu", "cuda"):
        for key, n, dtype in jobs(device):
            sp = s[:20].to(device)
            if n == 0:
                model, item = load_method(key, cf, model_root(key), device)
                saved = json.loads((quality(key) / "inputs.json").read_text())
                if meta["models"].setdefault(key, item) != item or item.get("sha256") != saved.get("sha256"):
                    raise ValueError(f"Timing checkpoint mismatch for {key}")
                hp = (h[:20] * (1 / math.sqrt(cf.noise_power))).to(device)
                ap = a[:20].to(device)

                def call(i):
                    return head(key, model, hp[i:i+1], sp[i:i+1], ap[i:i+1], cf.P_max)
            else:
                hp = h[:20].to(device, dtype=dtype)
                ap = a[:20].to(device, dtype=hp.real.dtype)

                def call(i):
                    if key == "WMMSE":
                        return solver(key, n, hp[i], sp[i], ap[i], cf.noise_power)
                    return grwmmse_parallel_vectorized(
                        hp[i], sp[i], cf.P_max, cf.noise_power, n, ap[i],
                        delta=1e-6, beta=.7, beta_decay=.1, compute_dtype=dtype)[0]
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
            assert v.dtype == dtype
            if n:
                v = v.to(torch.complex128)
            w, p, leak = check_and_score(cf, h[:20].to(device, dtype=v.dtype), sp, ap.to(v.real.dtype), v)
            for sid, t in enumerate(times):
                rows.append(dict(run_id=run_id, device=device, method=key, budget=n,
                                 implementation=("grwmmse_parallel_vectorized" if key == "G-R-WMMSE"
                                                 else "AP-sequential" if n else "forward"),
                                 dtype=str(dtype).split(".")[-1], sample_id=sid, ms=t,
                                 wsr=float(w[sid]), power=float(p[sid]), leakage=float(leak[sid])))
            pd.DataFrame(rows).to_csv(dest / "latency_samples.csv", index=False)
            print(device, key, n, dtype, round(np.mean(times), 5), "ms", flush=True)
    df = pd.DataFrame(rows)
    df.groupby(["device", "method", "budget", "implementation", "dtype"]).ms.agg(
        ["count", "mean", "median", "std", "min", "max"]).reset_index().to_csv(
            dest / "latency.csv", index=False)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    (dest / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    benchmark()
