"""One isolated process for every Step 1 model and every test-time sweep."""
from datetime import datetime, timezone
import math
import os
import platform
import time
import uuid

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step1 import (
    GRID, OUT, S0, SWEEP, checked_data, job_list, load_checked, performance_cores, read, read_json, sha,
    tag, verify_step0, write_csv, write_json,
)
from cf_mimo.evaluation.supplement import check_and_score, head
from cf_mimo.models.supplement import COMPACT


def schedule(candidate):
    rows = [(tag(*job), job[1]) for job in job_list(candidate)]
    rows.extend((tag(4, train), c) for train in SWEEP for c in GRID if train != c)
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate measurement")
    return rows


def benchmark(model, c, tensors, cf, device):
    h, s, a = tensors
    model.set_graph_budget(c)

    def call(i):
        return head(COMPACT, model, h[i:i+1], s[i:i+1], a[i:i+1], cf.P_max)

    model.sample_offset = 0
    call(0)
    times, beams, counts = [], [], []
    for i in range(20):
        model.sample_offset = i
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        beam = call(i)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
        beams.append(beam)
        counts.append(model.last_edge_mask)
    return times, torch.cat(beams), torch.cat(counts).sum((1, 2))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pinned = performance_cores(single=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Both devices required")
    verify_step0()
    cf, h, s, a = checked_data()
    candidate = read_json(OUT / "selection.json")["candidate"]
    order = schedule(candidate)
    models, checkpoints, reference = {}, {}, {}
    for job in job_list(candidate):
        name = tag(*job)
        models[name], meta = load_checked(cf, *job, "cpu")
        checkpoints[name] = meta["sha256"]
    for name, c in order:
        path = OUT / f"quality/{name}/test_C{c}"
        saved = read_json(path.with_suffix(".json"))
        if (saved["sha256"] != checkpoints[name] or saved["test_C"] != c
                or sha(path.with_suffix(".csv")) != saved["csv_sha256"]):
            raise ValueError(f"Quality / latency mismatch: {name} C={c}")
        reference[name, c] = read(path.with_suffix(".csv")).iloc[:20]
    pid, uid = os.getpid(), uuid.uuid4().hex
    info = dict(pid=pid, run_id=uid, main_thread_cpus=pinned, start=datetime.now(timezone.utc).isoformat(),
                cpu=platform.processor(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                torch_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                omp=int(os.environ["OMP_NUM_THREADS"]), mkl=int(os.environ["MKL_NUM_THREADS"]),
                batch=1, warmup_sample=0, warmup=1, timed=20, seed=42,
                scope="Resident inputs, Fast RZF, graph construction, KKT layers, mask and projection",
                exclude="Generation, association, data transfer, scoring, file I/O",
                clock="perf_counter_ns, CUDA sync before and after", devices=["cpu", "cuda"],
                order=order, checkpoints=checkpoints, test=read_json(S0 / "protocol.json")["test"])
    rows = []
    for device in info["devices"]:
        raw = h[:20].to(device)
        tensors = ((h[:20] * (1 / math.sqrt(cf.noise_power))).to(device),
                   s[:20].to(device), a[:20].to(device))
        for model in models.values():
            model.to(device)
        for pos, (name, c) in enumerate(order):
            times, v, edges = benchmark(models[name], c, tensors, cf, device)
            w, power, leakage = check_and_score(cf, raw, tensors[1], tensors[2], v)
            ref = reference[name, c]
            error = abs(w.cpu().numpy() - ref.wsr.to_numpy())
            for sid, ms in enumerate(times):
                rows.append(dict(pid=pid, run_id=uid, device=device, position=pos, name=name,
                                 test_C=c, sample_id=sid, ms=ms, sha256=checkpoints[name],
                                 wsr=float(w[sid]), abs_wsr_diff=error[sid], edges=int(edges[sid]),
                                 edge_diff=int(edges[sid]) - int(ref.edges.iloc[sid]),
                                 max_power=float(power[sid]), leakage=float(leakage[sid])))
            print(device, pos, name, c, round(np.mean(times), 5), "ms", flush=True)
    frame = pd.DataFrame(rows)
    if (not np.isfinite(frame.ms).all() or not (frame.ms > 0).all()
            or len(frame) != len(order) * 40 or frame.pid.nunique() != 1):
        raise ValueError("Incomplete timing")
    info["end"] = datetime.now(timezone.utc).isoformat()
    dst = OUT / "timing"
    table = frame.groupby(["name", "test_C", "device"], sort=False).agg(
        n=("ms", "size"), mean_ms=("ms", "mean"), std_ms=("ms", "std"), median_ms=("ms", "median"),
        max_wsr_diff=("abs_wsr_diff", "max"), max_abs_edge_diff=("edge_diff", lambda v: v.abs().max())
    ).reset_index().assign(pid=pid, run_id=uid)
    write_csv(dst / "samples.csv", frame)
    write_csv(dst / "summary.csv", table)
    write_json(dst / "protocol.json", info)


if __name__ == "__main__":
    main()
