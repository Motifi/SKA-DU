"""TCOM Fig. 8, 100 topologies x 10 fades. Compute before slicing the AoA stream."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.channel_transforms import (
    apply_los_adjustment, apply_rayleigh_variance, apply_rician_transition, convert_to_percent,
)
from cf_mimo.evaluation.supplement import samples, load_method, head, check_and_score
from cf_mimo.evaluation.util import _prepare_weights
from cf_mimo.paths import PROJECT_ROOT, RESULTS_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "measure"))
from measure_parallel_latency_K30 import grwmmse_parallel_vectorized

OLD = RESULTS_ROOT / "tcom_supplement_20261208"
DEST = RESULTS_ROOT / "tcom_final_r2" / "fig8"
TRANS = {"rayleigh": apply_rayleigh_variance, "rician": apply_rician_transition,
         "los": apply_los_adjustment}
X = {"rayleigh": "Scale", "rician": "K_Factor", "los": "Strength"}
POINTS = [(key, t / 2) for key in TRANS for t in (range(9) if key == "los" else range(1, 20))]
NOMINAL = ("rayleigh", 1.)
POINTS_UNIQUE = [NOMINAL] + [p for p in POINTS if p not in (NOMINAL, ("los", 0.))]
BUDGETS = [1, 2, 3, 5, 10, 20, 50, 100]


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


@lru_cache(maxsize=1)
def base():
    torch.set_num_threads(1)
    cf, h, s, a = samples(30)
    orig = json.loads((OLD / "quality/ska_K30/inputs.json").read_text())
    assert [digest(t) for t in (h, s, a)] == [orig[k] for k in ("channels", "supports", "weights")]
    return cf, h, s, a


@lru_cache(maxsize=2)
def learned(key):
    model, meta = load_method(key, base()[0], None, "cuda")
    assert meta["sha256"] == json.loads((OLD / f"quality/{key}_K30/inputs.json").read_text())["sha256"]
    return model


def data(key, x):
    cf, h0, s, a0 = base()
    h = TRANS[key](h0, x)
    # Weight reductions on each topology match the nominal dataset call exactly.
    a = torch.cat([_prepare_weights(t * (1 / math.sqrt(cf.noise_power))) for t in h.split(10)])
    if (key, x) in (NOMINAL, ("los", 0.)):
        assert torch.equal(h, h0) and torch.equal(a, a0)
    return cf, h, s, a


def path(part, key, x):
    if (key, x) == ("los", 0.):
        key, x = NOMINAL
    return DEST / part / f"{key}_{x:.1f}.csv"


def write(df, file):
    tmp = file.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(file)


@torch.inference_mode()
def compute(part, point):
    key, x = point
    file = path(part, key, x)
    if file.is_file() and file.with_suffix(".json").is_file():
        return f"Existing {file.stem}"
    t0 = time.perf_counter()
    cf, h, s, a = data(key, x)
    precision = torch.complex64 if part == "gr64" else torch.complex128
    is_solver = part != "learned"
    capture = is_solver and point == NOMINAL
    chunk = 10 if not is_solver else 16
    ids = np.arange(len(h))
    frame = pd.DataFrame(dict(sample_id=ids, map_idx=ids//10, fade_idx=ids%10))
    records = []
    for start in range(0, len(h), chunk):
        sl = slice(start, start + chunk)
        if is_solver:
            hb, sb, ab = h[sl].to(torch.complex128), s[sl], a[sl].double()
            v, snapshots, _ = grwmmse_parallel_vectorized(
                hb, sb, cf.P_max, cf.noise_power, 100, ab, beta=.7, beta_decay=.1,
                delta=1e-6, snapshot_steps=BUDGETS[:-1] if capture else [], compute_dtype=precision)
            beams = {f"gr{b}": beam for b, beam in snapshots.items()}
            beams["gr100"] = v
        else:
            hb, sb, ab = h[sl].cuda(), s[sl].cuda(), a[sl].cuda()
            scaled = hb * (1 / math.sqrt(cf.noise_power))
            beams = {k: head(k, learned(k), scaled, sb, ab, cf.P_max) for k in ("ska", "deepfp")}
        row = {}
        for method, beam in beams.items():
            w, p, leak = check_and_score(cf, hb, sb, ab, beam.to(hb.dtype))
            row.update({method: w.cpu().numpy(), method+"_power": p.cpu().numpy(),
                        method+"_leakage": leak.cpu().numpy()})
        records.append(pd.DataFrame(row))
    frame = pd.concat([frame, pd.concat(records, ignore_index=True)], axis=1)
    assert len(frame) == 1000 and np.isfinite(frame.values).all()
    write(frame, file)
    meta = dict(sweep=key, x=x, component=part, channels=digest(h), supports=digest(s),
                weights=digest(a), wall_s=time.perf_counter()-t0,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    file.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return f"{part} {key} {x:.1f} {frame[list(beams)[-1]].mean():.6f} {meta['wall_s']:.1f}s"


def collate():
    rows, samples_all, manifest = [], [], []
    keys = ["sample_id", "map_idx", "fade_idx"]
    for key, x in POINTS:
        parts = []
        for part in ("gr", "learned"):
            f = path(part, key, x)
            meta = json.loads(f.with_suffix(".json").read_text())
            target = NOMINAL if (key, x) == ("los", 0.) else (key, x)
            assert (meta["sweep"], meta["x"]) == target and meta["component"] == part
            assert hashlib.sha256(f.read_bytes()).hexdigest() == meta["sha256"]
            parts.append(pd.read_csv(f))
            if part == "gr":
                reference = meta
            else:
                assert all(meta[k] == reference[k] for k in ("channels", "weights", "supports"))
        df = parts[0][keys+["gr100", "gr100_power", "gr100_leakage"]].merge(
            parts[1], on=keys, validate="one_to_one")
        assert len(df) == 1000 and np.array_equal(df.sample_id, np.arange(1000))
        samples_all.append(df.assign(sweep=key, x=x))
        manifest.append(dict(sweep=key, x=x, channels=meta["channels"],
                             supports=meta["supports"], weights=meta["weights"]))
        record = dict(sweep=key, x=x, n=len(df))
        for m in ("gr100", "ska", "deepfp"):
            record[m+"_mean"] = df[m].mean()
            record[m+"_std"] = df[m].std(ddof=1)
            record[m+"_pct"] = df[m].mean() / df.gr100.mean() * 100
        rows.append(record)
    full = pd.concat(samples_all, ignore_index=True)
    frame = pd.DataFrame(rows)
    assert len(full) == 47000 and len(set(row["supports"] for row in manifest)) == 1
    write(full, DEST / "samples.csv")
    write(pd.DataFrame(manifest), DEST / "input_digests.csv")
    for key in TRANS:
        df = frame[frame.sweep == key][["x", "gr100_mean", "ska_mean", "deepfp_mean"]].copy()
        df.columns = [X[key], "G_R_WMMSE", "SKA_DU", "DeepFP_CF"]
        write(df, DEST / f"general_{key}_new_raw.csv")
        write(convert_to_percent(df, X[key]), DEST / f"general_{key}_new.csv")
        print(frame[frame.sweep == key].tail(1).to_string(index=False))
    nominal = full[(full.sweep == "rayleigh") & (full.x == 1)]
    old = pd.read_csv(OLD / "samples.csv")
    for key, new_key, b in [("ska", "ska", 0), ("deepfp", "deepfp", 0), ("G-R-WMMSE", "gr100", 100)]:
        prior = old[(old.method == key) & (old.K == 30) & (old.budget == b)].sort_values("sample_id")
        delta = np.max(abs(prior.wsr.values - nominal[new_key].values))
        print("nominal", key, delta)
        assert delta < (1e-7 if b else .005)
    write(frame, DEST / "summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["gr", "gr64", "learned", "collate"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.part == "collate":
        collate()
    else:
        (DEST / args.part).mkdir(parents=True, exist_ok=True)
        if args.part == "gr":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(compute, "gr", pt) for pt in POINTS_UNIQUE]
                for job in as_completed(jobs):
                    print(job.result(), flush=True)
        else:
            for pt in ([NOMINAL] if args.part == "gr64" else POINTS_UNIQUE):
                print(compute(args.part, pt), flush=True)
