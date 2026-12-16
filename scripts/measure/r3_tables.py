"""Publish only R3's five core series, with budget-specific Table II references."""
import argparse
from datetime import datetime, timezone
import math
import time

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r2 import DEPTH, frontier
from cf_mimo.evaluation.final_r3 import (
    LABEL, R2, OUT, dataset, fp_checkpoint, fp_dir, load_net, predict, save, selected, sha,
)
from cf_mimo.evaluation.supplement import check_and_score, count_params
from supplement_latency import sync


def read(name):
    return pd.read_csv(R2 / f"{name}.csv", float_precision="round_trip")


def label(row):
    if row.method in DEPTH:
        return f"SKA-DU (L={DEPTH[row.method]})"
    if row.budget:
        return f"{row.method} ({int(row.budget)} iters)"
    return LABEL[row.method]


@torch.inference_mode()
def retime(tag):
    """Only needed if adopting a new checkpoint. Preserve timing of unchanged methods."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cf, h, s, a = dataset(30)
    stamp = datetime.now(timezone.utc).isoformat()
    rows = []
    for device in ("cpu", "cuda"):
        for key in ("deepfp", "deepfp_large"):
            net = load_net(key, 30, device)
            hp = (h[:20] * (1 / math.sqrt(cf.noise_power))).to(device)
            sp, ap = s[:20].to(device), a[:20].to(device)
            def call(i):
                return predict(key, net, hp[i:i+1], sp[i:i+1], ap[i:i+1], cf, i)
            call(0)
            times, beams = [], []
            for sid in range(20):
                sync(device)
                start = time.perf_counter_ns()
                v = call(sid)
                sync(device)
                times.append((time.perf_counter_ns()-start) / 1e6)
                beams.append(v)
            w, power, leak = check_and_score(cf, h[:20].to(device), sp, ap, torch.cat(beams))
            rows.append(pd.DataFrame(dict(run_id=stamp, sample_id=np.arange(20), algorithm=LABEL[key],
                device=device, ms=times, wsr=w.cpu().numpy(), max_power=power.cpu().numpy(),
                leakage=leak.cpu().numpy(), trial=tag)))
    save(pd.concat(rows), OUT / "timing_deepfp.csv")


def update(df, tag):
    if tag == "original":
        return
    times = pd.read_csv(OUT / "timing_deepfp.csv")
    assert times.trial.eq(tag).all() and len(times) == 80
    for key in ("deepfp", "deepfp_large"):
        mask = df.method == key
        if not mask.any():
            continue
        ck = fp_checkpoint(tag, 30, key == "deepfp_large")
        path = fp_dir(tag, 30, key == "deepfp_large") / "best.pt"
        values = pd.read_csv(OUT / f"main/{key}_K30.csv")
        assert len(values) == 1000
        active, registered = count_params(key, load_net(key, 30, "cpu"))
        fields = dict(mean_wsr=values.wsr.mean(), std_wsr=values.wsr.std(), best_step=ck["step"],
                      active_params=active, registered_params=registered, checkpoint_sha256=sha(path),
                      max_power=values.max_power.max(), leakage=values.leakage.max(),
                      latency_run_id=times.run_id.iloc[0])
        for device in ("cpu", "cuda"):
            rows = times[(times.algorithm == LABEL[key]) & (times.device == device)]
            assert len(rows) == 20
            for suffix, val in [("mean_ms", rows.ms.mean()), ("std_ms", rows.ms.std()),
                                ("p50_ms", rows.ms.median()), ("max_timed_wsr_diff",
                                np.max(abs(values.wsr.to_numpy()[:20] - rows.wsr.to_numpy())))]:
                fields[f"{device}_{suffix}"] = val
        w = df[(df.method == "WMMSE") & (df.budget == 100)].iloc[0]
        fields.update(pct_of_WMMSE100=100*fields["mean_wsr"]/w.mean_wsr,
                      cpu_speedup_vs_WMMSE100=w.cpu_mean_ms/fields["cpu_mean_ms"])
        for name, val in fields.items():
            df.loc[mask, name] = val


def historical():
    # Preserve every measured value, including CPU and CUDA timings.
    for name, target in [("ablation", "table_III"), ("graph", "table_IV")]:
        tab = read(name)
        if name == "graph":
            assert tab.C.tolist() == [0, 4, 8, 12, 16, 24, 50]
            tab.algorithm = LABEL["ska"]
        else:
            assert len(tab) == 6
            tab["component"] = tab.algorithm.where(tab.method != "ska", "Full")
            tab.algorithm = LABEL["ska"]
        save(tab.drop(columns="method"), OUT / (target + ".csv"))
    hist = read("history/convergence_v2_K30")
    hist["algorithm"] = hist.style_key.map({
        "ska": LABEL["ska"], "deepfp": LABEL["deepfp"],
        "arm1": "SKA-DU (Direct-UW + MLP-V)", "arm2": "SKA-DU (MMSE-UW + MLP-V)"})
    assert hist.algorithm.notna().all() and len(hist) == 1204
    save(hist.drop(columns="source"), OUT / "convergence_v2_K30.csv")


def timings(main, pts):
    raw = read("timing/latency_samples")
    records = []
    for r in pd.concat([main, pts]).drop_duplicates(["method", "budget"]).itertuples():
        if r.method.startswith("deepfp") and selected() != "original":
            # New DeepFP timings are exported separately by retime().
            continue
        sub = raw[(raw.method == r.method) & (raw.budget == r.budget) &
                  (raw.dtype == ("complex128" if r.budget else "complex64"))].copy()
        for device in ("cpu", "cuda"):
            expected = getattr(r, f"{device}_mean_ms")
            measured = sub[sub.device == device]
            if pd.isna(expected):
                assert measured.empty
            else:
                assert len(measured) == 20 and measured.run_id.eq(r.latency_run_id).all()
                np.testing.assert_allclose(measured.ms.mean(), expected, atol=1e-10, rtol=0)
        records.append(sub.assign(algorithm=r.algorithm).drop(columns="method"))
    save(pd.concat(records, ignore_index=True), OUT / "latency_samples.csv")


def tables():
    historical()
    tag = selected()
    main = read("table_II")
    main = main[~main.method.isin(["mrt"])].copy()
    main = pd.concat([main[main.method != "rzf"], main[main.method == "rzf"]], ignore_index=True)
    pts = read("pareto")
    pts = pts[~pts.method.isin(["rzf", "mrt", "deepfp_large"])].copy()
    assert len(pts) == 24 and len(main) == 10
    for tab in (main, pts):
        update(tab, tag)
        tab["algorithm"] = [label(r) for r in tab.itertuples()]
        assert tab.loc[tab.method == "G-R-WMMSE", "implementation"].eq(
            "grwmmse_parallel_vectorized").all()
    pts["nondominated"] = frontier(pts)
    timings(main, pts)
    assert pts.loc[pts.method == "G-R-WMMSE", "cpu_mean_ms"].max() < 2000
    assert pts.cpu_mean_ms.between(4, 2000).all() and pts.mean_wsr.between(100, 226).all()
    baseline = pd.read_csv(OUT / "compare_wsr.csv")
    for row in baseline[baseline.K == 30].itertuples():
        v = main[main.algorithm == row.algorithm].iloc[0]
        np.testing.assert_allclose([v.mean_wsr, v.std_wsr], [row.mean_wsr, row.std_wsr], atol=1e-10, rtol=0)
    save(main.drop(columns="method"), OUT / "table_II.csv")
    save(pts.drop(columns="method"), OUT / "pareto.csv")
    for tab in ("table_III", "table_IV"):
        sub = pd.read_csv(OUT / f"{tab}.csv")
        row = (sub[sub.C == 24] if "C" in sub and sub.C.notna().sum() > 1 else sub).iloc[0]
        full = main[main.method == "ska"].iloc[0]
        np.testing.assert_allclose([row.cpu_mean_ms, row.cuda_mean_ms, row.mean_wsr],
                                   [full.cpu_mean_ms, full.cuda_mean_ms, full.mean_wsr], atol=1e-10, rtol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--historical", action="store_true")
    p.add_argument("--time-new", action="store_true")
    args = p.parse_args()
    if args.historical:
        historical()
    else:
        if args.time_new and selected() != "original":
            retime(selected())
        tables()
