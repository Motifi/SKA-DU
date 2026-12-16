"""Assemble only paired results from the supplement run, with ddof=1 throughout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cf_mimo.evaluation.supplement import GRAPH, KS, LABEL, methods
from cf_mimo.models.supplement import ABLATIONS, DEPTHS
from cf_mimo.paths import RESULTS_ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_grid(df):
    d = df.sort_values("sample_id")
    ids = np.arange(1000)
    for col, values in (("sample_id", ids), ("map_idx", ids//10), ("fade_idx", ids%10)):
        if not np.array_equal(d[col], values):
            raise ValueError(f"Invalid test panel: {col}")
    if not np.isfinite(d.wsr).all() or (d.wsr < 0).any():
        raise ValueError("Invalid WSR")
    return d


def check_inputs(path, nominal):
    meta = read(path / "inputs.json")
    if any(meta[c] != nominal[c] for c in ("K", "channels", "supports", "weights")):
        raise ValueError(f"Test set differs in {path}")
    return meta


def final_samples(folder):
    d = check_grid(pd.read_csv(folder / "samples.csv").query("budget == 100")).copy()
    evidence = []
    for sid in d.sample_id:
        with np.load(folder / f"{sid:04d}.npz") as f:
            evidence.append((f["leak"].item(), f["max_power"].item(), f["trace"][-1]))
    leak, power, internal = np.asarray(evidence).T
    if (not np.isfinite(evidence).all() or leak.max() > 1e-10
            or not np.allclose(power, d.final_max_power, atol=1e-14, rtol=0)
            or not np.allclose(internal, d.wsr, atol=1e-5, rtol=0)):
        raise ValueError(f"Solver records differ: {folder}")
    d["leakage"], d["internal_wsr"] = leak, internal
    return d


def audit_gr(root):
    rows, detail = [], []
    for k in KS:
        folder = root / "solvers" / f"G-R-WMMSE_K{k}"
        check_inputs(folder, read(root / "quality" / f"ska_K{k}" / "inputs.json"))
        d = final_samples(folder)
        if not d.executed.eq(100).all() or d.final_max_power.max() > .2000002:
            raise ValueError(f"Unexpected iteration count or power, K={k}")
        error = np.nan
        if k in (10, 30):
            src = "per_user_cdf_20261106" if k == 30 else "user_rate_diagnostics_20261106/K10"
            old = pd.read_csv(RESULTS_ROOT / src / f"per_user_rates_K{k}.csv")
            old = old[old.algorithm.eq("G-R-WMMSE (100 iters)")]
            if len(old) != 1000*k or old.duplicated(["sample_id", "user_idx"]).any():
                raise ValueError(src)
            ref = (old.alpha * old.rate_bps_hz).groupby(old.sample_id).sum()
            error = np.max(np.abs(d.wsr.to_numpy() - ref.to_numpy()))
            if error >= .002:
                raise ValueError((k, error))
        rows.append(dict(K=k, n=len(d), mean_wsr=d.wsr.mean(), std_wsr=d.wsr.std(ddof=1),
                         max_ap_w=d.final_max_power.max(), max_abs_delta_to_verified=error))
        detail.append(d)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "grwmmse_verified.csv", index=False)
    pd.concat(detail).to_csv(root / "grwmmse_verified_samples.csv", index=False)
    print(frame.to_string(index=False))


def tables(root):
    timing = root / "timing"
    protocol = read(timing / "protocol.json")
    lat = pd.read_csv(timing / "latency_samples.csv")
    if (set(lat.run_id) != {protocol["run_id"]} or protocol["torch_threads"] != 1
            or protocol["interop"] != 1 or lat.power.max() > .200002
            or lat.leakage.max() > 1e-9 or not np.isfinite(lat.wsr).all()
            or protocol["batch"] != 1 or protocol["warmup"] != 1 or protocol["timed"] != 20):
        raise ValueError("Inconsistent timing run")
    all_rows, summary, provenance = [], [], []

    def summarize(d, key, k, budget, meta):
        d = check_grid(d).copy()
        d["method"], d["budget"] = key, budget
        all_rows.append(d)
        depth = DEPTHS.get(key, 8 if key.startswith("deepfp") else
                           0 if key in ("rzf", "mrt") else 4)
        row = dict(method=key, algorithm=LABEL.get(key, f"{key}@{budget}"), K=k,
                   layers_or_iters=budget or depth, budget=budget, n=len(d),
                   mean_wsr=d.wsr.mean(), std_wsr=d.wsr.std(ddof=1),
                   active_params=meta.get("active", 0), registered_params=meta.get("registered", 0),
                   best_step=meta.get("best_step"), checkpoint_sha256=meta.get("sha256"))
        if k == 30:
            if key in GRAPH:
                row.update(C=GRAPH[key], edges_per_ue=d.edges.mean()/k,
                           edge_density_pct=100*d.edges.mean()/(50*k),
                           serving_edges_per_ue=d.serving.mean()/k)
            if not budget and meta.get("sha256") != protocol["models"][key].get("sha256"):
                raise ValueError(f"Timing checkpoint differs: {key}")
            for device in (["cpu"] if budget else ["cpu", "cuda"]):
                g = lat[(lat.device == device) & (lat.method == key) &
                        (lat.budget == budget)].sort_values("sample_id")
                if (not np.array_equal(g.sample_id, np.arange(20)) or not (g.ms > 0).all()
                        or not np.isfinite(g.ms).all()):
                    raise ValueError(f"Bad timing samples: {key}, {device}, {budget}")
                row.update({f"{device}_mean_ms": g.ms.mean(), f"{device}_p50_ms": g.ms.median(),
                            f"{device}_std_ms": g.ms.std(ddof=1),
                            f"{device}_max_timed_wsr_diff": np.max(np.abs(
                                g.wsr.to_numpy() - d.wsr.to_numpy()[:20]))})
        summary.append(row)

    for k in KS:
        nominal = read(root / "quality" / f"ska_K{k}" / "inputs.json")
        for key in methods(k):
            path = root / "quality" / f"{key}_K{k}"
            meta = check_inputs(path, nominal)
            if meta["method"] != key:
                raise ValueError(path)
            if "checkpoint" in meta:
                if hashlib.sha256(Path(meta["checkpoint"]).read_bytes()).hexdigest() != meta["sha256"]:
                    raise ValueError(f"Changed checkpoint: {key}")
            provenance.append(meta)
            d = pd.read_csv(path / "samples.csv")
            if (not d.K.eq(k).all() or not d.method.eq(key).all() or d.max_power.max() > .200002
                    or d.leakage.max() > 1e-9):
                raise ValueError(path)
            summarize(d, key, k, 0, meta)
        for key in ("WMMSE", "G-R-WMMSE"):
            path = root / "solvers" / f"{key}_K{k}"
            meta = check_inputs(path, nominal)
            provenance.append(meta)
            d = final_samples(path)
            if k == 30:
                short = pd.read_csv(path / "short_budgets.csv")
                if (short.leakage.max() > 1e-9 or len(short) != 7000
                        or (short.wsr - short.internal_wsr).abs().max() > 1e-5):
                    raise ValueError(path)
                d = pd.concat([d, short], ignore_index=True)
            if (not d.K.eq(k).all() or not d.algorithm.eq(key).all()
                    or not np.isfinite(d.final_max_power).all()
                    or d.final_max_power.max() > .2000002):
                raise ValueError(path)
            for budget, g in d.groupby("budget"):
                summarize(g.rename(columns={"final_max_power": "max_power"}), key, k, budget, meta)

    full = pd.DataFrame(summary)
    reference = full.query("method == 'WMMSE' and budget == 100").set_index("K")
    full["pct_of_WMMSE100"] = 100 * full.mean_wsr / full.K.map(reference.mean_wsr)
    full["cpu_speedup_vs_WMMSE100"] = reference.loc[30, "cpu_mean_ms"] / full.cpu_mean_ms
    full["latency_run_id"] = np.where(full.K == 30, protocol["run_id"], "")
    all_samples = pd.concat(all_rows, ignore_index=True)
    base_keys = ["mrt", "rzf", "direct", "residual", "deepfp", "deepfp_large", "ska"]
    main = full[full.method.isin(base_keys) | (full.budget == 100)]
    panel = full[full.K == 30]
    table2 = panel[panel.method.isin(base_keys) | (panel.budget == 100)
                   | ((panel.method == "WMMSE") & (panel.budget == 5))
                   | ((panel.method == "G-R-WMMSE") & (panel.budget == 10))]
    graph = panel[panel.method.isin(GRAPH)].sort_values("C")
    depth = panel[panel.method.isin(["ska", *DEPTHS])].sort_values("layers_or_iters")
    ablation = panel[panel.method.isin(["ska", *ABLATIONS])].copy()
    ablation["delta_vs_full"] = ablation.mean_wsr - ablation[ablation.method == "ska"].mean_wsr.item()
    pareto = panel[panel.method.isin(base_keys + list(DEPTHS)) | (panel.budget > 0)].copy()
    pareto["nondominated"] = [
        not ((pareto.cpu_mean_ms <= row.cpu_mean_ms) & (pareto.mean_wsr >= row.mean_wsr)
             & ((pareto.cpu_mean_ms < row.cpu_mean_ms) | (pareto.mean_wsr > row.mean_wsr))).any()
        for row in pareto.itertuples()
    ]
    if (len(main) != 45 or len(table2) != 11 or len(graph) != 4 or len(ablation) != 6
            or len(depth) != 4 or len(pareto) != 26 or len(full) != 70):
        raise ValueError("Incomplete results")
    if graph[graph.C == 24].cpu_mean_ms.item() != table2[table2.method == "ska"].cpu_mean_ms.item():
        raise ValueError("Independent C=24 timing detected")
    for filename, df in (("summary", full), ("samples", all_samples), ("table_II", table2),
                         ("compare_wsr", main), ("graph", graph), ("depth", depth),
                         ("ablation", ablation), ("pareto", pareto)):
        df.to_csv(root / f"{filename}.csv", index=False)
    pd.DataFrame(provenance).to_csv(root / "provenance.csv", index=False)
    vectors = []
    for dev in ("cpu", "cuda"):
        d = pd.read_csv(timing / f"vector_quality_{dev}.csv")
        for n, g in d.groupby("budget"):
            ref = all_samples.query("method == 'G-R-WMMSE' and K == 30 and budget == @n")
            pair = g.merge(ref, on="sample_id", validate="one_to_one")
            times = lat[(lat.method == "GR-vectorized") & (lat.device == dev) & (lat.budget == n)]
            if (len(pair) != 1000 or len(times) != 20 or g.power.max() > .200002
                    or g.leakage.max() > 1e-9 or not np.isfinite(g.wsr).all()
                    or not g.device.eq(dev).all()):
                raise ValueError("Incomplete AP-vectorized control")
            vectors.append(dict(device=dev, budget=n, n=len(pair), mean_wsr=g.wsr.mean(),
                std_wsr=g.wsr.std(ddof=1), max_abs_delta=(pair.wsr_x-pair.wsr_y).abs().max(),
                max_abs_delta_to_internal_trace=(pair.wsr_x-pair.internal_wsr).abs().max(),
                mean_ms=times.ms.mean(), median_ms=times.ms.median(), std_ms=times.ms.std(ddof=1)))
    pd.DataFrame(vectors).to_csv(root / "vectorized.csv", index=False)
    print(table2[["algorithm", "mean_wsr", "std_wsr", "cpu_mean_ms", "cuda_mean_ms",
                  "active_params"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gr-only", action="store_true")
    args = parser.parse_args()
    audit_gr(args.output)
    if not args.gr_only:
        tables(args.output)
