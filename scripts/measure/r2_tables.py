"""Rebuild R2 tables from individual realizations and a single run of batch-1 timings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cf_mimo.evaluation.final_r2 import (
    DEPTH, GRAPH, GRID, NEW, OTHER, OUT, PARETO, PREV, TIMED, choose_depth, frontier, quality,
)
from cf_mimo.evaluation.supplement import KS, LABEL
from cf_mimo.models.supplement import ABLATIONS
from build_supplement_tables import check_grid, check_inputs, read

GR = "G-R-WMMSE"
LABELS = {**LABEL, **{key: f"SKA-DU (L={depth})" for key, depth in DEPTH.items()},
          "gat": "Bipartite-GAT", **{k: f"C={c}" for k, c in GRAPH.items() if k != "ska"}}


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def get_latencies():
    meta = read(OUT / "timing/protocol.json")
    t = pd.read_csv(OUT / "timing/latency_samples.csv")
    assert set(t.run_id) == {meta["run_id"]} and meta["gr"] == "grwmmse_parallel_vectorized"
    assert [meta[k] for k in ("batch", "warmup", "timed", "torch_threads", "interop")] == [1, 1, 20, 1, 1]
    assert t[t.method == GR].implementation.eq(meta["gr"]).all()
    assert len(t) == (2 * len(TIMED) + 5 * len(GRID)) * 20
    assert t.power.max() <= .200002 and t.leakage.max() == 0
    assert np.isfinite(t[["ms", "wsr", "power", "leakage"]]).all().all() and t.ms.min() > 0
    lat = {}
    for key, g in t.groupby(["method", "budget", "device", "dtype"]):
        g = g.sort_values("sample_id")
        assert np.array_equal(g.sample_id, np.arange(20))
        lat[key] = g
    return meta, lat


def audit_precision(historical, lat):
    fields = []
    vec = {typ: pd.read_csv(OUT / f"fig8/{part}/rayleigh_1.0.csv")
           for typ, part in (("complex128", "gr"), ("complex64", "gr64"))}
    records = []
    for n in GRID:
        d = historical.query("method == @GR and K == 30 and budget == @n").sort_values("sample_id")
        assert len(d) == 1000
        record = dict(budget=n, reference_mean=d.wsr.mean())
        for typ, data in vec.items():
            assert np.array_equal(data.sample_id, d.sample_id)
            w = data[f"gr{n}"]
            err = (w.values - d.wsr.values)
            if typ == "complex128":
                assert abs(err).max() < 1e-7
            assert data[f"gr{n}_power"].max() < .200002 and data[f"gr{n}_leakage"].max() == 0
            records.append(pd.DataFrame(dict(sample_id=d.sample_id.values, budget=n, dtype=typ,
                           wsr=w, reference=d.wsr.values, delta=err)))
            record.update({f"{typ}_mean": w.mean(), f"{typ}_std": w.std(),
                           f"{typ}_mae": abs(err).mean(), f"{typ}_max_abs_delta": abs(err).max()})
            for device in ("cpu", "cuda"):
                g = lat[GR, n, device, typ]
                record[f"{typ}_{device}_ms"] = g.ms.mean()
                record[f"{typ}_{device}_timed_max_abs_delta"] = abs(g.wsr.values - d.wsr.values[:20]).max()
        fields.append(record)
    save(pd.DataFrame(fields), "precision")
    save(pd.concat(records, ignore_index=True), "precision_samples")


def build(select):
    meta, lat = get_latencies()
    raw = pd.read_csv(PREV / "samples.csv")
    audit_precision(raw, lat)
    rows, panels, sources = [], [], []
    best = None if select else "L" + str(read(OUT / "selection.json")["L_best"])

    def add(key, k, n, d, info, path):
        d = check_grid(d).copy()
        assert d.method.eq(key).all() and d.K.eq(k).all()
        assert np.isfinite(d[["max_power", "leakage"]]).all().all()
        assert d.max_power.max() <= .200002 and d.leakage.abs().max() == 0
        d["budget"] = n
        panels.append(d)
        label = (f"{key} (AP-{'par.' if key == GR else 'seq.'}, {n} iters)" if n else LABELS[key])
        depth = DEPTH.get(key, 8 if key.startswith("deepfp") else 0 if key in ("rzf", "mrt") else 4)
        row = dict(method=key, algorithm=label, K=k, budget=n, layers_or_iters=n or depth, n=len(d),
                   mean_wsr=d.wsr.mean(), std_wsr=d.wsr.std(ddof=1), active_params=info.get("active", 0),
                   registered_params=info.get("registered", 0), best_step=info.get("best_step"),
                   checkpoint_sha256=info.get("sha256"), max_power=d.max_power.max(), leakage=d.leakage.max())
        if "checkpoint" in info:
            assert hashlib.sha256(Path(info["checkpoint"]).read_bytes()).hexdigest() == info["sha256"]
        sources.append(dict(source=str(path), key=key, iterations=n, **info))
        if k == 30:
            if key in GRAPH:
                row.update(C=GRAPH[key], edges_per_ue=d.edges.mean()/k,
                           edge_density_pct=d.edges.mean()*100/(50*k), serving_edges_per_ue=d.serving.mean()/k)
            if not n:
                assert info.get("sha256") == meta["models"][key].get("sha256")
            row["latency_run_id"] = meta["run_id"]
            for dev in (("cpu",) if key == "WMMSE" else ("cpu", "cuda")):
                g = lat[key, n, dev, "complex128" if n else "complex64"]
                diff = np.abs(g.wsr.values - d.wsr.values[:20]).max()
                assert diff < (1e-6 if n else .02), (key, n, dev, diff)
                row.update({f"{dev}_mean_ms": g.ms.mean(), f"{dev}_p50_ms": g.ms.median(),
                            f"{dev}_std_ms": g.ms.std(), f"{dev}_max_timed_wsr_diff": diff})
            row["implementation"] = g.implementation.iloc[0]
        rows.append(row)

    for k in ((30,) if select else KS):
        nominal = read(quality("ska", k) / "inputs.json")
        for key in (TIMED if k == 30 else ("ska", best, *OTHER)):
            folder = quality(key, k)
            info = check_inputs(folder, nominal)
            assert info["method"] == key
            add(key, k, 0, pd.read_csv(folder / "samples.csv"), info, folder)
        for key in ("WMMSE", GR):
            info = check_inputs(PREV / "solvers" / f"{key}_K{k}", nominal)
            for n in (GRID if k == 30 else (100,)):
                sub = raw[(raw.method == key) & (raw.K == k) & (raw.budget == n)]
                add(key, k, n, sub, info, PREV / "samples.csv")
    full = pd.DataFrame(rows)
    refs = full.query("method == 'WMMSE' and budget == 100").set_index("K")
    full["pct_of_WMMSE100"] = 100 * full.mean_wsr / full.K.map(refs.mean_wsr)
    full["cpu_speedup_vs_WMMSE100"] = refs.loc[30, "cpu_mean_ms"] / full.cpu_mean_ms
    d = full[full.K == 30]
    pareto = d[d.method.isin(PARETO)].copy()
    pareto["nondominated"] = frontier(pareto)
    assert len(pareto) == 27
    decision = choose_depth(pareto)
    decision["run_id"] = meta["run_id"]
    print(json.dumps(decision, indent=2))
    if select:
        (OUT / "selection.json").write_text(json.dumps(decision, indent=2))
        save(pareto, "selection_points")
        return
    assert decision == read(OUT / "selection.json")
    depth = pareto[pareto.method.isin(DEPTH)].sort_values("layers_or_iters")
    graph = d[d.method.isin(GRAPH)].sort_values("C")
    abl = d[d.method.isin(("ska", *ABLATIONS))].copy()
    abl["delta_vs_full"] = abl.mean_wsr - abl[abl.method == "ska"].mean_wsr.item()
    main = full[full.method.isin(("ska", best, *OTHER)) | full.budget.eq(100)]
    fig3 = main[main.method.isin(("WMMSE", GR, best, "deepfp", "gat", "rzf"))]
    table = d[d.method.isin(("ska", best, *OTHER)) | d.budget.eq(100)
              | ((d.method == GR) & (d.budget == 10)) | ((d.method == "WMMSE") & (d.budget == 5))]
    assert [len(x) for x in (table, main, fig3, depth, graph, abl, full)] == [11, 45, 30, 6, 7, 6, 74]
    assert graph.checkpoint_sha256.nunique() == 1 and list(graph.C) == list(GRAPH.values())
    for dev in ("cpu", "cuda"):
        assert graph.loc[graph.C == 24, dev+"_mean_ms"].item() == table.loc[table.method == "ska", dev+"_mean_ms"].item()
    for name, frame in (("samples", pd.concat(panels, ignore_index=True)), ("summary", full),
                        ("table_II", table), ("all_k", main), ("compare_wsr", fig3),
                        ("pareto", pareto), ("depth", depth), ("graph", graph), ("ablation", abl),
                        ("provenance", pd.DataFrame(sources))):
        save(frame, name)
    print(table[["algorithm", "mean_wsr", "std_wsr", "cpu_mean_ms", "cuda_mean_ms"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true")
    build(parser.parse_args().select)
