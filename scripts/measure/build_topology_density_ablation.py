# -*- coding: utf-8 -*-
"""Graph-budget ablation table at K=30, from the cached sensitivity sweep.

The family table (ServingOnlyUnfolding / Sparse unfolding / Dense graph unfolding) compared three *separately
trained* models whose architectures also differ: ServingOnlyUnfolding and DenseGraphUnfolding are the
legacy 139k-parameter family (MRT initialisation, no closed-form (u, w) update,
no 4x4 subproblem head), so their gap to Sparse unfolding is mostly architecture, not
topology.  This script replaces that table with the confound-free control:
**one** Sparse unfolding checkpoint, the graph budget overridden at evaluation time,
so the only thing that changes between rows is the graph.

Everything is read from ``compare/results/baseline_v3/v2_graph_ablations_K30.json``
(``curve_type = "sensitivity: one checkpoint, budget overridden at evaluation
time"``); no model is built and no inference is run here.
"""
from __future__ import annotations

import json
from pathlib import Path

from cf_mimo.paths import PROJECT_ROOT

SRC = PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "v2_graph_ablations_K30.json"
OUT_DIR = PROJECT_ROOT / "compare" / "results" / "baseline_v3"
STEM = "topology_density_ablation_K30"

DEPLOYED_C = 24


def _fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def _label(c: int) -> str:
    if c == 0:
        return r"0 (serving only)"
    if c == DEPLOYED_C:
        return r"24 (deployed)"
    if c == 50:
        return r"50 (fully dense)"
    return str(c)


def build_rows(payload: dict) -> list[dict]:
    sweep = payload["budget_sweep"]
    by_c = {int(r["C"]): r for r in sweep}
    if DEPLOYED_C not in by_c:
        raise SystemExit(f"deployed C={DEPLOYED_C} missing from the sweep")

    # The gate in the source JSON proves the deployed row reproduces the paper's
    # K=30 number; a regenerated sweep that breaks it must not be written out.
    gate = payload["wsr_gate"]
    if not gate.get("match", False):
        raise SystemExit(f"WSR gate failed in {SRC}: {gate}")

    ref = by_c[DEPLOYED_C]
    rows = []
    for c in sorted(by_c):
        r = by_c[c]
        rows.append({
            "C": c,
            "label": _label(c),
            "edges_per_ue": float(r["mean_edges_per_ue"]),
            "serving_edges_per_ue": float(r["mean_serving_edges_per_ue"]),
            "nonserving_edges_per_ue": float(r["mean_nonserving_edges_per_ue"]),
            "wsr": float(r["mean_wsr"]),
            "wsr_std": float(r["std_topo_wsr"]),
            "latency_ms": float(r["cpu_latency_ms"]),
            "d_wsr_vs_deployed": float(r["mean_wsr"]) - float(ref["mean_wsr"]),
            "budget_mechanism": r["budget_mechanism"],
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["C", "label", "edges_per_ue", "serving_edges_per_ue",
            "nonserving_edges_per_ue", "wsr", "wsr_std", "latency_ms",
            "d_wsr_vs_deployed", "budget_mechanism"]
    lines = [",".join(cols)]
    for r in rows:
        cells = []
        for col in cols:
            v = r[col]
            cells.append(f"{v:.6f}" if isinstance(v, float) else str(v))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tex(path: Path, rows: list[dict], deployed: dict, dense: dict,
              serving: dict) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Graph-budget ablation at $K=30$. A \emph{single} Sparse unfolding "
        r"checkpoint is held fixed and only the per-UE graph budget $C$ is "
        r"overridden at evaluation time, so every row shares the same weights, "
        r"the same $M=50$, $N=4$ hotspot test set (100 topologies $\times$ 10 "
        r"fades, seed 42, 1000 samples) and the same refresh interval. $C$ is "
        r"the per-UE Top-$C$ budget of the physical mask (channel-score "
        r"$\cup$ interference-score $\cup$ serving); $C=0$ keeps the serving "
        r"edges only and $C=50$ keeps the fully dense AP--UE graph. Latency is "
        r"single-thread CPU, batch 1. The deployed budget $C=24$ attains the "
        r"highest WSR; the fully dense graph is $%.2f$~bps/Hz \emph{lower} while "
        r"costing $%.0f\%%$ more time, so the sparse operating point is the knee "
        r"of the rate--cost trade-off rather than a compromise.}"
        % (
            abs(dense["wsr"] - deployed["wsr"]),
            100.0 * (dense["latency_ms"] / deployed["latency_ms"] - 1.0),
        ),
        r"\label{tab:topology_density_ablation_k30}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Budget $C$ & Edges/UE & Non-serv. & WSR & $\Delta$WSR & Latency (ms) \\",
        r"\midrule",
    ]
    for r in rows:
        bold = r["C"] == DEPLOYED_C
        label = r"\textbf{%s}" % r["label"] if bold else r["label"]
        wsr = r"\textbf{%s}" % _fmt(r["wsr"]) if bold else _fmt(r["wsr"])
        lat = r"\textbf{%s}" % _fmt(r["latency_ms"]) if bold else _fmt(r["latency_ms"])
        d = r["d_wsr_vs_deployed"]
        d_txt = "--" if bold else f"{d:+.2f}"
        lines.append(
            f"{label} & {_fmt(r['edges_per_ue'])} & "
            f"{_fmt(r['nonserving_edges_per_ue'])} & {wsr} & {d_txt} & {lat} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    rows = build_rows(payload)
    by_c = {r["C"]: r for r in rows}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / f"{STEM}.csv", rows)
    write_tex(OUT_DIR / f"{STEM}.tex", rows,
              deployed=by_c[DEPLOYED_C], dense=by_c[50], serving=by_c[0])

    print(f"[density] checkpoint: {payload['checkpoint_root']}")
    print(f"[density] curve type: {payload['curve_type']}")
    print(f"{'C':>4} {'edges/UE':>9} {'non-serv':>9} {'WSR':>9} {'lat':>8}")
    for r in rows:
        print(f"{r['C']:>4} {r['edges_per_ue']:>9.3f} "
              f"{r['nonserving_edges_per_ue']:>9.3f} {r['wsr']:>9.3f} "
              f"{r['latency_ms']:>8.2f}")
    print(f"[density] wrote {OUT_DIR / (STEM + '.csv')}")
    print(f"[density] wrote {OUT_DIR / (STEM + '.tex')}")


if __name__ == "__main__":
    main()
