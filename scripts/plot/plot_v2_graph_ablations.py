# -*- coding: utf-8 -*-
"""Evaluate graph overrides using the paper checkpoint.

WHAT THIS SCRIPT MEASURES
-------------------------
One authoritative checkpoint family, ``runs/as_dugnn_v2/run_1`` (the model
behind the paper's 185.08 bps/Hz K=30 row), on the canonical test set
(``EvalConfig`` seed 42, hotspot ON, 100 topologies x 10 fades):

  * budget sweep, log-sparse -> dense, at K=30
        C in {0, 4, 8, 12, 16, 24, 50} edges per UE,
        C=0 = service edges only, C=24 = deployed default, C=50 = full graph;
  * refresh-frequency sweep at K=30, C=24
        graph_refresh_every in {1, 2, 4}
        (per-layer rebuild / every second layer / single build once per sample;
         with n_layers=4 the last value is exactly one graph construction);
  * single-thread CPU latency for every arm above and across
        K in {10, 20, 30, 40, 50}, including the DeepFP-CF baseline.

It then draws the three v2 replacements for the old Fig. 7/8/9:
    plots/results/baseline_v3/p3_tradeoff_v2_K30.{png,pdf}
    plots/results/baseline_v3/refresh_frequency_ablation_v2.{png,pdf}
    plots/results/baseline_v3/latency_vs_K_v2.{png,pdf}
and writes the intermediate table to
    compare/results/baseline_v3/v2_graph_ablations_K30.{json,csv}

PROTOCOL NOTES -- READ BEFORE QUOTING A NUMBER
----------------------------------------------
1. The budget and refresh curves are SENSITIVITY curves (one checkpoint,
   overridden at evaluation time), not retrained arms.  SparseUnfoldingBeamformer reads
   ``graph_C_h_mul`` / ``graph_C_eff_mul`` / ``graph_refresh_every`` from
   ``s_cfg`` inside ``forward``, so no model rebuild is needed for the
   refresh override; the budget is threaded through ``graph_C_schedule``
   (see the next point).  The deployed point C=24 / refresh=4 must reproduce
   the published 185.0817203306853 bps/Hz -- the script aborts if it does
   not, before writing any output.

2. Budget mechanics: SparseUnfoldingBeamformer interprets ``graph_C_*_mul`` as a multiple of
   ``AP_limit`` and calls ``int()`` on it, so C=4 (mul 0.5) or C=12 (mul 1.5)
   cannot be expressed by that key alone (the int cast would collapse them to
   C=1 / C=8).  The per-layer multiplier ``graph_C_schedule`` is applied
   AFTER that cast (``_dynamic_edge_mask`` receives ``C_h_mul * layer_mul``
   and rounds ``* AP_limit``), so a schedule of ``C / AP_limit`` on every
   layer realises any integer C.  The script records both the effective C
   and the mechanism used.  C=0 cannot be expressed by the physics rule at
   all (it clamps C >= 1), so it uses the model's explicit
   ``graph_edge_mode="serving"`` endpoint.

3. C=50 ("dense") uses ``graph_C_h_mul = graph_C_eff_mul = 10`` as the task
   specifies: 10 * AP_limit = 80 is clamped to M=50, so every AP--UE edge is
   active.

4. Latency protocol is copied from ``scripts/measure/profile_pareto_latency.py``:
   CPU only, ``torch.set_num_threads(1)``, batch = 1, one untimed warm-up
   forward, then the first ``--time-samples`` (default 20) samples timed
   individually with ``perf_counter`` and averaged.  The timed unit is the
   full ``head_dugnn`` / ``head_deepfp_cf`` pipeline: model forward +
   ``_per_ap_leq_norm_B(_mask_by_S_B(V, S), P_max)``.  Real per-sample user
   weights are passed, as the eval heads do.

   The latency test set uses only the first maps needed for 20 samples
   (``num_maps = ceil(20 / test_size)``); ``generate_test_set`` depends on
   ``seed + map_idx`` only, so those samples are byte-identical to the first
   20 samples of the canonical 100-map set.

5. ``std_topo_wsr`` is the standard deviation of the 100 per-topology mean
   WSRs (ddof=1).  It is the cross-topology population spread, NOT the
   standard error of the mean, so it is stored in the CSV/JSON rather than
   drawn as an error bar (a +-1 std band is ~22 bps/Hz wide and would hide
   the budget effect the figure exists to show).

Usage:
  .venv/Scripts/python.exe scripts/plot/plot_v2_graph_ablations.py
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path

# The single-thread WMMSE worker pools and the latency protocol both depend on
# these being set before numpy/torch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT  # noqa: E402
from cf_mimo.viz import apply_ieee_style, get_style, save_fig  # noqa: E402

from cf_mimo.evaluation import (  # noqa: E402
    EvalConfig,
    _get_noise_power,
    _prepare_weights,
    build_sparse_unfolding,
    build_multi_map_test_set,
    extract_args,
    load_checkpoint,
    load_deepfp_cf,
    wsr_metric,
)
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults / reference values
# ---------------------------------------------------------------------------
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1"
DEFAULT_DEEPFP_ROOT = PROJECT_ROOT / "runs" / "deepfp_cf" / "run_1"
DEFAULT_OUT_JSON = (PROJECT_ROOT / "compare" / "results" / "baseline_v3"
                    / "v2_graph_ablations_K30.json")
DEFAULT_OUT_CSV = (PROJECT_ROOT / "compare" / "results" / "baseline_v3"
                   / "v2_graph_ablations_K30.csv")
DEFAULT_FIG_DIR = PLOTS_RESULTS_ROOT / "baseline_v3"

# Published K=30 value from compare/results/baseline_v3/comparison_metrics_all_K.csv
EXPECTED_SKA_DU_K30_WSR = 185.0817203306853
# Published K=30 value from compare/results/deepfp_cf_allK/comparison_metrics_all_K.csv
EXPECTED_DEEPFP_K30_WSR = 176.862807472116

DEFAULT_BUDGETS = (0, 4, 8, 12, 16, 24, 50)
DEFAULT_REFRESHES = (1, 2, 4)
DEPLOYED_BUDGET = 24
DENSE_BUDGET_MUL = 10  # 10 * AP_limit = 80 -> clamped to M = 50

ARM_SPARSE = "SKA-DU (Sparse, C=24)"
ARM_DENSE = "Paper checkpoint (dense override, C=50)"
ARM_SERVING = "Paper checkpoint (serving-edge override, C=0)"
ARM_DEEPFP = "DeepFP-CF"


# ---------------------------------------------------------------------------
# Model construction with eval-time graph overrides
# ---------------------------------------------------------------------------
def budget_overrides(C: int, ap_limit: int, n_layers: int, M: int) -> dict:
    """s_cfg overrides that realise exactly ``C`` edges per UE.

    See protocol note 2: the int cast on ``graph_C_*_mul`` forces integer
    multiples of AP_limit, so non-multiples go through the per-layer schedule
    (which is applied before the final round).  C=0 is the serving endpoint,
    C>=M is the dense endpoint.
    """
    C = int(C)
    if C <= 0:
        return {
            "graph_C_h_mul": 0,
            "graph_C_eff_mul": 0,
            "graph_C_schedule": None,
            "graph_edge_mode": "serving",
        }
    if C >= M:
        dense_mul = max(DENSE_BUDGET_MUL, int(math.ceil(M / float(ap_limit))))
        return {
            "graph_C_h_mul": dense_mul,
            "graph_C_eff_mul": dense_mul,
            "graph_C_schedule": None,
            "graph_edge_mode": "physics",
        }
    if C % ap_limit == 0:
        mul = C // ap_limit
        return {
            "graph_C_h_mul": mul,
            "graph_C_eff_mul": mul,
            "graph_C_schedule": None,
            "graph_edge_mode": "physics",
        }
    return {
        "graph_C_h_mul": 1,
        "graph_C_eff_mul": 1,
        "graph_C_schedule": [C / float(ap_limit)] * int(n_layers),
        "graph_edge_mode": "physics",
    }


def _budget_mechanism(C: int, ap_limit: int, M: int) -> str:
    """Human-readable description of how ``C`` was realised."""
    if C <= 0:
        return "graph_edge_mode=serving"
    if C >= M:
        dense_mul = max(DENSE_BUDGET_MUL, int(math.ceil(M / float(ap_limit))))
        return f"graph_C_*_mul={dense_mul} (clamped to M={M})"
    if C % ap_limit == 0:
        return f"graph_C_*_mul={C // ap_limit}"
    return f"graph_C_schedule=[{C}/{ap_limit}] x n_layers"


def load_v2_arm(run_dir: Path, cf_ref, device: torch.device, overrides: dict):
    """Build the historical adaptive model from a checkpoint's args + overrides."""
    raw, state = load_checkpoint(run_dir)
    if state is None:
        raise SystemExit(f"no checkpoint under {run_dir}")
    args = dict(extract_args(raw, run_dir))
    args.update(overrides)
    model = build_sparse_unfolding(cf_ref, args, device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"{run_dir}: missing={len(missing)} unexpected={len(unexpected)} "
            "keys while loading the checkpoint"
        )
    return model.to(device).eval()


def realised_budget(model) -> int:
    """The C the model will actually use at layer 0 (0 = serving endpoint)."""
    if getattr(model, "graph_edge_mode", "physics") == "serving":
        return 0
    mul0 = float(model._layer_budget_mul(0))
    c_h_mul = float(model.s_cfg.get("graph_C_h_mul", 3))
    return int(min(model.M, max(1, int(round(c_h_mul * mul0 * model.AP_limit)))))


# ---------------------------------------------------------------------------
# WSR evaluation on the canonical test set
# ---------------------------------------------------------------------------
@torch.inference_mode()
def eval_wsr_arm(model, H_scaled, H_unscaled, S, weights_f64, noise,
                 cf_ref, topo_of, batch_size: int = 64) -> dict:
    """One pass over the test set: WSR, edges/UE and their topology spread."""
    device = next(model.parameters()).device
    s_thr = float(model.s_cfg.get("graph_s_thr", 0.01))
    weights_f32 = weights_f64.to(torch.float32)

    edges, serving, wsr = [], [], []
    for i in range(0, H_scaled.shape[0], batch_size):
        hb = H_scaled[i:i + batch_size].to(device)
        sb = S[i:i + batch_size].to(device)
        wb = weights_f32[i:i + batch_size].to(device)
        v = model(hb, S=sb, user_weights=wb, return_aux=False)
        v = _per_ap_leq_norm_B(_mask_by_S_B(v, sb), float(model.P_max))

        em = model.last_edge_mask
        if em is None:
            raise RuntimeError("model.last_edge_mask is None after forward")
        edges.append(em.sum(dim=1).float().cpu())
        serving.append((sb > s_thr).sum(dim=1).float().cpu())
        wsr.append(
            wsr_metric(
                cf_ref,
                H_unscaled[i:i + batch_size].to(torch.complex64),
                v.to(torch.complex64).cpu(),
                S[i:i + batch_size],
                weights_f64[i:i + batch_size],
                noise,
            ).to(torch.float64).cpu()
        )

    E = torch.cat(edges).numpy()
    SV = torch.cat(serving).numpy()
    W = torch.cat(wsr).numpy()
    topo_ids = np.unique(topo_of)
    per_topo = np.array([W[topo_of == t].mean() for t in topo_ids])
    return {
        "mean_edges_per_ue": float(E.mean()),
        "mean_serving_edges_per_ue": float(SV.mean()),
        "mean_nonserving_edges_per_ue": float((E - SV).mean()),
        "mean_wsr": float(W.mean()),
        "std_topo_wsr": float(per_topo.std(ddof=1)) if per_topo.size > 1 else 0.0,
        "n_samples": int(W.size),
        "n_topologies": int(topo_ids.size),
    }


# ---------------------------------------------------------------------------
# CPU single-thread latency (profile_pareto_latency.py protocol)
# ---------------------------------------------------------------------------
def _latency_summary(seconds) -> dict:
    xs = sorted(seconds)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs) * 1e3,
        "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
        "p50_ms": xs[n // 2] * 1e3,
        "min_ms": xs[0] * 1e3,
        "max_ms": xs[-1] * 1e3,
    }


def time_cpu(model, kind: str, H_list, S_list, w_list, P_max: float,
             n_samples: int, warmup: int) -> dict:
    """Time model forward + head mask/projection, batch=1, one CPU thread.

    H_list entries are already scaled complex64 [M,N,K] CPU tensors.  Input
    preparation happens OUTSIDE the timed region, exactly as in
    ``profile_pareto_latency.time_model``.
    """
    torch.set_num_threads(1)
    model = model.to("cpu").eval()

    def _run(i: int):
        h1 = H_list[i].unsqueeze(0)
        s1 = S_list[i].unsqueeze(0)
        w1 = w_list[i].unsqueeze(0)
        if kind == "dugnn":
            v = model(h1, S=s1, user_weights=w1, return_aux=False)
        elif kind == "deepfp_cf":
            v = model(h1, s1, P_max=P_max, user_weights=w1)
        else:
            raise ValueError(f"unknown model kind {kind!r}")
        _per_ap_leq_norm_B(_mask_by_S_B(v, s1), P_max)

    with torch.inference_mode():
        for _ in range(max(0, int(warmup))):
            _run(0)
        # A single GC pause inside the timed loop shows up as a 10-15 ms
        # outlier and can dominate a 20-sample mean.  Timing runs with the
        # collector suspended, then restore it exactly as it was.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            ts = []
            for i in range(int(n_samples)):
                t0 = time.perf_counter()
                _run(i)
                ts.append(time.perf_counter() - t0)
        finally:
            if gc_was_enabled:
                gc.enable()
    return _latency_summary(ts)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
_C_OFFSETS = {
    0: (6, 8),
    4: (6, -12),
    8: (6, -12),
    12: (6, -13),
    16: (6, -14),
    24: (-6, 9),
    50: (-8, -11),
}


def plot_budget_tradeoff(budget_rows, fig_dir: Path) -> None:
    """1x2: test WSR and CPU latency versus average edges per UE at K=30."""
    rows = sorted(budget_rows, key=lambda r: r["mean_edges_per_ue"])
    x = [r["mean_edges_per_ue"] for r in rows]
    y = [r["mean_wsr"] for r in rows]
    lat = [r["cpu_latency_ms"] for r in rows]
    style = get_style("SKA_DU")
    color = style["color"]

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.33))
    ax = axes[0]
    ax.plot(x, y, color=color, marker="o", ls="-", lw=1.5, ms=4.5,
            label="Paper checkpoint (budget overridden at eval)")
    deployed = next(r for r in rows if r["C"] == DEPLOYED_BUDGET)
    ax.axvline(deployed["mean_edges_per_ue"], color="0.45", ls=":", lw=0.9, zorder=0)
    ax.plot([deployed["mean_edges_per_ue"]], [deployed["mean_wsr"]],
            marker="*", ms=11, color=color, markeredgecolor="black",
            markeredgewidth=0.5, ls="none", zorder=5,
            label=rf"deployed default ($C={DEPLOYED_BUDGET}$)")
    for r in rows:
        dx, dy = _C_OFFSETS.get(r["C"], (5, 5))
        ax.annotate(rf"$C={r['C']}$", (r["mean_edges_per_ue"], r["mean_wsr"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
                    color=color, ha="left" if dx >= 0 else "right")
    ax.set_xlabel("Average message-passing edges per UE")
    ax.set_ylabel("Test WSR (bps/Hz)")
    ax.set_title("(a) Rate vs graph sparsity")
    ax.legend(loc="lower right", framealpha=0.95)

    ax = axes[1]
    ax.plot(x, lat, color=color, marker="o", ls="-", lw=1.5, ms=4.5,
            label="Paper checkpoint (budget overridden at eval)")
    ax.axvline(deployed["mean_edges_per_ue"], color="0.45", ls=":", lw=0.9, zorder=0)
    for r in rows:
        dx, dy = _C_OFFSETS.get(r["C"], (5, 5))
        ax.annotate(rf"$C={r['C']}$", (r["mean_edges_per_ue"], r["cpu_latency_ms"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
                    color=color, ha="left" if dx >= 0 else "right")
    ax.set_xlabel("Average message-passing edges per UE")
    ax.set_ylabel("CPU single-thread latency (ms/sample)")
    ax.set_title("(b) Cost vs graph sparsity")
    ax.legend(loc="upper left", framealpha=0.95)

    save_fig(fig, fig_dir, "p3_tradeoff_v2_K30")


def plot_refresh(refresh_rows, refresh_lat_rows, fig_dir: Path) -> None:
    """1x2: test WSR versus refresh frequency, and latency versus K."""
    rows = sorted(refresh_rows, key=lambda r: r["refresh_every"])
    refresh = [r["refresh_every"] for r in rows]
    wsr = [r["mean_wsr"] for r in rows]

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(4.40, 2.39))

    ax = axes[0]
    ax.plot(refresh, wsr, marker="o", color="#d62728", lw=1.5)
    for i, (x, y) in enumerate(zip(refresh, wsr)):
        dy = 8 if i % 2 == 0 else -13
        ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=7)
    ax.set_xticks(refresh)
    ax.set_xticklabels([str(r) for r in refresh])
    ax.set_xlabel("refresh every $L$ layers", fontsize=8)
    ax.set_ylabel("test WSR (bps/Hz)", fontsize=8)
    spread = max(wsr) - min(wsr)
    ax.set_title(f"(a) WSR vs refresh (spread {spread:.3f})", fontsize=8)
    # Zoom on the (tiny) real spread; do not force a fake dynamic range.
    pad = max(0.02, spread * 1.4)
    ax.set_ylim(min(wsr) - pad, max(wsr) + pad)
    # Show 185.04/185.06/... instead of a "+1.85e2" offset label.
    ax.ticklabel_format(axis="y", useOffset=False)

    ax = axes[1]
    K = [r["K"] for r in refresh_lat_rows]
    r1 = [r["refresh_1_ms"] for r in refresh_lat_rows]
    r4 = [r["refresh_4_ms"] for r in refresh_lat_rows]
    ax.plot(K, r1, marker="s", color="C0", lw=1.5, label="rebuild every layer")
    ax.plot(K, r4, marker="o", color="C3", lw=1.5, label="build once ($L=4$)")
    ax.set_xticks(K)
    ax.set_xticklabels([str(k) for k in K])
    ax.set_xlabel("users $K$", fontsize=8)
    ax.set_ylabel("latency (ms/sample)", fontsize=8)
    sav = [100.0 * (1.0 - b / a) for a, b in zip(r1, r4)]
    ax.set_title(f"(b) saving {min(sav):.1f}% to {max(sav):.1f}%", fontsize=8)
    ax.margins(y=0.15)
    ax.legend(frameon=False, loc="lower right", handlelength=1.4, fontsize=7)

    save_fig(fig, fig_dir, "refresh_frequency_ablation_v2")


def plot_latency_vs_K(latency_by_K, K_list, fig_dir: Path) -> None:
    """CPU single-thread latency versus K for the four graph variants."""
    series = [
        (ARM_SPARSE, "SKA-DU (Sparse, C=24)", get_style("SKA_DU")["color"], "o", "-"),
        (ARM_DENSE, "Paper checkpoint, dense override (C=50)", get_style("DENSE_UNFOLDING")["color"], "s", "--"),
        (ARM_SERVING, "Paper checkpoint, serving-edge override (C=0)", "#2ca02c", "^", "-."),
        (ARM_DEEPFP, "DeepFP-CF", get_style("DEEPFP_CF")["color"], "s", ":"),
    ]

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    for key_label, disp_label, color, marker, ls in series:
        xs = [k for k in K_list if key_label in latency_by_K.get(k, {})]
        ys = [latency_by_K[k][key_label]["mean_ms"] for k in xs]
        if not xs:
            print(f"[warn] no latency points for {key_label}")
            continue
        ax.plot(xs, ys, label=disp_label, color=color, marker=marker, ls=ls,
                lw=1.5, ms=4.5, markeredgecolor="white", markeredgewidth=0.5)

    ax.set_xticks(K_list)
    ax.set_xticklabels([str(k) for k in K_list])
    ax.set_xlabel(r"Number of users ($K$)")
    ax.set_ylabel("CPU single-thread latency (ms/sample)")
    ax.legend(loc="upper left", framealpha=0.95)
    save_fig(fig, fig_dir, "latency_vs_K_v2")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_csv(path: Path, budget_rows, refresh_rows, latency_by_K,
              refresh_lat_rows) -> None:
    fields = ["kind", "K", "C", "refresh_every", "arm",
              "mean_edges_per_ue", "mean_serving_edges_per_ue",
              "mean_wsr", "std_topo_wsr", "cpu_latency_ms"]

    def _num(v):
        return "" if v is None else (f"{float(v):.6f}" if isinstance(v, float) else v)

    records = []
    for r in sorted(budget_rows, key=lambda r: r["C"]):
        records.append({
            "kind": "budget_sweep", "K": r["K"], "C": r["C"],
            "refresh_every": r["refresh_every"], "arm": "SKA-DU",
            "mean_edges_per_ue": _num(r["mean_edges_per_ue"]),
            "mean_serving_edges_per_ue": _num(r["mean_serving_edges_per_ue"]),
            "mean_wsr": _num(r["mean_wsr"]),
            "std_topo_wsr": _num(r["std_topo_wsr"]),
            "cpu_latency_ms": _num(r["cpu_latency_ms"]),
        })
    for r in sorted(refresh_rows, key=lambda r: r["refresh_every"]):
        records.append({
            "kind": "refresh_sweep", "K": r["K"], "C": r["C"],
            "refresh_every": r["refresh_every"], "arm": "SKA-DU",
            "mean_edges_per_ue": _num(r["mean_edges_per_ue"]),
            "mean_serving_edges_per_ue": _num(r["mean_serving_edges_per_ue"]),
            "mean_wsr": _num(r["mean_wsr"]),
            "std_topo_wsr": _num(r["std_topo_wsr"]),
            "cpu_latency_ms": _num(r["cpu_latency_ms"]),
        })
    for K in sorted(latency_by_K):
        for arm, summary in latency_by_K[K].items():
            records.append({
                "kind": "latency_vs_K", "K": K, "C": "", "refresh_every": "",
                "arm": arm, "mean_edges_per_ue": "", "mean_serving_edges_per_ue": "",
                "mean_wsr": "", "std_topo_wsr": "",
                "cpu_latency_ms": _num(summary["mean_ms"]),
            })
    for r in sorted(refresh_lat_rows, key=lambda r: r["K"]):
        for refresh, key in ((1, "refresh_1_ms"), (4, "refresh_4_ms")):
            records.append({
                "kind": "refresh_latency_vs_K", "K": r["K"], "C": DEPLOYED_BUDGET,
                "refresh_every": refresh, "arm": "SKA-DU",
                "mean_edges_per_ue": "", "mean_serving_edges_per_ue": "",
                "mean_wsr": "", "std_topo_wsr": "",
                "cpu_latency_ms": _num(r[key]),
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"[csv] wrote {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate paper-checkpoint graph sparsity/refresh/latency and "
                    "draw the upgraded paper figures.")
    ap.add_argument("--run-root", type=str, default=str(DEFAULT_RUN_ROOT),
                    help="paper-checkpoint run root containing M50_K<K>/best.pt")
    ap.add_argument("--deepfp-root", type=str, default=str(DEFAULT_DEEPFP_ROOT),
                    help="DeepFP-CF run root containing M50_K<K>/best.pt")
    ap.add_argument("--K-list", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    ap.add_argument("--K-eval", type=int, default=30,
                    help="K for the budget/refresh WSR panels")
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-hotspot", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS),
                    help="effective edges per UE (0 = serving-only, M = dense)")
    ap.add_argument("--refreshes", type=int, nargs="+", default=list(DEFAULT_REFRESHES))
    ap.add_argument("--time-samples", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                    help="device for the WSR pass; latency is always CPU")
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-csv", type=str, default=str(DEFAULT_OUT_CSV))
    ap.add_argument("--fig-dir", type=str, default=str(DEFAULT_FIG_DIR))
    ap.add_argument("--expected-wsr", type=float, default=EXPECTED_SKA_DU_K30_WSR,
                    help="published K=30 deployed WSR; the run aborts on mismatch")
    ap.add_argument("--wsr-tol", type=float, default=1e-3)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    deepfp_root = Path(args.deepfp_root)
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    fig_dir = Path(args.fig_dir)
    K_eval = int(args.K_eval)

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    budgets = sorted(set(int(c) for c in args.budgets))
    refreshes = sorted(set(int(r) for r in args.refreshes))
    if DEPLOYED_BUDGET not in budgets:
        raise SystemExit(f"--budgets must contain the deployed C={DEPLOYED_BUDGET}")
    if max(refreshes) < 1:
        raise SystemExit("--refreshes must be >= 1")

    run_dir_eval = run_root / f"M50_K{K_eval}"
    if not (run_dir_eval / "best.pt").exists():
        raise SystemExit(f"missing checkpoint {run_dir_eval / 'best.pt'}")

    print(f"[cfg] paper checkpoint root : {run_root}")
    print(f"[cfg] DeepFP-CF root   : {deepfp_root}")
    print(f"[cfg] WSR device       : {device}")
    print(f"[cfg] canonical test   : {args.num_maps} maps x {args.test_size} fades, "
          f"seed={args.seed}, hotspot={args.use_hotspot}, K_eval={K_eval}")
    print(f"[cfg] budgets (C)      : {budgets}")
    print(f"[cfg] refreshes        : {refreshes}")
    print(f"[cfg] latency protocol : CPU, 1 thread, batch=1, warmup={args.warmup}, "
          f"timed={args.time_samples}")

    # ------------------------------------------------------------------
    # 1. Canonical test set and the deployed arm (also the WSR gate)
    # ------------------------------------------------------------------
    eval_cfg = EvalConfig(K_list=[K_eval], seed=args.seed,
                          use_hotspot=args.use_hotspot,
                          num_maps=args.num_maps, test_size=args.test_size)
    print("\n[eval] building the canonical test set ...")
    cf_eval, H_unscaled, S_eval = build_multi_map_test_set(eval_cfg, K_eval)
    noise = _get_noise_power(cf_eval)
    H_scaled = (H_unscaled * (1.0 / math.sqrt(noise))).to(torch.complex64)
    weights = _prepare_weights(H_scaled).to(torch.float64)
    topo_of = np.repeat(np.arange(args.num_maps), args.test_size)
    print(f"[eval] {H_scaled.shape[0]} samples / {args.num_maps} topologies, "
          f"noise={noise:.3e}, P_max={cf_eval.P_max}")

    print("[eval] deployed arm (checkpoint config: C=24, refresh=4) ...")
    deployed_model = load_v2_arm(run_dir_eval, cf_eval, device, {})
    deployed = eval_wsr_arm(deployed_model, H_scaled, H_unscaled, S_eval,
                            weights, noise, cf_eval, topo_of)
    print(f"[eval] deployed mean WSR = {deployed['mean_wsr']:.10f} "
          f"(expected {args.expected_wsr:.10f})")
    if abs(deployed["mean_wsr"] - args.expected_wsr) > args.wsr_tol:
        raise SystemExit(
            "[gate] deployed WSR does not reproduce the published K=30 value "
            f"(|diff|={abs(deployed['mean_wsr'] - args.expected_wsr):.3e} > "
            f"{args.wsr_tol:.1e}); refusing to write output."
        )
    print("[gate] PASS")

    # ------------------------------------------------------------------
    # 2. Budget sweep WSR at K_eval (one checkpoint, eval-time override)
    # ------------------------------------------------------------------
    ap_layers = int(deployed_model.n_layers)
    ap_limit = int(deployed_model.AP_limit)
    M = int(deployed_model.M)
    deployed_config = {
        "graph_C_h_mul": int(deployed_model.s_cfg.get("graph_C_h_mul", 3)),
        "graph_C_eff_mul": int(deployed_model.s_cfg.get("graph_C_eff_mul", 3)),
        "graph_refresh_every": int(deployed_model.s_cfg.get("graph_refresh_every", 1)),
        "graph_edge_mode": str(deployed_model.graph_edge_mode),
        "init_mode": str(deployed_model.init_mode),
        "graph_init": str(deployed_model.graph_init),
    }
    del deployed_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    budget_wsr = {}
    for C in budgets:
        if C == DEPLOYED_BUDGET:
            budget_wsr[C] = dict(deployed)
            budget_wsr[C]["budget_mechanism"] = "checkpoint default"
            print(f"  [budget] C={C:>2}  reused deployed arm")
            continue
        model = load_v2_arm(
            run_dir_eval, cf_eval, device,
            budget_overrides(C, ap_limit, ap_layers, M))
        stats = eval_wsr_arm(model, H_scaled, H_unscaled, S_eval,
                             weights, noise, cf_eval, topo_of)
        stats["budget_mechanism"] = _budget_mechanism(C, ap_limit, M)
        budget_wsr[C] = stats
        print(f"  [budget] C={C:>2}  edges/UE {stats['mean_edges_per_ue']:6.2f}  "
              f"WSR {stats['mean_wsr']:9.4f}  (realised C={realised_budget(model)})")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Refresh sweep WSR at K_eval, C=24
    # ------------------------------------------------------------------
    refresh_wsr = {}
    for refresh in refreshes:
        if refresh == 4:
            refresh_wsr[refresh] = dict(deployed)
            print(f"  [refresh] L={refresh}  reused deployed arm")
            continue
        model = load_v2_arm(run_dir_eval, cf_eval, device,
                            {"graph_refresh_every": refresh})
        stats = eval_wsr_arm(model, H_scaled, H_unscaled, S_eval,
                             weights, noise, cf_eval, topo_of)
        refresh_wsr[refresh] = stats
        print(f"  [refresh] L={refresh}  edges/UE {stats['mean_edges_per_ue']:6.2f}  "
              f"WSR {stats['mean_wsr']:9.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del H_scaled, H_unscaled, S_eval, weights
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. CPU latency across K for the four arms + refresh=1
    # ------------------------------------------------------------------
    print("\n[latency] CPU single-thread timing ...")
    latency_Ks = sorted(set(int(k) for k in args.K_list) | {K_eval})
    latency_by_K: dict[int, dict] = {}
    refresh_lat_by_K: dict[int, float] = {}
    budget_latency: dict[int, float] = {}

    for K in latency_Ks:
        n_maps_lat = max(1, math.ceil(max(args.time_samples, 1) / args.test_size))
        lat_cfg = EvalConfig(K_list=[K], seed=args.seed,
                             use_hotspot=args.use_hotspot,
                             num_maps=n_maps_lat, test_size=args.test_size)
        cf_lat, H_lat_un, S_lat = build_multi_map_test_set(lat_cfg, K)
        noise_lat = _get_noise_power(cf_lat)
        H_lat = (H_lat_un * (1.0 / math.sqrt(noise_lat))).to(torch.complex64)
        w_lat = _prepare_weights(H_lat).to(torch.float32)
        n_timed = min(int(args.time_samples), H_lat.shape[0])
        H_list = [H_lat[i] for i in range(n_timed)]
        S_list = [S_lat[i].to(torch.float32) for i in range(n_timed)]
        w_list = [w_lat[i] for i in range(n_timed)]
        P_max = float(cf_lat.P_max)
        run_dir_K = run_root / f"M50_K{K}"
        latency_by_K[K] = {}

        if not (run_dir_K / "best.pt").exists():
            print(f"  [warn] K={K}: missing {run_dir_K / 'best.pt'}; skipped")
            continue

        arm_specs = [
            (ARM_SPARSE, {}),
            (ARM_DENSE, budget_overrides(M, ap_limit, ap_layers, M)),
            (ARM_SERVING, budget_overrides(0, ap_limit, ap_layers, M)),
            ("SKA-DU (refresh=1)", {"graph_refresh_every": 1}),
        ]
        for label, overrides in arm_specs:
            model = load_v2_arm(run_dir_K, cf_lat, torch.device("cpu"), overrides)
            summary = time_cpu(model, "dugnn", H_list, S_list, w_list, P_max,
                               n_timed, args.warmup)
            latency_by_K[K][label] = summary
            if label == ARM_SPARSE:
                refresh_lat_by_K[K] = summary["mean_ms"]  # refresh=4 == sparse
            print(f"  [latency] K={K:>2} {label:<26} "
                  f"{summary['mean_ms']:8.3f} ms  (p50 {summary['p50_ms']:8.3f})")
            del model

        # refresh=2 is only needed for the K=30 refresh table
        if K == K_eval and 2 in refreshes:
            model = load_v2_arm(run_dir_K, cf_lat, torch.device("cpu"),
                                {"graph_refresh_every": 2})
            summary = time_cpu(model, "dugnn", H_list, S_list, w_list, P_max,
                               n_timed, args.warmup)
            latency_by_K[K]["SKA-DU (refresh=2)"] = summary
            print(f"  [latency] K={K:>2} {'SKA-DU (refresh=2)':<26} "
                  f"{summary['mean_ms']:8.3f} ms  (p50 {summary['p50_ms']:8.3f})")
            del model

        # DeepFP-CF latency
        fp_dir = deepfp_root / f"M50_K{K}"
        if (fp_dir / "best.pt").exists():
            fp_model = load_deepfp_cf(fp_dir, cf_lat, torch.device("cpu"))
            if fp_model is None:
                print(f"  [warn] K={K}: DeepFP-CF checkpoint failed to load")
            else:
                summary = time_cpu(fp_model, "deepfp_cf", H_list, S_list, w_list,
                                   P_max, n_timed, args.warmup)
                latency_by_K[K][ARM_DEEPFP] = summary
                print(f"  [latency] K={K:>2} {ARM_DEEPFP:<26} "
                      f"{summary['mean_ms']:8.3f} ms  (p50 {summary['p50_ms']:8.3f})")
                del fp_model
        else:
            print(f"  [warn] K={K}: missing {fp_dir / 'best.pt'}; DeepFP-CF skipped")

        # Remaining budget arms are needed for the K_eval budget panels only.
        if K == K_eval:
            for C in budgets:
                if C == 0:
                    budget_latency[C] = latency_by_K[K][ARM_SERVING]["mean_ms"]
                elif C == DEPLOYED_BUDGET:
                    budget_latency[C] = latency_by_K[K][ARM_SPARSE]["mean_ms"]
                elif C >= M:
                    budget_latency[C] = latency_by_K[K][ARM_DENSE]["mean_ms"]
                else:
                    model = load_v2_arm(
                        run_dir_K, cf_lat, torch.device("cpu"),
                        budget_overrides(C, ap_limit, ap_layers, M))
                    summary = time_cpu(model, "dugnn", H_list, S_list, w_list,
                                       P_max, n_timed, args.warmup)
                    budget_latency[C] = summary["mean_ms"]
                    label = f"SKA-DU (budget C={C})"
                    print(f"  [latency] K={K:>2} {label:<26} "
                          f"{summary['mean_ms']:8.3f} ms  (p50 {summary['p50_ms']:8.3f})")
                    del model

    # ------------------------------------------------------------------
    # 5. Assemble rows
    # ------------------------------------------------------------------
    budget_rows = []
    for C in budgets:
        stats = dict(budget_wsr[C])
        stats.update({
            "K": K_eval,
            "C": C,
            "refresh_every": 4,
            "cpu_latency_ms": budget_latency.get(C),
        })
        budget_rows.append(stats)

    refresh_rows = []
    for refresh in refreshes:
        stats = dict(refresh_wsr[refresh])
        stats.update({
            "K": K_eval,
            "C": DEPLOYED_BUDGET,
            "refresh_every": refresh,
            "cpu_latency_ms": latency_by_K.get(K_eval, {}).get(
                ARM_SPARSE if refresh == 4
                else f"SKA-DU (refresh={refresh})", {}).get("mean_ms"),
        })
        refresh_rows.append(stats)

    refresh_lat_rows = []
    for K in sorted(refresh_lat_by_K):
        if "SKA-DU (refresh=1)" not in latency_by_K.get(K, {}):
            continue
        r1 = latency_by_K[K]["SKA-DU (refresh=1)"]["mean_ms"]
        r4 = refresh_lat_by_K[K]
        refresh_lat_rows.append({
            "K": K,
            "refresh_1_ms": r1,
            "refresh_4_ms": r4,
            "saving_pct": 100.0 * (1.0 - r4 / r1),
        })

    # ------------------------------------------------------------------
    # 6. Report
    # ------------------------------------------------------------------
    print("\n=== K=%d budget sweep (paper checkpoint, one checkpoint, "
          "eval-time override) ===" % K_eval)
    print(f"  {'C':>3} {'edges/UE':>9} {'WSR':>10} {'std_topo':>9} {'lat ms':>8}")
    for r in sorted(budget_rows, key=lambda r: r["C"]):
        print(f"  {r['C']:>3} {r['mean_edges_per_ue']:9.3f} {r['mean_wsr']:10.4f} "
              f"{r['std_topo_wsr']:9.4f} {r['cpu_latency_ms']:8.3f}")

    print("\n=== K=%d refresh sweep (C=%d, eval-time override) ==="
          % (K_eval, DEPLOYED_BUDGET))
    print(f"  {'refresh':>7} {'edges/UE':>9} {'WSR':>10} {'lat ms':>8}")
    for r in sorted(refresh_rows, key=lambda r: r["refresh_every"]):
        print(f"  {r['refresh_every']:>7} {r['mean_edges_per_ue']:9.3f} "
              f"{r['mean_wsr']:10.4f} {r['cpu_latency_ms']:8.3f}")

    print("\n=== CPU single-thread latency vs K (ms/sample) ===")
    labels = [ARM_SPARSE, ARM_DENSE, ARM_SERVING, ARM_DEEPFP]
    print("  K  " + "".join(f"{lab:>30}" for lab in labels))
    for K in sorted(latency_by_K):
        cells = []
        for lab in labels:
            s = latency_by_K[K].get(lab)
            cells.append(f"{s['mean_ms']:>30.3f}" if s else f"{'-':>30}")
        print(f"  {K:>2} " + "".join(cells))

    print("\n=== refresh latency (C=%d) ===" % DEPLOYED_BUDGET)
    print(f"  {'K':>3} {'refresh=1':>11} {'refresh=4':>11} {'saving':>9}")
    for r in refresh_lat_rows:
        print(f"  {r['K']:>3} {r['refresh_1_ms']:11.3f} {r['refresh_4_ms']:11.3f} "
              f"{r['saving_pct']:8.2f}%")

    payload = {
        "generated_by": "scripts/plot/plot_v2_graph_ablations.py",
        "checkpoint_root": str(run_root),
        "deepfp_root": str(deepfp_root),
        "deployed_config": deployed_config,
        "test_set": {
            "K_eval": K_eval,
            "num_maps": args.num_maps,
            "test_size": args.test_size,
            "seed": args.seed,
            "use_hotspot": bool(args.use_hotspot),
            "n_samples": int(args.num_maps * args.test_size),
        },
        "curve_type": "sensitivity: one checkpoint, budget overridden at evaluation time",
        "refresh_curve_type": "sensitivity: one checkpoint, refresh overridden at evaluation time",
        "timing_protocol": {
            "device": "cpu",
            "torch_threads": 1,
            "batch_size": 1,
            "warmup": int(args.warmup),
            "time_samples": int(args.time_samples),
            "timed_unit": "model forward + head mask/projection",
            "user_weights": "real alpha from scaled H (mean-1 per sample)",
            "latency_maps_per_K": "ceil(time_samples / test_size); maps are seed-deterministic",
        },
        "wsr_gate": {
            "expected": float(args.expected_wsr),
            "recomputed": float(deployed["mean_wsr"]),
            "abs_diff": abs(float(deployed["mean_wsr"]) - float(args.expected_wsr)),
            "tol": float(args.wsr_tol),
            "match": True,
        },
        "budget_sweep": [
            {
                "K": int(r["K"]),
                "C": int(r["C"]),
                "refresh_every": int(r["refresh_every"]),
                "budget_mechanism": r.get("budget_mechanism", ""),
                "mean_edges_per_ue": r["mean_edges_per_ue"],
                "mean_serving_edges_per_ue": r["mean_serving_edges_per_ue"],
                "mean_nonserving_edges_per_ue": r["mean_nonserving_edges_per_ue"],
                "mean_wsr": r["mean_wsr"],
                "std_topo_wsr": r["std_topo_wsr"],
                "cpu_latency_ms": r["cpu_latency_ms"],
            }
            for r in sorted(budget_rows, key=lambda r: r["C"])
        ],
        "refresh_sweep_K30": [
            {
                "K": int(r["K"]),
                "refresh_every": int(r["refresh_every"]),
                "C": int(r["C"]),
                "mean_edges_per_ue": r["mean_edges_per_ue"],
                "mean_serving_edges_per_ue": r["mean_serving_edges_per_ue"],
                "mean_nonserving_edges_per_ue": r["mean_nonserving_edges_per_ue"],
                "mean_wsr": r["mean_wsr"],
                "std_topo_wsr": r["std_topo_wsr"],
                "cpu_latency_ms": r["cpu_latency_ms"],
            }
            for r in sorted(refresh_rows, key=lambda r: r["refresh_every"])
        ],
        "latency_vs_K": {
            str(K): {arm: summary for arm, summary in sorted(latency_by_K[K].items())}
            for K in sorted(latency_by_K)
        },
        "refresh_latency_vs_K": refresh_lat_rows,
        "notes": [
            "std_topo_wsr is the cross-topology spread, not the standard error; "
            "it is stored rather than drawn as an error bar.",
            "C=0 uses graph_edge_mode='serving' because the physics rule clamps C>=1.",
            "C=50 uses graph_C_*_mul=10 (clamped to M=50).",
            "refresh=4 with n_layers=4 performs exactly one graph build per sample.",
            "DeepFP-CF reference K=30 WSR (published): %.10f" % EXPECTED_DEEPFP_K30_WSR,
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[json] wrote {out_json}")

    write_csv(out_csv, budget_rows, refresh_rows, latency_by_K, refresh_lat_rows)

    # ------------------------------------------------------------------
    # 7. Figures
    # ------------------------------------------------------------------
    print("\n[plot] drawing figures ...")
    plot_budget_tradeoff(budget_rows, fig_dir)
    plot_refresh(refresh_rows, refresh_lat_rows, fig_dir)
    plot_latency_vs_K(latency_by_K, sorted(latency_by_K), fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
