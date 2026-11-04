# -*- coding: utf-8 -*-
"""Latency-parity figure: WSR versus per-sample inference cost.

Reads the single-thread WMMSE / G-R-WMMSE frontier produced by
``scripts/evaluate/wmmse_iter_sweep_v2.py`` and a set of learned-model
(latency, WSR) points, draws the Figure-candidate curve, and evaluates the
paper's acceptance test:

    find t* such that cost(WMMSE@t*) is within +-tol of cost(SKA-DU);
    the story holds iff WSR(SKA-DU) > WSR(WMMSE@t*).

If no iteration count lands inside the tolerance band the verdict is
``no-t-star`` and the nearest point is reported instead -- that is a real
possible outcome and must not be massaged.

Usage:
  python scripts/plot/plot_latency_parity.py \
      --sweep-csv compare/results/wmmse_iter_sweep_v2_K30.csv \
      --model-point "SKA-DU:185.08:19.40" \
      --K 30 --out-dir plots/results
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, normalize_algorithm_name, save_fig

MODEL_STYLE = {
    "SKA_DU": {"color": "#d62728", "marker": "o"},
}
FRONTIER_STYLE = {
    "WMMSE": {"color": "#9467bd", "marker": "D", "label": "WMMSE (truncated)"},
    "G-R-WMMSE": {"color": "#8c564b", "marker": "P", "label": "G-R-WMMSE (truncated)"},
}


def _parse_points(specs):
    """Parse ``LABEL:WSR:MS_MS`` strings into point dicts."""
    out = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"--model-point expects LABEL:WSR:MS_MS, got {spec!r}")
        out.append({"model": normalize_algorithm_name(parts[0]), "wsr": float(parts[1]), "ms": float(parts[2])})
    return out


def main() -> None:
    """Run the acceptance test, then draw and save the latency-parity figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-csv", required=True)
    ap.add_argument("--model-point", action="append", required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--tol", type=float, default=0.20)
    ap.add_argument("--anchor", type=str, default="SKA-DU",
                    help="learned model whose cost defines the t* search window")
    ap.add_argument("--out-dir", type=str, default="plots/results")
    args = ap.parse_args()

    df = pd.read_csv(PROJECT_ROOT / args.sweep_csv)
    df = df[df["ms_per_sample_single"].notna()].copy()
    pts = _parse_points(args.model_point)
    anchor_key = normalize_algorithm_name(args.anchor)
    anchor = next((p for p in pts if p["model"] == anchor_key), None)
    if anchor is None:
        raise SystemExit(f"anchor {args.anchor!r} not among --model-point entries")

    lo, hi = anchor["ms"] * (1 - args.tol), anchor["ms"] * (1 + args.tol)
    w = df[df["algo"] == "WMMSE"].sort_values("ms_per_sample_single")
    inside = w[(w["ms_per_sample_single"] >= lo) & (w["ms_per_sample_single"] <= hi)]
    if len(inside):
        best = inside.loc[(inside["ms_per_sample_single"] - anchor["ms"]).abs().idxmin()]
        t_star = int(best["iter"])
        wsr_ts = float(best["wsr"])
        verdict = "HOLDS" if anchor["wsr"] > wsr_ts else "FAILS"
        note = f"t*={t_star} inside band"
    else:
        best = w.loc[(w["ms_per_sample_single"] - anchor["ms"]).abs().idxmin()]
        t_star = int(best["iter"])
        wsr_ts = float(best["wsr"])
        verdict = "no-t-star"
        note = f"nearest WMMSE@{t_star} at {best['ms_per_sample_single']:.1f} ms"

    print(f"[R9] K={args.K} anchor={args.anchor} cost={anchor['ms']:.2f} ms "
          f"band=[{lo:.2f}, {hi:.2f}] ms")
    print(f"[R9] {note}; WSR(anchor)={anchor['wsr']:.2f} WSR(WMMSE@{t_star})={wsr_ts:.2f} "
          f"-> {verdict}")

    rows = []
    for _, r in df.iterrows():
        rows.append({"kind": "frontier", "label": r["algo"], "iter": int(r["iter"]),
                     "ms": float(r["ms_per_sample_single"]), "wsr": float(r["wsr"])})
    for p in pts:
        rows.append({"kind": "learned", "label": p["model"], "iter": None,
                     "ms": p["ms"], "wsr": p["wsr"]})
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"latency_parity_K{args.K}.csv", index=False)

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))

    ax.axvspan(lo, hi, color="#999999", alpha=0.16, lw=0,
               label=f"±{int(args.tol*100)}% of {args.anchor} cost")

    for algo, st in FRONTIER_STYLE.items():
        g = df[df["algo"] == algo].sort_values("ms_per_sample_single")
        if g.empty:
            continue
        ax.plot(g["ms_per_sample_single"], g["wsr"], color=st["color"], lw=1.6,
                marker=st["marker"], ms=5, label=st["label"], zorder=3)
        for _, r in g.iterrows():
            ax.annotate(f"{int(r['iter'])}", (r["ms_per_sample_single"], r["wsr"]),
                        textcoords="offset points", xytext=(3, -9), fontsize=6,
                        color="#555555")

    for p in pts:
        st = MODEL_STYLE.get(p["model"], {"color": "#333333", "marker": "X"})
        ax.scatter([p["ms"]], [p["wsr"]], s=90, marker=st["marker"], color=st["color"],
                   edgecolors="white", linewidths=0.9, zorder=5, label=None)
        ax.annotate(p["model"], (p["ms"], p["wsr"]), textcoords="offset points",
                    xytext=(6, 5), fontsize=7.5, color="#222222", fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlabel("per-sample inference latency (ms, CPU single-thread, batch = 1)")
    ax.set_ylabel(f"WSR (bps/Hz), K = {args.K}")
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    ax.set_title(f"Latency-parity, K={args.K}  [{verdict}]", fontsize=9)
    save_fig(fig, out_dir, f"latency_parity_K{args.K}")

    summary = pd.DataFrame([{
        "K": args.K, "anchor": args.anchor,
        "anchor_ms": anchor["ms"], "anchor_wsr": anchor["wsr"],
        "band_lo_ms": lo, "band_hi_ms": hi,
        "t_star": t_star if verdict == "HOLDS" or verdict == "FAILS" else None,
        "nearest_iter": t_star, "nearest_wsr": wsr_ts,
        "verdict": verdict, "note": note,
    }])
    summary.to_csv(out_dir / f"latency_parity_verdict_K{args.K}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
