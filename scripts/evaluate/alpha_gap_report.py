# -*- coding: utf-8 -*-
"""R1 report: how each algorithm's per-user rate varies with alpha.

Consumes ``peruser_K{K}.csv`` written by ``alpha_gap_analysis.py`` and answers
the question the requirements doc actually asks:

    are the high-alpha (weak) users systematically under-served?

Procedure
  * rank users INSIDE each sample by alpha into quintiles (alpha is normalised
    per sample, so absolute values are not comparable across samples),
  * report the mean rate of each algorithm in each quintile,
  * express every learned algorithm as a ratio to a reference (default
    ``WMMSE@100``) per quintile -- this is the "weak users are starved" test,
  * report the Spearman correlation between alpha and the per-user rate ratio.

A flat ratio means the deficit is uniform (architecture capacity); a ratio that
falls with alpha means the weak users are shortchanged (H1).

Also re-scores the weighted vs unweighted gap (R2) from the same V:
    gap_w = 1 - wsr_model / wsr_ref,   gap_u = 1 - sumrate_model / sumrate_ref

Usage:
  python scripts/evaluate/alpha_gap_report.py --peruser compare/results/alpha_gap/peruser_K30.csv \
      --summary compare/results/alpha_gap/summary_K30.csv --K 30
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz.utils import save_fig


def _spearman(x, y):
    """Spearman rho + a large-sample p-value, without scipy."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return float("nan"), float("nan")
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = x.size
    if abs(rho) >= 1.0:
        return rho, 0.0
    t = rho * np.sqrt((n - 2) / (1 - rho ** 2))
    # two-sided normal approximation (n is large here: samples x users)
    p = float(2 * (1 - 0.5 * (1 + math.erf(abs(t) / np.sqrt(2)))))
    return rho, p

SHORT = {
    "TopK Association + WMMSE@100": "WMMSE@100",
    "TopK Association + WMMSE@5": "WMMSE@5",
    "TopK Association + WMMSE@1": "WMMSE@1",
    "TopK Association + G-R-WMMSE@100": "G-R-WMMSE@100",
    "TopK Association + G-R-WMMSE@1": "G-R-WMMSE@1",
    "TopK Association + AS-DUGNN": "ADAPTIVE_UNFOLDING",  # historical CSV
    "TopK Association + Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "TopK Association + RZF": "RZF",
    "TopK Association + MRT": "MRT",
}
COLORS = {"ADAPTIVE_UNFOLDING": "#d62728",
          "WMMSE@100": "#9467bd", "WMMSE@1": "#c5a3e0", "RZF": "#8c564b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peruser", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--reference", type=str, default="TopK Association + WMMSE@100")
    ap.add_argument("--out-dir", type=str, default="compare/results/alpha_gap")
    args = ap.parse_args()

    root = PROJECT_ROOT
    df = pd.read_csv(root / args.peruser)
    summ = pd.read_csv(root / args.summary)
    df["short"] = df["algo"].map(lambda s: SHORT.get(s, s))

    # within-sample alpha quintile
    df["q"] = df.groupby(["algo", "sample_id"])["alpha"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))

    pivot = df.pivot_table(index="q", columns="short", values="rate", aggfunc="mean")
    ref_short = SHORT.get(args.reference, args.reference)
    ratio = pivot.div(pivot[ref_short], axis=0)

    print(f"\n=== mean per-user rate by within-sample alpha quintile (K={args.K}) ===")
    print(pivot.round(3).to_string())
    print(f"\n=== ratio to {ref_short} (1.0 = parity) ===")
    print(ratio.round(3).to_string())

    # Spearman: alpha vs per-user rate ratio to the reference
    pairs = df.pivot_table(index=["sample_id", "user_k"], columns="short",
                           values=["alpha", "rate"])
    alpha_col = pairs[("alpha", ref_short)] if ("alpha", ref_short) in pairs else pairs["alpha"].iloc[:, 0]
    stats = []
    for name in pivot.columns:
        if name == ref_short:
            continue
        ratio_user = pairs[("rate", name)] / pairs[("rate", ref_short)]
        rho, p = _spearman(alpha_col.to_numpy(), ratio_user.to_numpy())
        stats.append({"algo": name, "spearman_alpha_vs_ratio": float(rho), "p": float(p)})
    sdf = pd.DataFrame(stats)
    print("\n=== Spearman(alpha, rate/ref-rate) per user ===")
    print(sdf.round(4).to_string(index=False))

    # weighted vs unweighted gap (R2)
    ref_row = summ[summ["algo"] == args.reference].iloc[0]
    gap = []
    for _, r in summ.iterrows():
        gap.append({
            "algo": SHORT.get(r["algo"], r["algo"]),
            "wsr_weighted": r["wsr_weighted"],
            "sumrate_unweighted": r["sumrate_unweighted"],
            "gap_weighted": 1 - r["wsr_weighted"] / ref_row["wsr_weighted"],
            "gap_unweighted": 1 - r["sumrate_unweighted"] / ref_row["sumrate_unweighted"],
        })
    gdf = pd.DataFrame(gap).sort_values("wsr_weighted", ascending=False)
    gdf["gap_change"] = gdf["gap_unweighted"] - gdf["gap_weighted"]
    print(f"\n=== R2: weighted vs unweighted gap to {ref_short} ===")
    print(gdf.round(3).to_string(index=False))

    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pivot.round(4).to_csv(out / f"quintile_rates_K{args.K}.csv")
    ratio.round(4).to_csv(out / f"quintile_ratio_to_ref_K{args.K}.csv")
    sdf.to_csv(out / f"alpha_spearman_K{args.K}.csv", index=False)
    gdf.to_csv(out / f"weighted_vs_unweighted_gap_K{args.K}.csv", index=False)

    # ---- figure ---------------------------------------------------------
    try:
        import matplotlib.pyplot as plt
        from cf_mimo.viz.utils import import_style
        import_style().apply_ieee_style()
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        show = ["WMMSE@100", "WMMSE@1", "ADAPTIVE_UNFOLDING", "RZF"]
        alpha_med = df[df["algo"] == args.reference].groupby("q")["alpha"].median()
        for name in show:
            if name not in pivot.columns:
                continue
            ax.plot(pivot.index, pivot[name], marker="o", ms=5, lw=1.6,
                    color=COLORS.get(name), label="Sparse unfolding" if name == "ADAPTIVE_UNFOLDING" else name)
        ax.set_xticks(pivot.index)
        ax.set_xticklabels([f"{i}\n(α≈{alpha_med[i]:.2f})" for i in pivot.index], fontsize=8)
        ax.set_xlabel("within-sample channel-strength quintile "
                      "(0 = strongest channel / lowest α, 4 = weakest / highest α)")
        ax.set_ylabel(f"mean per-user rate (bps/Hz), K = {args.K}")
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=7.5)
        save_fig(fig, root / "plots/results", f"alpha_gap_quintiles_K{args.K}")
    except Exception as e:  # pragma: no cover
        print(f"[warn] figure skipped: {e}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
