# -*- coding: utf-8 -*-
"""R2 figure: does the gap to WMMSE shrink when the metric is unweighted?

Reads ``weighted_vs_unweighted_gap_K{K}.csv`` written by
``scripts/evaluate/alpha_gap_report.py`` and draws paired bars per algorithm:
weighted gap (the official metric) vs unweighted gap (alpha = 1), both relative
to the reference (default WMMSE@100).

Usage:
  python scripts/plot/plot_gap_weighted_vs_unweighted.py \
      --csv compare/results/alpha_gap/weighted_vs_unweighted_gap_K30.csv --K 30
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, save_fig


def main() -> None:
    """Draw the paired weighted/unweighted gap bars and save the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--out-dir", type=str, default="plots/results")
    args = ap.parse_args()

    df = pd.read_csv(PROJECT_ROOT / args.csv)
    df = df[(df["gap_weighted"] > 0) | (df["gap_unweighted"] > 0)].copy()
    df = df.sort_values("gap_weighted")

    apply_ieee_style()

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = range(len(df))
    w = 0.38
    ax.bar([i - w / 2 for i in x], df["gap_weighted"] * 100, width=w,
           color="#9467bd", label="weighted WSR (official metric)")
    ax.bar([i + w / 2 for i in x], df["gap_unweighted"] * 100, width=w,
           color="#c5a3e0", label="unweighted sum rate (α = 1)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["algo"], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel(f"gap to WMMSE@100 (%), K = {args.K}")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.5, loc="upper left")
    for i, (_, row) in enumerate(df.iterrows()):
        ax.annotate(f"{row['gap_change']*100:+.0f}pp",
                    (i, max(row["gap_weighted"], row["gap_unweighted"]) * 100),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6.5,
                    color="#444444")
    save_fig(fig, PROJECT_ROOT / args.out_dir, f"gap_weighted_vs_unweighted_K{args.K}")


if __name__ == "__main__":
    main()
