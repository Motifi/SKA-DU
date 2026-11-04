# -*- coding: utf-8 -*-
"""Grouped histogram of the per-sample weighted sum rate (WSR) at one K."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import (
    FULL_ALGORITHM_ORDER, MAIN_FIGURE_ALGOS,
    apply_ieee_style, get_style, normalize_algorithm_name, read_csv_sources,
    variant_path,
)

BASELINE_V3_CSV = (
    PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "detailed_wsr_per_sample_allK.csv"
)
CSV_FILES = [
    BASELINE_V3_CSV,
    PROJECT_ROOT / "compare" / "results" / "deepfp_cf_allK" / "detailed_wsr_per_sample_allK.csv",
    # WMMSE is plotted at its 5-iteration operating point.  baseline_v3's WMMSE
    # rows are the 100-iteration solver, so they are relabelled "WMMSE_100"
    # before concatenation; otherwise both sources share the same label and
    # drop_duplicates(keep="last") would discard the 100-iteration samples.
    PROJECT_ROOT / "compare" / "results" / "wmmse_at5_detailed" / "detailed_wsr_per_sample_allK.csv",
]
# Applied only to the baseline_v3 frame (100-iteration WMMSE).
WMMSE_100_RENAMES = {
    "TopK Association + WMMSE": "WMMSE_100",
    "Top-K Association + WMMSE": "WMMSE_100",
}
SOURCE_RENAMES = {BASELINE_V3_CSV: WMMSE_100_RENAMES}
OUT_PNG = PLOTS_RESULTS_ROOT / "baseline_v3" / "wsr_distribution_K30.png"
OUT_PDF = PLOTS_RESULTS_ROOT / "baseline_v3" / "wsr_distribution_K30.pdf"
TARGET_K = 30
BINS = 35


def plot_grouped_histogram(
    csv_path: str | Path | list[str | Path],
    output_png: str | Path,
    output_pdf: str | Path | None = None,
    bins: int = 35,
    target_k: int | None = None,
    all_algorithms: bool = False,
):
    """Plot side-by-side per-algorithm WSR histograms sharing one bin grid."""
    output_png = Path(output_png)
    output_pdf = Path(output_pdf) if output_pdf is not None else None

    df = read_csv_sources(csv_path, source_renames=SOURCE_RENAMES)
    if df is None:
        print(f"[Error] CSV not found: {csv_path}")
        return
    df.columns = [str(c).strip() for c in df.columns]

    required_cols = {"K", "Algorithm", "WSR"}
    if not required_cols.issubset(df.columns):
        print(f"[Error] CSV must contain columns: {sorted(required_cols)}")
        print(f"        Got columns: {list(df.columns)}")
        return

    df["Algorithm"] = df["Algorithm"].apply(normalize_algorithm_name)
    df["WSR"] = pd.to_numeric(df["WSR"], errors="coerce")
    # Later sources win, mirroring plot_compare_wsr: this is what lets the
    # 5-iteration WMMSE samples override the 100-iteration ones.
    df = df.drop_duplicates(
        subset=["K", "map_idx", "fade_idx", "sample_id", "Algorithm"], keep="last")

    if target_k is not None:
        df = df[df["K"] == int(target_k)].copy()

    plot_order = list(FULL_ALGORITHM_ORDER if all_algorithms else MAIN_FIGURE_ALGOS)
    df = df[df["Algorithm"].isin(plot_order)].copy()

    if df.empty:
        print("[Error] No valid rows found after filtering.")
        return

    data_dict = {}
    all_values = []

    for alg in plot_order:
        sub = df[df["Algorithm"] == alg]["WSR"].dropna().to_numpy()
        if len(sub) == 0:
            continue
        data_dict[alg] = sub
        all_values.append(sub)

    if not data_dict:
        print("[Error] No valid numeric WSR data found.")
        return

    all_concat = np.concatenate(all_values)
    bin_edges = np.linspace(all_concat.min(), all_concat.max(), bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = bin_edges[1] - bin_edges[0]

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)

    n_alg = len(data_dict)
    group_width = bin_width * 0.78
    bar_width = group_width / n_alg

    offsets = np.linspace(
        -group_width / 2 + bar_width / 2,
        group_width / 2 - bar_width / 2,
        n_alg
    )

    available = [alg for alg in plot_order if alg in data_dict]

    for idx, alg in enumerate(available):
        counts, _ = np.histogram(data_dict[alg], bins=bin_edges)
        style = get_style(alg)

        ax.bar(
            bin_centers + offsets[idx],
            counts,
            width=bar_width * 0.92,
            label=style.get("label", alg),
            color=style.get("color", None),
            alpha=0.88,
            edgecolor="none",
            align="center",
        )

    ax.set_xlabel("Weighted Sum Rate (bps/Hz)")
    ax.set_ylabel("Number of Samples")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True, edgecolor="gray", framealpha=0.95)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_png, bbox_inches="tight")

    if output_pdf is not None:
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_pdf, bbox_inches="tight")

    print(f"[Done] Saved PNG to: {output_png}")
    if output_pdf is not None:
        print(f"[Done] Saved PDF to: {output_pdf}")

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot grouped WSR histograms at one K.")
    parser.add_argument(
        "--all-algorithms", action="store_true",
        help="plot the full algorithm set (appendix reproduction) instead of "
             "the main-text trio WMMSE / DeepFP-CF / SKA-DU",
    )
    args = parser.parse_args()

    # The appendix variant gets its own filename so it cannot clobber the
    # main-text figure.
    suffix = "_all_algorithms" if args.all_algorithms else ""
    plot_grouped_histogram(
        csv_path=CSV_FILES,
        output_png=variant_path(OUT_PNG, suffix),
        output_pdf=variant_path(OUT_PDF, suffix),
        bins=BINS,
        target_k=TARGET_K,
        all_algorithms=args.all_algorithms,
    )
