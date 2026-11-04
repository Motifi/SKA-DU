# -*- coding: utf-8 -*-
"""Empirical CDF of the per-sample weighted sum rate (WSR) at one K."""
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
    FULL_ALGORITHM_ORDER,
    apply_ieee_style, get_style, normalize_algorithm_name, read_csv_sources,
    variant_path,
)

# The CDF carries the same main-text lineup as the WSR-vs-K figure, which is
# why it does not use the shared ``MAIN_FIGURE_ALGOS``: that tuple still keeps
# the 5-iteration WMMSE operating point for the boxplot and histogram panels.
# Here the converged solver is the honest reference, and G-R-WMMSE is the
# AP-parallel peer of it, so both budgets of WMMSE would crowd a CDF that has
# to show four lines.
CDF_ALGOS = ("WMMSE_100", "G_R_WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU")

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
OUT_PNG = PLOTS_RESULTS_ROOT / "baseline_v3" / "wsr_cdf_K30.png"
OUT_PDF = PLOTS_RESULTS_ROOT / "baseline_v3" / "wsr_cdf_K30.pdf"
TARGET_K = 30


def _ecdf_with_ends(x: np.ndarray, x_left: float, x_right: float):
    """Return the ECDF of ``x`` extended to (x_left, 0) and (x_right, 1)."""
    x = np.sort(x)
    y = np.arange(1, len(x) + 1) / float(len(x))

    xs = np.concatenate([[x_left], x, [x_right]])
    ys = np.concatenate([[0.0], y, [1.0]])
    return xs, ys


def plot_wsr_cdf(
    csv_path: str | Path | list[str | Path],
    output_png: str | Path,
    output_pdf: str | Path | None = None,
    target_k: int | None = 30,
    all_algorithms: bool = False,
):
    """Plot the per-sample WSR CDF at ``target_k`` and write it as PNG/PDF."""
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

    plot_order = list(FULL_ALGORITHM_ORDER if all_algorithms else CDF_ALGOS)
    df = df[df["Algorithm"].isin(plot_order)].copy()

    if df.empty:
        print("[Error] No valid rows found after filtering.")
        return

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)

    # One global x-range so every CDF extends to the same left/right border.
    all_vals = df["WSR"].dropna().to_numpy()
    x_min = float(all_vals.min())
    x_max = float(all_vals.max())
    margin = 0.03 * (x_max - x_min)

    x_left = x_min - margin
    x_right = x_max + margin

    for alg in plot_order:
        sub = df[df["Algorithm"] == alg]["WSR"].dropna().to_numpy()
        if len(sub) == 0:
            continue

        xs, ys = _ecdf_with_ends(sub, x_left=x_left, x_right=x_right)
        style = get_style(alg)
        is_proposed = alg == "SKA_DU"

        ax.step(
            xs,
            ys,
            where="post",
            label=style.get("label", alg),
            linestyle=style.get("linestyle", "-"),
            linewidth=2.0 if is_proposed else 1.5,
            color=style.get("color", None),
            zorder=5 if is_proposed else 3,
        )

    ax.set_xlabel("Weighted Sum Rate (bps/Hz)")
    ax.set_ylabel("Empirical CDF")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(0.0, 1.05)
    ax.legend(
        loc="upper left",
        frameon=True,
        edgecolor="black",
        framealpha=0.95,
        fontsize=7.5,
    )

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
    parser = argparse.ArgumentParser(description="Plot the WSR empirical CDF at one K.")
    parser.add_argument(
        "--all-algorithms", action="store_true",
        help="plot the full algorithm set (appendix reproduction) instead of "
             "the main-text lineup WMMSE@100 / G-R-WMMSE@100 / DeepFP-CF / SKA-DU",
    )
    args = parser.parse_args()

    # The appendix variant gets its own filename so it cannot clobber
    # the main-text figure.
    suffix = "_all_algorithms" if args.all_algorithms else ""
    plot_wsr_cdf(
        csv_path=CSV_FILES,
        output_png=variant_path(OUT_PNG, suffix),
        output_pdf=variant_path(OUT_PDF, suffix),
        target_k=TARGET_K,
        all_algorithms=args.all_algorithms,
    )
