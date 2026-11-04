# -*- coding: utf-8 -*-
"""Plot mean weighted sum rate (WSR) against the number of users K.

The default figure is the main-text lineup WMMSE (100 iters) / G-R-WMMSE
(100 iters) / DeepFP-CF / SKA-DU; ``--all-algorithms`` restores the full
appendix set in ``FULL_ALGORITHM_ORDER`` (only algorithms present in the data
are drawn).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import (
    FULL_ALGORITHM_ORDER,
    apply_ieee_style, as_csv_paths, get_style, normalize_algorithm_name,
    save_fig,
)

BASELINE_V3_CSV = (
    PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "comparison_metrics_all_K.csv"
)
COMPARISON_CSVS = [
    BASELINE_V3_CSV,
    PROJECT_ROOT / "compare" / "results" / "deepfp_cf_allK" / "comparison_metrics_all_K.csv",
    # The WMMSE curve is the 5-iteration operating point (kept as "WMMSE").
    # baseline_v3's WMMSE rows are the 100-iteration solver, so they are
    # relabelled "WMMSE_100" below before the frames are concatenated;
    # otherwise both sources share the label "TopK Association + WMMSE" and
    # drop_duplicates(keep="last") would throw the 100-iteration curve away.
    PROJECT_ROOT / "compare" / "results" / "wmmse_at5_detailed" / "comparison_metrics_wmmse5_allK.csv",
]
# Applied only to the baseline_v3 frame (100-iteration WMMSE).
WMMSE_100_RENAMES = {
    "TopK Association + WMMSE": "WMMSE_100",
    "Top-K Association + WMMSE": "WMMSE_100",
}
OUTPUT_DIR = PLOTS_RESULTS_ROOT / "baseline_v3"
REQUIRED_COLUMNS = {"K", "Algorithm", "Mean WSR"}

# Main-text lineup for this panel specifically.  It is deliberately NOT the
# shared ``MAIN_FIGURE_ALGOS``: the CDF / boxplot / histogram figures keep the
# 5-iteration WMMSE, while the headline rate-vs-K figure shows the
# cross-AP-parallel G-R-WMMSE at the same 100-iteration budget instead.
MAIN_TEXT_ALGOS = ("WMMSE_100", "G_R_WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU")


def load_comparison_table(paths) -> pd.DataFrame:
    """Return mean WSR per algorithm column, indexed by K.

    ``paths`` is one path or an iterable of paths.  Rows whose algorithm is not
    in ``FULL_ALGORITHM_ORDER`` are dropped; for a repeated (K, algorithm) row,
    the later source wins.
    """
    frames = []
    for path in as_csv_paths(paths):
        if not path.exists():
            print(f"[Skip] comparison CSV not found: {path}")
            continue

        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        # baseline_v3 carries the converged 100-iteration WMMSE; relabel it
        # before concatenation so the 5-iteration source keeps "WMMSE".
        if path == BASELINE_V3_CSV and "Algorithm" in df.columns:
            df["Algorithm"] = (
                df["Algorithm"].astype(str).str.strip().replace(WMMSE_100_RENAMES)
            )
        if not REQUIRED_COLUMNS.issubset(df.columns):
            raise ValueError(
                f"comparison_metrics_all_K.csv format error ({path}). "
                f"Need columns {sorted(REQUIRED_COLUMNS)}, but got {list(df.columns)}"
            )
        frames.append(df[["K", "Algorithm", "Mean WSR"]])

    if not frames:
        raise FileNotFoundError(f"No comparison CSV found in: {paths}")

    df = pd.concat(frames, ignore_index=True)
    df["Algorithm"] = df["Algorithm"].map(normalize_algorithm_name)
    df = df[df["Algorithm"].isin(FULL_ALGORITHM_ORDER)]
    # Later sources win, so an authoritative table overrides a stale one
    # instead of the two values being averaged for the same (K, algorithm).
    df = df.drop_duplicates(subset=["K", "Algorithm"], keep="last")

    present = [alg for alg in FULL_ALGORITHM_ORDER if alg in set(df["Algorithm"])]
    return (
        df.pivot(index="K", columns="Algorithm", values="Mean WSR")
          .reindex(columns=present)
          .sort_index()
    )


def plot_wsr_vs_k(table: pd.DataFrame, output_dir: Path, all_algorithms: bool) -> None:
    """Draw the WSR-vs-K curves and save compare_wsr.{png,pdf} into ``output_dir``."""
    print("Comparison table (mean WSR, index = K):")
    print(table)

    preferred = FULL_ALGORITHM_ORDER if all_algorithms else MAIN_TEXT_ALGOS
    plot_order = [alg for alg in preferred if alg in table.columns]
    if not plot_order:
        print(f"[Error] No algorithm columns found. Columns = {list(table.columns)}")
        return

    k_values = sorted(table.index.dropna().unique())

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)

    plotted_any = False
    for alg_name in plot_order:
        series = table[alg_name].dropna()
        if series.empty:
            print(f"[Skip] {alg_name} has no valid values")
            continue

        plotted_any = True
        style = get_style(alg_name)
        # Emphasize the proposed method.  With only three curves the baselines
        # can be drawn slightly heavier (1.8) while still reading as secondary.
        emphasis = (
            {"linewidth": 2.2, "markersize": 6, "zorder": 5}
            if alg_name == "SKA_DU"
            else {"linewidth": 1.8, "markersize": 6}
        )
        ax.plot(
            series.index,
            series.to_numpy(),
            label=style.get("label", alg_name),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            markeredgecolor="white",
            markeredgewidth=0.5,
            **emphasis,
        )

    if not plotted_any:
        print("[Error] No valid curves were plotted.")
        return

    ax.set_xlabel(r"Number of Users (K)")
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(int(k)) for k in k_values])
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(
        ncol=1,
        loc="best",
        framealpha=0.95,
        edgecolor="black",
        fontsize=8,
    )

    # The appendix variant gets its own filename: writing both modes to
    # ``compare_wsr`` would silently clobber the main-text figure.
    stem = "compare_wsr_all_algorithms" if all_algorithms else "compare_wsr"
    save_fig(fig, output_dir, stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot WSR versus number of users (main comparison figure)."
    )
    parser.add_argument(
        "--all-algorithms", action="store_true",
        help="plot the full data-driven algorithm set (appendix reproduction) "
             "instead of the main-text lineup WMMSE (100 iters) / "
             "G-R-WMMSE (100 iters) / DeepFP-CF / SKA-DU",
    )
    args = parser.parse_args()

    comparison_table = load_comparison_table(COMPARISON_CSVS)
    plot_wsr_vs_k(comparison_table, OUTPUT_DIR, all_algorithms=args.all_algorithms)
