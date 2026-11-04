# -*- coding: utf-8 -*-
"""Cross-K generalization: WSR of a K=50-trained model evaluated at K=10..50."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import (
    apply_ieee_style, get_style, normalize_algorithm_columns,
    normalize_algorithm_name, pick_train_k, pick_x_column,
)

PER_K_CSV = (
    PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "comparison_metrics_all_K.csv"
)

# The cross-K frame holds the K=50-trained checkpoints.  WMMSE has no "training
# K" at all -- it is re-solved at every K -- so exactly one 100-iteration curve
# is a meaningful reference; the 5-iteration operating point says nothing about
# generalization and was dropped.
CROSS_K_ALGOS = ("WMMSE_100", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU")

# Display labels override the shared ones: both SKA-DU curves are ours, so
# the legend has to distinguish the training regime, not the method.
DISPLAY_LABELS = {
    "WMMSE_100": "WMMSE (100 iters), per-$K$",
    "DEEPFP_CF": "DeepFP-CF (trained at $K=50$)",
    "SKA_DU": "SKA-DU (trained at $K=50$)",
    "ADAPTIVE_UNFOLDING": "Sparse unfolding (trained at $K=50$)",
}
PER_K_LABEL = "SKA-DU (trained per $K$)"


def load_per_k_ska_du(path: Path) -> dict:
    """Per-K-trained SKA-DU WSR keyed by test K (the retraining ceiling)."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    raw_names = df["Algorithm"].astype(str).str.strip()
    mask = raw_names.map(normalize_algorithm_name) == "SKA_DU"
    # Only the archived, documented paper reference has this legacy label.
    # Newly generated generic adaptive rows cannot establish paper provenance.
    if Path(path).resolve() == PER_K_CSV.resolve():
        mask |= raw_names == "TopK Association + AS-DUGNN"
    sub = df[mask]
    if sub.empty:
        raise SystemExit(f"no SKA-DU rows in {path}")
    if sub["K"].duplicated().any():
        raise ValueError("Conflicting paper reference rows for the same K")
    return {int(k): float(v) for k, v in zip(sub["K"], sub["Mean WSR"])}


def plot_diff_user_curve(csv_path, output_dir) -> None:
    """Draw each algorithm's WSR across test K and save diff_user_compare.{png,pdf}."""
    print(f"Reading data from: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[Error] CSV not found: {csv_path}")
        return

    df = normalize_algorithm_columns(df)

    x_col = pick_x_column(df)
    if x_col is None:
        print(f"[Error] CSV missing x-axis column. Columns = {list(df.columns)}")
        return

    df = df.sort_values(by=x_col)
    k_values = sorted(df[x_col].dropna().unique())
    sorted_algos = [alg for alg in CROSS_K_ALGOS if alg in df.columns]

    if len(sorted_algos) == 0:
        print(f"[Error] No algorithm columns found. Columns = {list(df.columns)}")
        return

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)

    plotted_any = False
    for zorder, alg_name in enumerate(sorted_algos, start=1):
        series = df[[x_col, alg_name]].dropna()
        if series.empty:
            print(f"[Skip] {alg_name} has no valid values")
            continue

        plotted_any = True
        style = get_style(alg_name)
        is_proposed = alg_name == "SKA_DU"

        ax.plot(
            series[x_col],
            series[alg_name],
            label=DISPLAY_LABELS.get(alg_name, style.get("label", alg_name)),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=2.0 if is_proposed else 1.5,
            markersize=6 if is_proposed else 5,
            zorder=10 if is_proposed else zorder,
        )

    # The ceiling: SKA-DU retrained separately at every K.  Same hue as the
    # cross-K curve (it is the same method) and distinguished by line style and
    # a hollow marker, so the vertical gap reads as the cost of training once.
    per_k = load_per_k_ska_du(PER_K_CSV)
    per_k_style = get_style("SKA_DU")
    per_k_xs = [k for k in k_values if int(k) in per_k]
    per_k_ys = [per_k[int(k)] for k in per_k_xs]
    if per_k_xs:
        plotted_any = True
        ax.plot(
            per_k_xs, per_k_ys,
            label=PER_K_LABEL,
            marker=per_k_style["marker"], color=per_k_style["color"],
            linestyle=(0, (4, 2)),
            markerfacecolor="white",
            markeredgecolor=per_k_style["color"], markeredgewidth=1.2,
            # Draw the ceiling *under* the cross-K curve and slightly larger, so
            # where the two coincide (K >= 40) the white ring still shows around
            # the filled marker instead of vanishing behind it.
            linewidth=1.4, markersize=9.0, zorder=8,
        )

    if not plotted_any:
        print("[Error] No valid curves were plotted.")
        return

    ax.set_xlabel(r"Test Number of Users ($K_{\mathrm{test}}$)")
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(int(k)) for k in k_values])

    train_k = pick_train_k(df)
    if train_k is not None:
        ax.axvline(
            x=train_k,
            color="gray",
            linestyle=":",
            alpha=0.7,
            linewidth=1.0,
        )

    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    ax.legend(
        ncol=1,
        loc="lower right",
        framealpha=0.95,
        edgecolor="black",
        fontsize=7.5,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path_png = output_dir / "diff_user_compare.png"
    save_path_pdf = output_dir / "diff_user_compare.pdf"

    plt.tight_layout()
    plt.savefig(save_path_png, bbox_inches="tight")
    plt.savefig(save_path_pdf, bbox_inches="tight")
    print(f"[Plot] Saved to {save_path_png}")
    print(f"[Plot] Saved to {save_path_pdf}")
    plt.close()


if __name__ == "__main__":
    csv_file = PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "diff_user_compare_crossK.csv"
    results_dir = PLOTS_RESULTS_ROOT / "baseline_v3"
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_diff_user_curve(csv_file, results_dir)
