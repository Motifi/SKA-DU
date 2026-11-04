# -*- coding: utf-8 -*-
"""Inference latency versus K for historical adaptive and dense graph unfolding models."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, normalize_algorithm_columns

PLOT_ORDER = ["ADAPTIVE_UNFOLDING", "DENSE_UNFOLDING"]


def plot_latency_curve(csv_path, output_file) -> None:
    """Plot per-sample inference latency against K and write PNG and PDF."""
    path_obj = Path(csv_path)
    if not path_obj.exists():
        print(f"[Error] CSV not found: {path_obj}")
        return

    print(f"[Info] Reading {path_obj}...")
    df = pd.read_csv(path_obj)
    # Producer identifies this particular DUGNN column as DenseDUGNN.
    df.columns = [str(c).strip() for c in df.columns]
    df = normalize_algorithm_columns(df.rename(columns={"DUGNN": "DENSE_UNFOLDING"}))

    required_cols = {"K", *PLOT_ORDER}
    if not required_cols.issubset(df.columns):
        print(f"[Error] Missing required columns. Need {sorted(required_cols)}, "
              f"got {list(df.columns)}")
        return

    K = pd.to_numeric(df["K"], errors="coerce")

    plot_items = []
    for alg in PLOT_ORDER:
        if alg in df.columns:
            plot_items.append((alg, pd.to_numeric(df[alg], errors="coerce")))

    apply_ieee_style()

    # Same canvas as compare_wsr.py: 4.2 x 3.2.
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)

    plotted_any = False
    for alg_name, y in plot_items:
        series = pd.DataFrame({"K": K, alg_name: y}).dropna()
        if series.empty:
            print(f"[Skip] {alg_name} has no valid values")
            continue

        plotted_any = True
        style = get_style(alg_name)

        ax.plot(
            series["K"],
            series[alg_name],
            label=style.get("label", alg_name),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            markersize=5,
        )

    if not plotted_any:
        print("[Error] No valid latency curves were plotted.")
        return

    ax.set_xlabel(r"Number of Users (K)")
    ax.set_ylabel("Inference Latency (ms/sample)")

    k_values = sorted(K.dropna().unique())
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(int(k)) for k in k_values])

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    ax.legend(
        ncol=1,
        loc="best",
        framealpha=0.95,
        edgecolor="black",
        fontsize=8
    )

    out_path_obj = Path(output_file)
    out_path_obj.parent.mkdir(parents=True, exist_ok=True)

    save_path_png = out_path_obj.with_suffix(".png")
    save_path_pdf = out_path_obj.with_suffix(".pdf")

    plt.tight_layout()
    plt.savefig(save_path_png, bbox_inches="tight")
    plt.savefig(save_path_pdf, bbox_inches="tight")

    print(f"[Done] Plot saved to: {save_path_png}")
    print(f"[Done] Plot saved to: {save_path_pdf}")

    plt.close(fig)


if __name__ == "__main__":
    csv_path = PROJECT_ROOT / "compare" / "results" / "latency_cpu_comparison_v4.csv"
    out_path = PROJECT_ROOT / "plots" / "results" / "latency_comparison_v4.png"

    plot_latency_curve(csv_path, out_path)
