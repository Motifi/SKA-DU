# -*- coding: utf-8 -*-
"""Channel-generalization figure: WSR versus Rayleigh/Rician/LOS parameters."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, load_results_csv

# The channel-generalization baseline is G-R-WMMSE (its own column), not the
# JT-WMMSE series -- keep the two WMMSE variants separate here too.
ALG_ORDER = ["G_R_WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU"]


def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read one generalization CSV, or return None if the file is missing."""
    if not path.exists():
        print(f"[Error] File not found: {path}")
        return None
    df = load_results_csv(path)
    print(f"[Info] Reading {path}")
    print(f"[Info] Columns: {df.columns.tolist()}")
    return df


def _plot_subplot(ax, df: pd.DataFrame, x_col: str, xlabel: str, title: str) -> None:
    """Draw the WSR-vs-parameter curves of ``ALG_ORDER`` onto ``ax``."""
    if df is None:
        ax.set_axis_off()
        return

    if x_col not in df.columns:
        print(f"[Error] Missing x column '{x_col}', got {df.columns.tolist()}")
        ax.set_axis_off()
        return

    plotted = False

    for alg in ALG_ORDER:
        if alg not in df.columns:
            print(f"[Skip] {alg} not in dataframe")
            continue

        series = df[[x_col, alg]].copy()
        series[alg] = pd.to_numeric(series[alg], errors="coerce")
        series = series.dropna()
        if series.empty:
            print(f"[Skip] {alg} has no valid data in {title}")
            continue

        style = get_style(alg)
        ax.plot(
            series[x_col].values,
            series[alg].values,
            label=style.get("label", alg),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            linewidth=1.7,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        plotted = True

    if not plotted:
        print(f"[Warn] No curves plotted for {title}")
        ax.set_axis_off()
        return

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.45)

    try:
        ax.set_xticks(df[x_col].values)
    except Exception:
        pass

    ax.tick_params(axis="x", rotation=0)


def plot_absolute() -> None:
    """Render the absolute-WSR channel-generalization figure."""
    data_dir = PROJECT_ROOT / "compare" / "results" / "baseline_v3"

    # "absolute" (raw WSR) variant: read the *_raw.csv files.  The non-raw
    # *_new.csv files are the normalized-percentage variants, which
    # plot_channel_generalization_percent.py renders instead.
    df_rayleigh = _read_csv(data_dir / "general_rayleigh_new_raw.csv")
    df_rician = _read_csv(data_dir / "general_rician_new_raw.csv")
    df_los = _read_csv(data_dir / "general_los_new_raw.csv")

    apply_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), dpi=300)

    _plot_subplot(
        axes[0],
        df_rayleigh,
        x_col="Scale",
        xlabel="Rayleigh Scale",
        title="(a) Rayleigh Variance",
    )
    _plot_subplot(
        axes[1],
        df_rician,
        x_col="K_Factor",
        xlabel="Rician K-Factor",
        title="(b) Rician Transition",
    )
    _plot_subplot(
        axes[2],
        df_los,
        x_col="Strength",
        xlabel="LOS Strength",
        title="(c) LOS Adjustment",
    )

    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if len(h) > 0:
            handles, labels = h, l
            break

    if handles:
        fig.legend(
            handles, labels,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.02),
            frameon=True,
            edgecolor="gray",
            fontsize=8,
        )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)

    out_png = PLOTS_RESULTS_ROOT / "baseline_v3" / "channel_generalization_absolute.png"
    out_pdf = PLOTS_RESULTS_ROOT / "baseline_v3" / "channel_generalization_absolute.pdf"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_png, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"[Done] Saved to {out_png}")
    print(f"[Done] Saved to {out_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    plot_absolute()
