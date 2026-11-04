# -*- coding: utf-8 -*-
"""Channel-generalization figure normalized to the 100 % G-R-WMMSE baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, normalize_algorithm_columns

# The learned curves; the baseline is the explicit 100 % G-R-WMMSE reference
# line drawn below.
ALG_ORDER = ["DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU"]


def _normalize_algorithm_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize algorithm columns and display WMMSE data as G_R_WMMSE."""
    df = normalize_algorithm_columns(df)
    if "WMMSE" in df.columns and "G_R_WMMSE" not in df.columns:
        df = df.rename(columns={"WMMSE": "G_R_WMMSE"})
    return df


def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read one percentage CSV, or return None if the file is missing."""
    if not path.exists():
        print(f"[Error] File not found: {path}")
        return None
    df = _normalize_algorithm_columns(pd.read_csv(path))
    print(f"[Info] Reading {path}")
    print(f"[Info] Columns: {df.columns.tolist()}")
    return df


def _plot_subplot(ax, df: pd.DataFrame, x_col: str, xlabel: str, title: str) -> None:
    """Draw the normalized curves plus the 100 % reference line onto ``ax``."""
    if df is None:
        ax.set_axis_off()
        return

    if x_col not in df.columns:
        print(f"[Error] Missing x column '{x_col}', got {df.columns.tolist()}")
        ax.set_axis_off()
        return

    ax.axhline(
        y=100.0,
        color=get_style("G_R_WMMSE").get("color", "gray"),
        linestyle="--",
        linewidth=1.5,
        label="G-R-WMMSE baseline",
    )

    plotted_any = False

    for alg in ALG_ORDER:
        if alg not in df.columns:
            print(f"[Skip] {alg} not in dataframe")
            continue

        series = df[[x_col, alg]].copy()
        series[x_col] = pd.to_numeric(series[x_col], errors="coerce")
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
        plotted_any = True

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Performance Percentage (%)")
    ax.set_title(title, fontsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    try:
        xs = pd.to_numeric(df[x_col], errors="coerce").dropna().tolist()
        if len(xs) > 10:
            int_ticks = [x for x in xs if float(x).is_integer()]
            if int_ticks:
                ax.set_xticks(int_ticks)
                ax.set_xticklabels([str(int(x)) for x in int_ticks])
            else:
                ax.set_xticks(xs[::2])
        else:
            ax.set_xticks(xs)
    except Exception:
        pass

    ax.tick_params(axis="x", rotation=0)

    if not plotted_any:
        print(f"[Warn] No model curves plotted in {title}")


def plot_percentage(data_dir: Path | None = None,
                    out_dir: Path | None = None,
                    out_stem: str = "channel_generalization_percent") -> None:
    """Render the percentage-normalized channel-generalization figure.

    ``data_dir`` defaults to ``compare/results/baseline_v3`` and ``out_dir`` to
    ``plots/results/baseline_v3``; passing ``--data_dir .../baseline_v3_k30``
    renders the K=30 hotspot sweep without touching the K=50 defaults.
    """
    data_dir = Path(data_dir) if data_dir is not None else (
        PROJECT_ROOT / "compare" / "results" / "baseline_v3")
    out_dir = Path(out_dir) if out_dir is not None else (
        PLOTS_RESULTS_ROOT / "baseline_v3")

    df_rayleigh = _read_csv(data_dir / "general_rayleigh_new.csv")
    df_rician = _read_csv(data_dir / "general_rician_new.csv")
    df_los = _read_csv(data_dir / "general_los_new.csv")

    apply_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), dpi=300)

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
        xlabel=r"Rician $K$-Factor",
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
            handles,
            labels,
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.5, -0.03),
            frameon=True,
            edgecolor="black",
            fontsize=8.0,
        )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.24)

    out_png = out_dir / f"{out_stem}.png"
    out_pdf = out_dir / f"{out_stem}.pdf"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_png, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"[Done] Saved to {out_png}")
    print(f"[Done] Saved to {out_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", type=str, default=None,
                    help="directory holding general_{rayleigh,rician,los}_new.csv "
                         "(default: compare/results/baseline_v3)")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="output directory (default: plots/results/baseline_v3)")
    ap.add_argument("--out_stem", type=str,
                    default="channel_generalization_percent",
                    help="output file stem (no extension)")
    cli = ap.parse_args()
    plot_percentage(cli.data_dir, cli.out_dir, cli.out_stem)
