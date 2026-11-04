# -*- coding: utf-8 -*-
"""K=10 training-curve comparison: SKA-DU versus the historical serving-only model.

Reads ``train_log.csv`` directly from the checkpoint directories hardcoded in
``LOG_PATHS`` and renders loss / train-WSR / val-WSR curves, individually and
as one joint figure, into ``plots/results/ablation_k10_ska_du_vs_serving_only/``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from cf_mimo.paths import PROJECT_ROOT

# The paper checkpoint lives in run_1 of runs/as_dugnn_v2, and the historical
# serving-only model in run_2 of runs/dusgnn.  Paths are hardcoded because these two runs are the only
# ones whose training curves are compared.
LOG_PATHS = [
    PROJECT_ROOT / "runs/as_dugnn_v2" / "run_1" / "M50_K10" / "train_log.csv",
    PROJECT_ROOT / "runs/dusgnn" / "run_2" / "M50_K10" / "train_log.csv",
]

LABELS = [
    "SKA-DU",
    "Serving-only unfolding (historical)",
]
STYLES = {
    "SKA-DU":   {"linestyle": "-",  "marker": "o"},
    "Serving-only unfolding (historical)":   {"linestyle": "--", "marker": "s"},
}

OUT_DIR = PROJECT_ROOT / "plots" / "results" / "ablation_k10_ska_du_vs_serving_only"

# Smoothing window in steps; 1 means no smoothing.
SMOOTH_WINDOW = 5

# Whether to draw the validation-WSR panel.
INCLUDE_VAL = True


def read_log_csv(path: Path) -> pd.DataFrame:
    """Read one ``train_log.csv`` and map its columns to the canonical names."""
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "step":
            col_map[c] = "step"
        elif cl in {"loss", "train_loss"}:
            col_map[c] = "loss"
        elif cl in {"train_wsr", "wsr", "trainwsr"}:
            col_map[c] = "train_wsr"
        elif cl in {"val_wsr", "valwsr", "valid_wsr"}:
            col_map[c] = "val_wsr"

    df = df.rename(columns=col_map)

    if "step" not in df.columns:
        raise ValueError(f"'step' column not found in {path}. Columns: {list(df.columns)}")

    for col in ["step", "loss", "train_wsr", "val_wsr"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("step").reset_index(drop=True)
    return df


def maybe_smooth(series: pd.Series, smooth_window: int) -> pd.Series:
    """Return a rolling mean of ``series`` when a window above 1 is requested."""
    if smooth_window <= 1:
        return series
    return series.rolling(window=smooth_window, min_periods=1).mean()


def plot_metric(
    dfs: list[pd.DataFrame],
    labels: list[str],
    metric: str,
    ylabel: str,
    out_path: Path,
    smooth_window: int = 1,
) -> None:
    """Plot one metric from every log into a single figure at ``out_path``."""
    plt.figure(figsize=(6.2, 4.2), dpi=300)

    plotted = False
    for df, label in zip(dfs, labels):
        if metric not in df.columns:
            print(f"[Skip] {label}: column '{metric}' not found.")
            continue

        sub = df[["step", metric]].dropna()
        if sub.empty:
            print(f"[Skip] {label}: no valid data for '{metric}'.")
            continue

        y = maybe_smooth(sub[metric], smooth_window)
        style = STYLES.get(label, {})
        plt.plot(
            sub["step"], y,
            label=label,
            linewidth=2.0,
            linestyle=style.get("linestyle", "-"),
            marker=style.get("marker", None),
            markersize=4.5,
            markevery=max(1, len(sub) // 12),
        )
        plotted = True

    if not plotted:
        print(f"[Warn] No curve plotted for {metric}.")
        plt.close()
        return

    plt.xlabel("Training Step")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(frameon=True)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    print(f"[Saved] {out_path}")
    plt.close()


def plot_joint_figure(
    dfs: list[pd.DataFrame],
    labels: list[str],
    out_path: Path,
    smooth_window: int = 1,
    include_val: bool = True,
) -> None:
    """Plot loss, train WSR and (optionally) val WSR as side-by-side panels."""
    ncols = 3 if include_val else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.6 * ncols, 4.2), dpi=300)

    panels = [
        ("loss", "Loss"),
        ("train_wsr", "WSR"),
    ]
    if include_val:
        panels.append(("val_wsr", "WSR"))

    for ax, (metric, ylabel) in zip(axes, panels):
        plotted = False
        for df, label in zip(dfs, labels):
            if metric not in df.columns:
                continue
            sub = df[["step", metric]].dropna()
            if sub.empty:
                continue
            y = maybe_smooth(sub[metric], smooth_window)
            style = STYLES.get(label, {})
            ax.plot(
                sub["step"], y,
                label=label,
                linewidth=2.0,
                linestyle=style.get("linestyle", "-"),
                marker=style.get("marker", None),
                markersize=4.0,
                markevery=max(1, len(sub) // 12),
            )
            plotted = True

        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)

        if not plotted:
            ax.set_axis_off()

    handles, legend_labels = None, None
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, legend_labels = h, l
            break

    if handles is not None:
        fig.legend(handles, legend_labels, loc="lower center", ncol=len(labels), frameon=True)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    print(f"[Saved] {out_path}")
    plt.close(fig)


def main() -> None:
    """Load the training logs and render the individual and joint figures."""
    if len(LOG_PATHS) != len(LABELS):
        raise ValueError("LOG_PATHS and LABELS must have the same length.")

    print("[Info] Loading logs...")
    for path in LOG_PATHS:
        print("   ", path)

    dfs = [read_log_csv(path) for path in LOG_PATHS]

    plot_metric(
        dfs, LABELS,
        metric="loss",
        ylabel="Loss",
        out_path=OUT_DIR / "loss.png",
        smooth_window=SMOOTH_WINDOW,
    )

    plot_metric(
        dfs, LABELS,
        metric="train_wsr",
        ylabel="Weighted Sum Rate (bps/Hz)",
        out_path=OUT_DIR / "train_wsr.png",
        smooth_window=SMOOTH_WINDOW,
    )

    if INCLUDE_VAL:
        plot_metric(
            dfs, LABELS,
            metric="val_wsr",
            ylabel="Weighted Sum Rate (bps/Hz)",
            out_path=OUT_DIR / "val_wsr.png",
            smooth_window=SMOOTH_WINDOW,
        )

    plot_joint_figure(
        dfs,
        LABELS,
        out_path=OUT_DIR / "joint.png",
        smooth_window=SMOOTH_WINDOW,
        include_val=INCLUDE_VAL,
    )

    print("[Done] All figures saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
