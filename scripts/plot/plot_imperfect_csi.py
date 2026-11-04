# -*- coding: utf-8 -*-
"""CSI-error robustness figures: WSR versus random or targeted CSI loss."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from pathlib import Path

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, normalize_algorithm_columns

PLOT_ORDER = ["G_R_WMMSE", "WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU"]


def _normalize_algorithm_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize algorithm columns and rename perfect-CSI RZF to RZF_perfectCSI."""
    df = normalize_algorithm_columns(df)
    rename_map = {
        "RZF (perfect CSI)": "RZF_perfectCSI",
        "RZF_perfect_CSI": "RZF_perfectCSI",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})


def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read one CSI sweep CSV, or return None if the file is missing."""
    if not path.exists():
        print(f"[Error] CSV not found: {path}")
        return None
    df = _normalize_algorithm_columns(pd.read_csv(path))
    print(f"[Info] Reading {path} ...")
    print(f"[Info] Columns: {df.columns.tolist()}")
    return df


def _plot_common(ax, df, x_col, xlabel, percent_mode=False, title=None,
                 legend_loc="upper right") -> bool:
    """Draw the robustness curves onto ``ax``; return whether anything was plotted."""
    plotted = False

    for alg in PLOT_ORDER:
        if alg not in df.columns:
            print(f"[Skip] {alg} not in dataframe")
            continue

        series = df[[x_col, alg]].copy()
        series[alg] = pd.to_numeric(series[alg], errors="coerce")
        series = series.dropna()
        if series.empty:
            print(f"[Skip] {alg} has no valid data")
            continue

        y = series[alg].values
        if percent_mode and "RZF_perfectCSI" in df.columns:
            ref = pd.to_numeric(df["RZF_perfectCSI"], errors="coerce").values
            y = y / ref * 100.0

        style = get_style(alg)
        ax.plot(
            series[x_col].values,
            y,
            label=style.get("label", alg),
            marker=style.get("marker", "o"),
            linestyle=style.get("linestyle", "-"),
            color=style.get("color", None),
            linewidth=1.8,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        plotted = True

    if percent_mode and "RZF_perfectCSI" in df.columns:
        ax.axhline(
            y=100.0,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            label="RZF (Perfect CSI)",
        )
        ax.set_ylabel("Performance Percentage (%)")
    else:
        ax.set_ylabel("Weighted Sum Rate (bps/Hz)")

    if not plotted:
        print("[Error] No valid curves plotted.")
        return False

    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc=legend_loc, frameon=True, edgecolor="gray", framealpha=0.95, fontsize=8)
    return True


def _series_value(df: pd.DataFrame, x_col: str, alg: str, x_value, tol: float = 1e-6):
    """Return ``(x, y)`` of ``alg`` at the closest ``x_value``, or ``None``."""
    if alg not in df.columns:
        return None
    series = df[[x_col, alg]].apply(pd.to_numeric, errors="coerce").dropna()
    if series.empty:
        return None
    idx = (series[x_col] - float(x_value)).abs().idxmin()
    x = float(series.loc[idx, x_col])
    if abs(x - float(x_value)) > tol:
        return None
    return x, float(series.loc[idx, alg])


def _annotate_nominal(ax, df, x_col):
    """Write the drop-free WSR of the learned curves into an empty corner."""
    x0 = float(pd.to_numeric(df[x_col], errors="coerce").min())
    rows = []
    for alg in ("SKA_DU", "DEEPFP_CF"):
        point = _series_value(df, x_col, alg, x0)
        if point is not None:
            rows.append((alg, point[1]))
    for i, (alg, y) in enumerate(rows):
        style = get_style(alg)
        color = style.get("color", "black")
        ax.text(
            0.03,
            0.045 + 0.10 * i,
            f"{style.get('label', alg)}: {y:.2f} bps/Hz (0% drop)",
            transform=ax.transAxes,
            fontsize=7.5,
            color=color,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color,
                      alpha=0.85, lw=0.6),
        )


def _annotate_retention(ax, df, x_col, alg, x_value, nominal_x):
    """Annotate ``alg`` at ``x_value`` with its absolute WSR and % of nominal."""
    point = _series_value(df, x_col, alg, x_value)
    nominal = _series_value(df, x_col, alg, nominal_x)
    if point is None or nominal is None:
        return
    x, y = point
    pct = 100.0 * y / nominal[1] if nominal[1] > 0 else float("nan")
    style = get_style(alg)
    color = style.get("color", "black")
    ax.annotate(
        f"{y:.2f} bps/Hz\n({pct:.1f}% of nominal)",
        xy=(x, y),
        xytext=(0.05, 0.52),
        textcoords="axes fraction",
        fontsize=7.5,
        color=color,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85, lw=0.6),
    )


def plot_random_imperfect(
    csv_path: Path,
    output_png: Path,
    output_pdf: Path,
    percent_mode: bool = False,
) -> None:
    """Render WSR versus the percentage of randomly dropped interference CSI."""
    df = _read_csv(csv_path)
    if df is None:
        return

    if "interference_drop_ratio" not in df.columns:
        print(f"[Error] random sweep CSV must contain 'interference_drop_ratio'. "
              f"Got {df.columns.tolist()}")
        return

    df = df.sort_values("interference_drop_ratio").reset_index(drop=True)
    df["drop_percent"] = df["interference_drop_ratio"] * 100.0

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=300)

    ok = _plot_common(
        ax=ax,
        df=df,
        x_col="drop_percent",
        xlabel="Percentage of Randomly Dropped Interference CSI (%)",
        percent_mode=percent_mode,
    )
    if not ok:
        plt.close(fig)
        return

    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
    plt.tight_layout()

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, bbox_inches="tight")
    plt.savefig(output_pdf, bbox_inches="tight")
    print(f"[Done] Saved plot to {output_png}")
    print(f"[Done] Saved plot to {output_pdf}")
    plt.close(fig)


def plot_targeted_imperfect(
    csv_path: Path,
    output_png: Path,
    output_pdf: Path,
    percent_mode: bool = False,
) -> None:
    """Render WSR versus the percentage of weakest complete CSI dropped."""
    df = _read_csv(csv_path)
    if df is None:
        return

    x_col = None
    for cand in ["weakest_complete_drop_ratio", "drop_ratio", "csi_error"]:
        if cand in df.columns:
            x_col = cand
            break

    if x_col is None:
        print(f"[Error] targeted sweep CSV must contain one of "
              f"['weakest_complete_drop_ratio', 'drop_ratio', 'csi_error']. "
              f"Got {df.columns.tolist()}")
        return

    df = df.sort_values(x_col).reset_index(drop=True)
    df["drop_percent"] = df[x_col] * 100.0

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=300)

    ok = _plot_common(
        ax=ax,
        df=df,
        x_col="drop_percent",
        xlabel="Percentage of Weakest Complete CSI Dropped (%)",
        percent_mode=percent_mode,
        legend_loc="lower left",
    )
    if not ok:
        plt.close(fig)
        return

    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
    plt.tight_layout()

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, bbox_inches="tight")
    plt.savefig(output_pdf, bbox_inches="tight")
    print(f"[Done] Saved plot to {output_png}")
    print(f"[Done] Saved plot to {output_pdf}")
    plt.close(fig)


def plot_combined_random_targeted(
    csv_random: Path,
    csv_targeted: Path,
    output_png: Path,
    output_pdf: Path,
    percent_mode: bool = False,
) -> None:
    """Render the random and targeted CSI-loss panels side by side."""
    df_r = _read_csv(csv_random)
    df_t = _read_csv(csv_targeted)
    if df_r is None or df_t is None:
        return

    if "interference_drop_ratio" not in df_r.columns:
        print("[Error] random CSV missing 'interference_drop_ratio'")
        return

    target_x = None
    for cand in ["weakest_complete_drop_ratio", "drop_ratio", "csi_error"]:
        if cand in df_t.columns:
            target_x = cand
            break
    if target_x is None:
        print("[Error] targeted CSV missing targeted drop-ratio column")
        return

    df_r = df_r.sort_values("interference_drop_ratio").reset_index(drop=True)
    df_t = df_t.sort_values(target_x).reset_index(drop=True)
    df_r["drop_percent"] = df_r["interference_drop_ratio"] * 100.0
    df_t["drop_percent"] = df_t[target_x] * 100.0

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=300)

    ok1 = _plot_common(
        ax=axes[0],
        df=df_r,
        x_col="drop_percent",
        xlabel="Randomly Dropped Interference CSI (%)",
        percent_mode=percent_mode,
        title=None if percent_mode else "(a) Random Interference CSI Drop",
    )

    ok2 = _plot_common(
        ax=axes[1],
        df=df_t,
        x_col="drop_percent",
        xlabel="Weakest Complete CSI Dropped (%)",
        percent_mode=percent_mode,
        title=None if percent_mode else "(b) Targeted Weak-Link CSI Drop",
        legend_loc="lower left",
    )

    if not (ok1 and ok2):
        plt.close(fig)
        return

    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))

    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, bbox_inches="tight")
    plt.savefig(output_pdf, bbox_inches="tight")
    print(f"[Done] Saved combined plot to {output_png}")
    print(f"[Done] Saved combined plot to {output_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    data_dir = PROJECT_ROOT / "compare" / "results" / "baseline_v3"
    results_dir = PLOTS_RESULTS_ROOT / "baseline_v3"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_random = data_dir / "imperfect_csi_random_sweep.csv"
    csv_targeted = data_dir / "imperfect_csi_targeted_sweep.csv"

    print(f"[Init] Data Dir: {data_dir}")
    print(f"[Init] Out Dir:  {results_dir}")

    # The absolute-WSR figure is the paper's robustness comparison.  Do not
    # regenerate the auxiliary RZF-normalized figures: RZF is outside the
    # paper's comparison lineup.  The four PLOT_ORDER series are the only
    # curves in the saved absolute figure.
    PERCENT_MODE = False

    plot_random_imperfect(
        csv_path=csv_random,
        output_png=results_dir / "robustness_random_abs.png",
        output_pdf=results_dir / "robustness_random_abs.pdf",
        percent_mode=PERCENT_MODE,
    )

    plot_targeted_imperfect(
        csv_path=csv_targeted,
        output_png=results_dir / "robustness_targeted_abs.png",
        output_pdf=results_dir / "robustness_targeted_abs.pdf",
        percent_mode=PERCENT_MODE,
    )

    plot_combined_random_targeted(
        csv_random=csv_random,
        csv_targeted=csv_targeted,
        output_png=results_dir / "robustness_combined_abs.png",
        output_pdf=results_dir / "robustness_combined_abs.pdf",
        percent_mode=PERCENT_MODE,
    )
