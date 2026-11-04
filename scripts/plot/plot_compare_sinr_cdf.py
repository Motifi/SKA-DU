# -*- coding: utf-8 -*-
"""Per-user SINR CDF figures, one figure per K, from a detailed SINR CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import (
    FULL_ALGORITHM_ORDER, apply_ieee_style, get_style, normalize_algorithm_name,
)

REQUIRED_COLUMNS = {"K", "Algorithm", "SINR", "SINR_dB"}

# Two sources: the main comparison (WMMSE/G-R-WMMSE/SKA-DU) and the DeepFP-CF
# run.  The 100-iteration JT-WMMSE rows live only in the first one.
DEFAULT_DETAILED_CSVS = (
    PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "detailed_sinr_per_user_allK.csv",
    PROJECT_ROOT / "compare" / "results" / "deepfp_cf_allK" / "detailed_sinr_per_user_allK.csv",
)

# Main-text lineup, SKA_DU last so the proposed curve is drawn on top.
DEFAULT_SINR_ALGOS = ("DEEPFP_CF", "G_R_WMMSE", "WMMSE_100", "ADAPTIVE_UNFOLDING", "SKA_DU")


def _resolved(path) -> Path:
    return Path(path).resolve()


# Sources whose "TopK Association + WMMSE" rows are the converged 100-iteration
# solver (compare_sinr.py's default --wmmse_it_fixedS=100).  Relabel them at load
# time so the 100-iter and 5-iter operating points never merge into one curve.
WMMSE100_SOURCES = {_resolved(DEFAULT_DETAILED_CSVS[0])}


def load_detailed_sinr_csvs(paths, wmmse100_sources=None) -> pd.DataFrame:
    """Read and concatenate the detailed per-user SINR CSVs.

    ``paths`` may be one path or an iterable.  Sources listed in
    ``wmmse100_sources`` have their WMMSE label rewritten to ``WMMSE_100``.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if wmmse100_sources is None:
        wmmse100_sources = WMMSE100_SOURCES
    wmmse100_sources = {_resolved(p) for p in wmmse100_sources}

    frames = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            print(f"[Skip] Detailed SINR CSV not found: {path}")
            continue
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        if _resolved(path) in wmmse100_sources:
            df["Algorithm"] = df["Algorithm"].replace(
                {"TopK Association + WMMSE": "WMMSE_100",
                 "Top-K Association + WMMSE": "WMMSE_100",
                 "WMMSE": "WMMSE_100"}
            )
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "None of the detailed SINR CSVs exist: " + ", ".join(str(p) for p in paths)
        )
    return pd.concat(frames, ignore_index=True)


def plot_sinr_cdf(detailed_csv, output_dir: Path, k_values=None, algorithms=None,
                  use_db: bool = True, xlim=None, wmmse100_sources=None):
    """Draw one per-user SINR CDF figure per K and save it as PNG and PDF.

    ``detailed_csv`` may be a single path or several paths that are concatenated.
    """
    df = load_detailed_sinr_csvs(detailed_csv, wmmse100_sources=wmmse100_sources)

    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError(
            f"Detailed SINR CSV must contain {sorted(REQUIRED_COLUMNS)}, "
            f"but got {list(df.columns)}"
        )

    df["Algorithm"] = df["Algorithm"].map(normalize_algorithm_name)

    if k_values:
        df = df[df["K"].isin(k_values)].copy()

    if algorithms:
        preferred = [normalize_algorithm_name(alg) for alg in algorithms]
    else:
        preferred = list(DEFAULT_SINR_ALGOS)
    df = df[df["Algorithm"].isin(preferred)].copy()

    # Only algorithms that are still part of the comparison get a curve.
    df = df[df["Algorithm"].isin(FULL_ALGORITHM_ORDER)].copy()

    if df.empty:
        raise ValueError(
            "No data left after filtering. Please check K_list / algorithms / CSV content."
        )

    metric_col = "SINR_dB" if use_db else "SINR"
    xlabel = "SINR (dB)" if use_db else "SINR (linear)"
    output_dir.mkdir(parents=True, exist_ok=True)

    for K in sorted(df["K"].unique()):
        sub = df[df["K"] == K].copy()
        if sub.empty:
            continue

        apply_ieee_style()
        fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
        plotted = False

        alg_order = [alg for alg in preferred if alg in set(sub["Algorithm"])]
        for zorder, alg in enumerate(alg_order, start=1):
            vals = sub.loc[sub["Algorithm"] == alg, metric_col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            vals = np.sort(vals)
            cdf = np.arange(1, vals.size + 1, dtype=float) / float(vals.size)

            style = get_style(alg)
            is_proposed = alg == "SKA_DU"
            ax.plot(
                vals,
                cdf,
                label=style.get("label", alg),
                linestyle=style.get("linestyle", "-"),
                color=style.get("color", None),
                linewidth=2.0 if is_proposed else 1.5,
                zorder=10 if is_proposed else zorder,
            )
            plotted = True

        if not plotted:
            plt.close(fig)
            continue

        ax.set_xlabel(xlabel)
        ax.set_ylabel("CDF")
        ax.set_ylim(0.0, 1.0)
        if xlim is not None:
            ax.set_xlim(float(xlim[0]), float(xlim[1]))
            tail_note = ""
            for wmmse_key in ("WMMSE_100", "WMMSE"):
                if wmmse_key in set(sub["Algorithm"]):
                    min_db = sub.loc[sub["Algorithm"] == wmmse_key, metric_col].min()
                    tail_note = "WMMSE tail clipped\n(min %.1f dB)" % float(min_db)
                    break
            ax.text(
                0.02, 0.02, tail_note,
                transform=ax.transAxes, fontsize=6, va="bottom", ha="left", alpha=0.8,
            )
        ax.set_title(f"Per-UE SINR CDF (K={int(K)})", fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
        ax.legend(loc="best", framealpha=0.95, edgecolor="black", fontsize=8)

        plt.tight_layout()
        suffix = "db" if use_db else "linear"
        if xlim is not None:
            suffix += "_clip"
        png = output_dir / f"compare_perUE_sinr_cdf_K{int(K)}_{suffix}.png"
        pdf = output_dir / f"compare_perUE_sinr_cdf_K{int(K)}_{suffix}.pdf"
        plt.savefig(png, bbox_inches="tight")
        plt.savefig(pdf, bbox_inches="tight")
        print(f"[Plot] Saved to {png}")
        print(f"[Plot] Saved to {pdf}")
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for the per-user SINR CDF figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed_csvs", nargs="+", type=str,
                        default=[str(p) for p in DEFAULT_DETAILED_CSVS],
                        help="Detailed per-user SINR CSVs that are concatenated "
                             "(default: main comparison + DeepFP-CF).")
    parser.add_argument("--wmmse100_csvs", nargs="+", type=str,
                        default=[str(DEFAULT_DETAILED_CSVS[0])],
                        help="Sources whose 'TopK Association + WMMSE' rows are the "
                             "100-iteration solver and are relabeled WMMSE_100.")
    parser.add_argument("--output_dir", type=str, default="plots/results/baseline_v3")
    parser.add_argument("--K_list", type=int, nargs="+", default=[30])
    parser.add_argument("--algorithms", nargs="+", default=None,
                        help=f"Algorithms to draw (default: {' '.join(DEFAULT_SINR_ALGOS)}).")
    parser.add_argument("--linear", action="store_true",
                        help="Plot linear SINR CDF instead of dB.")
    parser.add_argument("--xmin", type=float, default=None,
                        help="Clip x-axis min (adds a '_clip' suffix; JT-WMMSE's low tail "
                             "can span <-100 dB).")
    parser.add_argument("--xmax", type=float, default=None, help="Clip x-axis max.")
    return parser


def main() -> None:
    """Parse the CLI arguments and render the per-user SINR CDF figures."""
    args = build_parser().parse_args()
    plot_sinr_cdf(
        detailed_csv=[Path(p) for p in args.detailed_csvs],
        output_dir=Path(args.output_dir),
        k_values=args.K_list,
        algorithms=args.algorithms,
        use_db=not args.linear,
        xlim=(args.xmin, args.xmax) if (args.xmin is not None or args.xmax is not None) else None,
        wmmse100_sources=[Path(p) for p in args.wmmse100_csvs],
    )


if __name__ == "__main__":
    main()
