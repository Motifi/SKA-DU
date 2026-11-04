# -*- coding: utf-8 -*-
"""WSR-vs-latency trade-off figure at K=30.

The classical reference is not a single point: each solver is swept over its
iteration budget (1 to 100), and every iteration count is a distinct
(quality, cost) operating point.  Two frontiers are drawn -- JT-WMMSE and
G-R-WMMSE -- because they reach a similar quality at very different costs.
Plotting each sweep as one connected curve is what makes this a trade-off plot
rather than a scatter of methods.

The two learned methods are single points.  ``main_table_K30.csv`` supplies
both their WSR and their single-thread CPU latency; the sweep CSV supplies the
classical frontiers, on the same measurement protocol (batch=1, threads=1,
ms/sample mean over 20 timed samples).

Note that K is NOT a design knob, so this figure fixes K=30: connecting points
across K would trace a locus over scenarios, not a set of alternatives.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, save_fig

SWEEP_PATH = PROJECT_ROOT / "compare" / "results" / "wmmse_iter_sweep_v2_K30.csv"
PARALLEL_JSON_PATH = PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "parallel_latency_K30.json"
MAIN_TABLE_PATH = PROJECT_ROOT / "compare" / "results" / "main_table_K30.csv"
OUT_DIR = PLOTS_RESULTS_ROOT / "baseline_v3"
STEM = "pareto_wsr_latency_K30"

LATENCY_COLUMN = "ms_per_sample_single"

# Each classical solver contributes its own iteration frontier.  The style key
# selects colour/marker; the label names the sweep, and ``annotated_iters``
# keeps the labels from turning the curve into a wall of text.
FRONTIERS = [
    {
        "algo": "WMMSE",
        # Colour/marker only: the sweep is labelled by the FRONTIERS entry, but
        # it borrows WMMSE_100's ink so a reader who maps WMMSE to near-black in
        # the rate-vs-K figure finds the same ink here.
        "style_key": "WMMSE_100",
        "label": "WMMSE (AP-seq.): 1$\\to$100 iters",
        "annotated_iters": {
            1: ((6, -4), "left", "top"),
            5: ((6, -5), "left", "top"),
            10: ((-6, 5), "right", "bottom"),
            100: ((0, 6), "center", "bottom"),
        },
    },
    {
        "algo": "G-R-WMMSE",
        "style_key": "G_R_WMMSE",
        "label": "G-R-WMMSE (AP-par.): 1$\\to$100 iters",
        "annotated_iters": {
            1: ((6, -2), "left", "top"),
            5: ((-6, 3), "right", "bottom"),
            10: ((-6, 3), "right", "bottom"),
            100: ((6, 0), "left", "center"),
        },
    },
]

# The learned methods are single operating points taken from the main table:
# (row, display label, style key).
SINGLE_POINTS = [
    ("DeepFP-CF", "DeepFP-CF", "DEEPFP_CF"),
    ("SKA_DU", "SKA-DU (Ours)", "SKA_DU"),
    ("ADAPTIVE_UNFOLDING", "Sparse unfolding", "ADAPTIVE_UNFOLDING"),
]

# Reference rows used for the horizontal speed-up guide: the comparison is at
# the quality of SKA-DU, so both classical costs are read off that level.
# (sweep algo, iterations, printed name, in-figure name, style key)
SPEEDUP_REFERENCES = [
    ("WMMSE", 5, "WMMSE@5", "WMMSE@5", "WMMSE_100"),
    ("G-R-WMMSE", 100, "G-R-WMMSE@100", "G-R-WMMSE@100", "G_R_WMMSE"),
]

X_LIMITS = (8.0, 8000.0)
Y_LIMITS = (100.0, 226.0)

# Separate offsets for the compressed distributed x-axis.  Only the four
# relevant operating points are labelled; the intervening markers need no text.
DISTRIBUTED_ANNOTATIONS = {
    "WMMSE": {
        1: ((6, -4), "left", "top"),
        5: ((6, -5), "left", "top"),
        100: ((0, 7), "center", "bottom"),
    },
    "G-R-WMMSE": {
        1: ((6, -4), "left", "top"),
        5: ((-6, 3), "right", "bottom"),
        100: ((-8, 8), "right", "bottom"),
    },
}


def load_parallel_data(
    path: Path, distributed: bool = False
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load the parallel benchmark from ``parallel_latency_K30.json``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["main_table_K30"]
    lat_key = "distributed_total_ms" if distributed else "cpu_multithread_ms"

    frontier_by_algo: dict[str, pd.DataFrame] = {}
    for spec in FRONTIERS:
        algo = spec["algo"]
        prefix = f"{algo}@"
        items = []
        for entry in rows:
            model = str(entry["model"])
            if model.startswith(prefix):
                it = int(model.split("@", 1)[1])
                items.append({
                    "algo": algo,
                    "iter": it,
                    LATENCY_COLUMN: float(entry[lat_key]),
                    "wsr": float(entry["wsr_K30"]),
                })
        frontier_by_algo[algo] = pd.DataFrame(items).sort_values("iter").reset_index(drop=True)

    # This benchmark is the documented paper checkpoint; historical labels
    # are scoped to this input, not treated as a universal architecture alias.
    aliases = {"AS-DUGNN v2": "SKA_DU", "SKA-DU": "SKA_DU", "SKA_DU": "SKA_DU",
               "Sparse unfolding": "ADAPTIVE_UNFOLDING", "ADAPTIVE_UNFOLDING": "ADAPTIVE_UNFOLDING"}
    by_model = {}
    for entry in rows:
        key = aliases.get(str(entry["model"]), str(entry["model"]))
        if key in by_model:
            raise ValueError(f"Conflicting benchmark model names: {key}")
        by_model[key] = entry
    model_keys = [name for name in ("SKA_DU", "ADAPTIVE_UNFOLDING") if name in by_model]
    if len(model_keys) != 1:
        raise ValueError(f"Expected exactly one sparse model, got {model_keys}")
    singles_rows = []
    for row_key, model_name in [("DeepFP-CF", "DeepFP-CF"), (model_keys[0], model_keys[0])]:
        entry = by_model[model_name]
        # In distributed mode use GPU/parallel-CPU head latency for learned models.
        lat_val = entry["gpu_cuda_ms"] if (distributed and entry.get("gpu_cuda_ms") is not None) else entry["cpu_multithread_ms"]
        # New benchmark rows explicitly report whether WSR and latency share
        # a checkpoint. Never substitute the unpaired reference WSR. Generic
        # older rows without provenance also cannot form a trustworthy point.
        wsr = entry.get("wsr_K30")
        match = entry.get("wsr_checkpoint_match")
        if match is False or (row_key == "ADAPTIVE_UNFOLDING" and match is not True):
            wsr = None
        singles_rows.append({
            "row": row_key,
            "latency_ms_per_sample_cpu_1thread": float(lat_val) if lat_val is not None else float("nan"),
            "mean_wsr_bps_hz": float(wsr) if wsr is not None else float("nan"),
        })
    return frontier_by_algo, pd.DataFrame(singles_rows).set_index("row")


def load_frontier(path: Path, algo: str) -> pd.DataFrame:
    """Return one solver's iteration sweep, sorted by iteration count."""
    df = pd.read_csv(path)
    frontier = df[df["algo"] == algo].sort_values("iter")
    if frontier.empty:
        raise SystemExit(f"no {algo} rows in {path}")
    return frontier.reset_index(drop=True)


def load_single_points(path: Path) -> pd.DataFrame:
    """Return the main table indexed by ``row``, requiring every plotted row."""
    df = pd.read_csv(path)
    df["row"] = df["row"].replace({"AS-DUGNN v2 (Ours)": "SKA_DU", "SKA-DU (Ours)": "SKA_DU", "SKA-DU": "SKA_DU"})
    if df["row"].duplicated().any():
        raise ValueError("Conflicting main-table row names after normalization")
    missing = [row for row in ("DeepFP-CF", "SKA_DU") if row not in set(df["row"])]
    if missing:
        raise SystemExit(f"{path} is missing rows: {missing}")
    return df.set_index("row")


def draw_frontier(ax, frontier: pd.DataFrame, spec: dict) -> None:
    """Draw one iteration sweep: connecting line, markers and iter labels."""
    style = get_style(spec["style_key"])
    color = style["color"]

    ax.plot(
        frontier[LATENCY_COLUMN], frontier["wsr"],
        color=color, linestyle=style.get("linestyle", "-"), linewidth=1.2,
        alpha=0.85, zorder=1, label=spec["label"],
    )
    ax.plot(
        frontier[LATENCY_COLUMN], frontier["wsr"],
        marker=style["marker"], color=color, linestyle="none",
        markerfacecolor="none", markeredgecolor=color,
        markersize=4.5, markeredgewidth=0.9, alpha=0.75, zorder=2,
    )

    for _, row in frontier.iterrows():
        it = int(row["iter"])
        if it not in spec["annotated_iters"]:
            continue
        fill = it == int(frontier["iter"].max())
        ax.plot(
            row[LATENCY_COLUMN], row["wsr"],
            marker=style["marker"], color=color, linestyle="none",
            markerfacecolor=color if fill else "none",
            markeredgecolor=color, markersize=5.0, zorder=3,
        )
        offset, ha, va = spec["annotated_iters"][it]
        ax.annotate(
            f"{it} iter", (row[LATENCY_COLUMN], row["wsr"]),
            xytext=offset, textcoords="offset points",
            fontsize=6.5, ha=ha, va=va, color=color,
        )


def draw_speedup_guide(ax, frontier_by_algo: dict, singles: pd.DataFrame,
                       distributed: bool = False) -> None:
    """Draw the horizontal SKA-DU level and annotate the two speed-ups."""
    ours_x = float(singles.loc["SKA_DU", "latency_ms_per_sample_cpu_1thread"])
    ours_y = float(singles.loc["SKA_DU", "mean_wsr_bps_hz"])

    references = []
    for algo, iters, _, plot_name, style_key in SPEEDUP_REFERENCES:
        row = frontier_by_algo[algo].loc[frontier_by_algo[algo]["iter"] == iters].iloc[0]
        references.append((float(row[LATENCY_COLUMN]), float(row["wsr"]),
                           plot_name, style_key))
    guide_x = max(ref[0] for ref in references)

    # Horizontal dashed reference at the SKA-DU operating point.  It wears
    # the SKA-DU hue (thin and dotted, so it never reads as a curve of ours)
    # because a neutral grey would now collide with the near-black WMMSE
    # frontier.  The two vertical connectors drop onto the corresponding
    # classical points so the factor is read as cost-at-equal-quality, not as a
    # raw latency ratio.
    ours_color = get_style("SKA_DU")["color"]
    ax.hlines(
        ours_y, ours_x, guide_x,
        colors=ours_color, alpha=0.75, linestyles=(0, (1, 2)), linewidth=0.9,
        zorder=0, label="SKA-DU WSR level",
    )
    for ref_x, ref_y, _, _ in references:
        ax.vlines(
            ref_x, min(ref_y, ours_y), max(ref_y, ours_y),
            colors=ours_color, alpha=0.6, linestyles=":", linewidth=0.9, zorder=0,
        )

    if distributed:
        # Each competitor's own rate travels with its factor.  A blanket
        # "at equal WSR" header would be wrong for WMMSE@5: it peaks at
        # 177.63 bps/Hz, so the 5.1x is a latency ratio between methods that
        # are NOT at the same rate (ours is 7.45 bps/Hz higher as well).
        lines = [f"SKA-DU: {ours_y:.2f} bps/Hz in {ours_x:.1f} ms"]
        for ref_x, ref_y, plot_name, _ in references:
            lines.append(f"{ref_x / ours_x:.1f}$\\times$ vs {plot_name} "
                         f"({ref_y:.2f} bps/Hz)")
        ax.text(
            0.47, 0.325, "\n".join(lines), transform=ax.transAxes,
            fontsize=6.2, ha="left", va="bottom", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.45", lw=0.6),
            zorder=6,
        )
        return

    for ref_x, _, plot_name, style_key in references:
        speedup = ref_x / ours_x
        is_farthest = ref_x == guide_x
        label = f"{speedup:.1f}$\\times$ vs {plot_name}"
        # At the nearer reference (WMMSE@5, x~100-130 ms), the space ABOVE the
        # horizontal guide y=185 is completely open; at the farther reference
        # (G-R-WMMSE@100, x~530 ms), the space BELOW y=185 is completely open.
        if not is_farthest:
            xytext, ha, va = (0, 6), "center", "bottom"
        elif ref_x < 200.0:
            xytext, ha, va = (5, -8), "left", "top"
        else:
            xytext, ha, va = (-4, -8), "right", "top"
        ax.annotate(
            label, (ref_x, ours_y),
            xytext=xytext, textcoords="offset points",
            fontsize=6.5, ha=ha, va=va,
            color=get_style(style_key)["color"], zorder=6,
        )


def main() -> None:
    """Draw the trade-off figure and print every plotted coordinate."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--single-thread", action="store_true",
                        help="Plot the legacy 1-thread unvectorised benchmark instead of the parallel benchmark.")
    parser.add_argument("--distributed", action="store_true",
                        help="Plot the distributed multi-AP wall-clock model (1 processor per AP).")
    args = parser.parse_args()

    if not args.single_thread and PARALLEL_JSON_PATH.exists():
        frontier_by_algo, singles = load_parallel_data(
            PARALLEL_JSON_PATH, distributed=args.distributed
        )
        if args.distributed:
            xlabel = "Distributed Multi-AP Wall-Clock Latency (ms/sample)"
            stem = f"{STEM}_distributed"
            x_limits = (4.0, 4000.0)
        else:
            xlabel = "Parallel Execution Latency (ms/sample)"
            stem = STEM
            x_limits = X_LIMITS
    else:
        frontier_by_algo = {
            spec["algo"]: load_frontier(SWEEP_PATH, spec["algo"]) for spec in FRONTIERS
        }
        singles = load_single_points(MAIN_TABLE_PATH)
        xlabel = "CPU Single-Thread Latency (ms/sample)"
        stem = f"{STEM}_single_thread" if args.single_thread else STEM
        x_limits = (10.0, 20000.0)

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=300)

    for spec in FRONTIERS:
        if args.distributed:
            spec = dict(spec, annotated_iters=DISTRIBUTED_ANNOTATIONS[spec["algo"]])
        draw_frontier(ax, frontier_by_algo[spec["algo"]], spec)

    plotted = []
    for row, label, style_key in SINGLE_POINTS:
        if row not in singles.index:
            continue
        if pd.isna(singles.loc[row, "mean_wsr_bps_hz"]) or pd.isna(singles.loc[row, "latency_ms_per_sample_cpu_1thread"]):
            print(f"[Skip] {label}: paired WSR or latency is unavailable")
            continue
        s = get_style(style_key)
        x = float(singles.loc[row, "latency_ms_per_sample_cpu_1thread"])
        y = float(singles.loc[row, "mean_wsr_bps_hz"])
        plotted.append((row, x, y))

        is_ours = style_key == "SKA_DU"
        ax.plot(
            x, y, marker=s["marker"], color=s["color"], linestyle="none",
            label=label,
            markeredgecolor=s["color"] if is_ours else "white",
            markeredgewidth=1.2 if is_ours else 0.6,
            # A single point on an iteration frontier needs to be findable, not
            # dominant: 9 pt read as a blob next to the 6 pt learned-baseline
            # marker and the 5 pt sweep markers.
            markersize=6.8 if is_ours else 5.5,
            zorder=5 if is_ours else 4,
        )
        # DeepFP-CF sits just below SKA-DU.  On the distributed axis the
        # G-R-WMMSE frontier climbs through the space to its right, so that
        # label goes to the LEFT of the marker; the parallel axis keeps it
        # underneath.
        if is_ours:
            offset, ha, va = (0, 8), "center", "bottom"
        elif args.distributed:
            offset, ha, va = (-8, 0), "right", "center"
        else:
            offset, ha, va = (0, -8), "center", "top"
        ax.annotate(
            label, (x, y), xytext=offset,
            textcoords="offset points", fontsize=7,
            ha=ha, va=va, color="0.2",
        )

    # No speed-up callout on the distributed panel: any single factor there has
    # to pick a reference budget, and every choice is defensible only under a
    # different reading (matched rate, matched iteration count, or each solver's
    # final point).  The frontier itself carries the trade-off; the factor
    # belongs in the text, where it can be stated with its conditioning.
    has_paper_point = ("SKA_DU" in singles.index and
                       pd.notna(singles.loc["SKA_DU", "mean_wsr_bps_hz"]) and
                       pd.notna(singles.loc["SKA_DU", "latency_ms_per_sample_cpu_1thread"]))
    if not args.distributed and has_paper_point:
        draw_speedup_guide(ax, frontier_by_algo, singles, distributed=args.distributed)

    ax.set_xscale("log")
    ax.set_xlim(*x_limits)
    ax.set_ylim(*Y_LIMITS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.grid(True, which="major", linestyle="--", linewidth=0.4, alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.2)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95, edgecolor="black")

    save_fig(fig, OUT_DIR, stem)

    print(f"[Pareto] mode={'single-thread' if args.single_thread else 'parallel'}")
    for spec in FRONTIERS:
        frontier = frontier_by_algo[spec["algo"]]
        print(f"[Pareto] {spec['algo']} frontier (iter, ms/sample, WSR):")
        for _, row in frontier.iterrows():
            print(f"  {int(row['iter']):>4}  {row[LATENCY_COLUMN]:10.2f}  {row['wsr']:9.4f}")
    print("[Pareto] learned points (ms/sample, WSR):")
    for row, x, y in plotted:
        print(f"  {row:<20} {x:10.2f}  {y:9.4f}")

    if has_paper_point:
        ours_x = float(singles.loc["SKA_DU", "latency_ms_per_sample_cpu_1thread"])
        print("[Pareto] speed-ups over SKA-DU (same-latency ratio):")
        for algo, iters, print_name, _, _ in SPEEDUP_REFERENCES:
            row = frontier_by_algo[algo].loc[frontier_by_algo[algo]["iter"] == iters].iloc[0]
            print(f"  {print_name:<16} {float(row[LATENCY_COLUMN]) / ours_x:8.2f}x")


if __name__ == "__main__":
    main()
