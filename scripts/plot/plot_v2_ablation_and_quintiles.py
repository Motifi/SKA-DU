# -*- coding: utf-8 -*-
"""SKA-DU ablation, channel-quintile diagnosis and K=30 convergence.

Three figures at K=30:

* ``v2_ablation_and_quintiles_K30`` -- 1x2 paper figure: (a) the progressive
  module ablation from the base unfolding model to SKA-DU and (b) the per-user
  unweighted rate by channel-strength quintile.
* ``v2_module_ablation_K30`` -- panel (a) as a single-column figure.
* ``v2_quintile_rates_K30`` -- panel (b) as a single-column figure.
* ``convergence_v2_K30`` -- validation WSR versus training step for SKA-DU, DeepFP-CF and the two upgrade arms, read straight from ``train_log.csv``.

All numbers are the frozen results recorded in
``docs/experiments/arm_results.md`` and
``docs/experiments/as_dugnn_v2_paper_reference.md`` (sections 3.1 and 3.2).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, save_fig

OUT_DIR = PLOTS_RESULTS_ROOT / "baseline_v3"

COMBINED_STEM = "v2_ablation_and_quintiles_K30"
ABLATION_STEM = "v2_module_ablation_K30"
QUINTILE_STEM = "v2_quintile_rates_K30"
CONVERGENCE_STEM = "convergence_v2_K30"

# ---------------------------------------------------------------------------
# Panel (a): progressive module ablation, K=30, 1000 test samples.
# (label, mean WSR, std, gain over the previous bar or None)
# ---------------------------------------------------------------------------
ABLATION_BARS = [
    ("Base\nUnfolding", 111.84, 16.70, None),
    ("+ RZF Init &\nDeep Sup.\n(Arm 1)", 125.94, 16.19, 14.10),
    ("+ Closed-Form\n$(u,w)$ & Grad\n(Arm 2)", 142.38, 18.52, 16.44),
    ("$4\\times4$ Subproblem\n(SKA-DU)", 185.08, 24.30, 42.70),
]
# Sequential blue ladder for "how much of our design is switched on", capped by
# the reserved vermillion that means SKA-DU everywhere else in the paper.
ABLATION_COLORS = ["#CFE0EE", "#8FB8D8", "#4E86B8", get_style("SKA_DU")["color"]]

# Horizontal reference levels drawn behind the bars.  The two levels are only
# 0.77 bps/Hz apart, so the WMMSE line is drawn heavier to stay visible under
# the DeepFP-CF dashes.
REFERENCE_LINES = [
    ("WMMSE (5 iters): 177.63", 177.63, "WMMSE", 1.6),
    ("DeepFP-CF: 176.86", 176.86, "DEEPFP_CF", 0.9),
]

# ---------------------------------------------------------------------------
# Panel (b): per-user unweighted rate by channel-strength quintile.
# q=0 is the strongest channel (lowest priority weight); q=4 is the weakest
# cell-edge user (highest priority weight).
# ---------------------------------------------------------------------------
QUINTILE_LABELS = [
    "Strongest\n($q=0$)", "$q=1$", "$q=2$", "$q=3$", "Edge\n($q=4$)",
]
QUINTILE_SERIES = [
    ("WMMSE (100 iters)", [4.611, 5.670, 6.833, 7.173, 7.507],
     get_style("WMMSE_100")),
    ("SKA-DU (Ours)", [4.226, 4.971, 5.444, 5.768, 6.600],
     get_style("SKA_DU")),
    ("WMMSE (5 iters)", [4.014, 5.071, 5.545, 5.573, 6.133],
     get_style("WMMSE")),
    ("Arm 2 (MLP Head)", [2.219, 3.781, 4.311, 4.481, 5.050],
     {"color": "#4E86B8", "marker": "s", "linestyle": "-"}),
    ("Base Unfolding", [1.492, 3.290, 3.810, 3.681, 3.722],
     {"color": "#8FB8D8", "marker": "P", "linestyle": "-."}),
]

# Attainment of the converged WMMSE@100 rate at the annotator-relevant points.
# (series label, quintile index, text, xytext, ha, va)
QUINTILE_NOTES = [
    ("SKA-DU (Ours)", 0, "91.7%", (6, -11), "left", "top"),
    ("SKA-DU (Ours)", 4, "87.9%", (-4, 6), "right", "bottom"),
    ("Arm 2 (MLP Head)", 0, "48.1%", (0, 11), "center", "bottom"),
    ("Base Unfolding", 0, "32.4%", (0, -7), "center", "top"),
]

# ---------------------------------------------------------------------------
# Convergence: val_wsr versus step, K=30.
# Primary logs live in runs/convergence_k30/*/run_1/M50_K30/train_log.csv
# (all four models trained to 6,000 steps under the unified LR schedule),
# with fallback to the original per-experiment run directories.
# ---------------------------------------------------------------------------
CONVERGENCE_LOGS = [
    ("SKA-DU (Proposed: MMSE-UW + Subproblem-V)",
     PROJECT_ROOT / "runs" / "convergence_k30" / "ska_du" / "run_1" / "M50_K30" / "train_log.csv",
     PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1" / "M50_K30" / "train_log.csv",
     get_style("SKA_DU")),
    ("DeepFP-CF",
     PROJECT_ROOT / "runs" / "convergence_k30" / "deepfp_cf" / "run_1" / "M50_K30" / "train_log.csv",
     PROJECT_ROOT / "runs" / "deepfp_cf" / "run_1" / "M50_K30" / "train_log.csv",
     get_style("DEEPFP_CF")),
    ("Arm 2 (MMSE-UW + MLP-V)",
     PROJECT_ROOT / "runs" / "convergence_k30" / "arm2" / "run_1" / "M50_K30" / "train_log.csv",
     PROJECT_ROOT / "runs" / "upgrade" / "arm2" / "run_1" / "M50_K30" / "train_log.csv",
     {"color": "#4E86B8", "marker": "D", "linestyle": "-"}),
    ("Arm 1 (Direct-UW + MLP-V)",
     PROJECT_ROOT / "runs" / "convergence_k30" / "arm1" / "run_1" / "M50_K30" / "train_log.csv",
     PROJECT_ROOT / "runs" / "upgrade" / "arm1" / "run_1" / "M50_K30" / "train_log.csv",
     {"color": "#8FB8D8", "marker": "P", "linestyle": "-."}),
]
MAX_STEP = 6000
CONVERGENCE_EMA_ALPHA = 0.45
CONVERGENCE_GRID_STEP = 20.0
CONVERGENCE_MARKER_EVERY_STEPS = 600


def _pchip_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Shape-preserving monotone cubic Hermite interpolation (Fritsch-Carlson)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if len(x) < 3:
        return np.interp(x_new, x, y)

    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros_like(y)

    same_sign = (delta[:-1] * delta[1:]) > 0.0
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    d_interior = np.zeros(len(y) - 2, dtype=float)
    d_interior[same_sign] = (w1[same_sign] + w2[same_sign]) / (
        w1[same_sign] / delta[:-1][same_sign] + w2[same_sign] / delta[1:][same_sign]
    )
    d[1:-1] = d_interior

    def _endpoint_slope(h0: float, h1: float, del0: float, del1: float) -> float:
        d_end = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1)
        if np.sign(d_end) != np.sign(del0):
            return 0.0
        if (np.sign(del0) != np.sign(del1)) and (abs(d_end) > abs(3.0 * del0)):
            return 3.0 * del0
        return float(d_end)

    d[0] = _endpoint_slope(h[0], h[1], delta[0], delta[1])
    d[-1] = _endpoint_slope(h[-1], h[-2], delta[-1], delta[-2])

    idx = np.clip(np.searchsorted(x, x_new, side="right") - 1, 0, len(x) - 2)
    t = (x_new - x[idx]) / h[idx]
    h00 = (1.0 + 2.0 * t) * (1.0 - t) ** 2
    h10 = t * (1.0 - t) ** 2
    h01 = t ** 2 * (3.0 - 2.0 * t)
    h11 = t ** 2 * (t - 1.0)
    return (
        h00 * y[idx]
        + h10 * h[idx] * d[idx]
        + h01 * y[idx + 1]
        + h11 * h[idx] * d[idx + 1]
    )


def draw_module_ablation(ax) -> None:
    """Draw panel (a): progressive module ablation bars with gain labels."""
    x = np.arange(len(ABLATION_BARS))
    means = np.array([bar[1] for bar in ABLATION_BARS])
    stds = np.array([bar[2] for bar in ABLATION_BARS])

    ax.bar(
        x, means, yerr=stds, width=0.62,
        color=ABLATION_COLORS, edgecolor="black", linewidth=0.6,
        error_kw=dict(ecolor="0.25", lw=0.8, capthick=0.8, capsize=2.5),
        zorder=3,
    )

    for ref_label, ref_y, style_key, ref_lw in REFERENCE_LINES:
        style = get_style(style_key)
        ax.axhline(
            ref_y, color=style["color"], linestyle=style["linestyle"],
            linewidth=ref_lw, zorder=2, label=ref_label,
        )

    for xi, mean, std, gain in zip(x, means, stds, (bar[3] for bar in ABLATION_BARS)):
        text = f"{mean:.2f}"
        if gain is not None:
            text += f"\n($\\Delta$ +{gain:.2f})"
        ax.annotate(
            text, (xi, mean + std), xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=6.4, linespacing=1.0, zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([bar[0] for bar in ABLATION_BARS], fontsize=6.2)
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.set_ylim(0.0, 236.0)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.35)
    ax.legend(loc="upper left", fontsize=5.8, framealpha=0.95, edgecolor="black")
    ax.set_title("(a) Module ablation ($K=30$, 1000 samples)", loc="left", fontsize=8.2)


def draw_quintiles(ax) -> None:
    """Draw panel (b): per-user rate across channel-strength quintiles."""
    q = np.arange(len(QUINTILE_LABELS))

    for label, values, style in QUINTILE_SERIES:
        is_ours = label.startswith("SKA-DU")
        ax.plot(
            q, values, label=label,
            color=style["color"], marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.0 if is_ours else 1.4,
            markersize=5.0 if is_ours else 4.0,
            markeredgecolor="white", markeredgewidth=0.4,
            zorder=5 if is_ours else 3,
        )

    for series_label, quintile, text, xytext, ha, va in QUINTILE_NOTES:
        values = next(v for label, v, _ in QUINTILE_SERIES if label == series_label)
        ax.annotate(
            text, (quintile, values[quintile]), xytext=xytext,
            textcoords="offset points", fontsize=5.8, ha=ha, va=va,
            color="0.25", zorder=6,
        )

    ax.set_xticks(q)
    ax.set_xticklabels(QUINTILE_LABELS, fontsize=6.8)
    ax.set_xlabel("Channel-Strength Quintile")
    ax.set_ylabel("Per-User Rate (bps/Hz)")
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(0.8, 8.1)
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    ax.legend(loc="upper left", fontsize=5.8, framealpha=0.95, edgecolor="black")
    ax.set_title("(b) Per-user rate by channel quintile ($K=30$)", loc="left", fontsize=8.2)


def plot_convergence() -> None:
    """Plot smooth val_wsr versus step for the four K=30 training runs."""
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)

    markevery_stride = max(1, int(round(CONVERGENCE_MARKER_EVERY_STEPS / CONVERGENCE_GRID_STEP)))

    for label, primary_path, fallback_path, style in CONVERGENCE_LOGS:
        path = primary_path if primary_path.exists() else fallback_path
        if not path.exists():
            print(f"[Skip] training log not found: {primary_path} (fallback {fallback_path})")
            continue
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        sub = (
            df.loc[df["step"] <= MAX_STEP, ["step", "val_wsr"]]
            .dropna()
            .drop_duplicates(subset=["step"], keep="last")
            .sort_values("step")
            .reset_index(drop=True)
        )
        if sub.empty:
            print(f"[Skip] no val_wsr rows up to step {MAX_STEP}: {path}")
            continue

        x = sub["step"].to_numpy(dtype=float)
        y_raw = sub["val_wsr"].to_numpy(dtype=float)
        # EMA smoothing preserves the exact step=1 initial point while removing
        # the sharp polyline elbow at step=200 and mini-batch jitter on the plateau.
        y_smooth = pd.Series(y_raw).ewm(alpha=CONVERGENCE_EMA_ALPHA, adjust=False).mean().to_numpy()

        last_step = float(x[-1])
        x_grid = np.concatenate(
            [[x[0]], np.arange(CONVERGENCE_GRID_STEP, last_step + 1e-6, CONVERGENCE_GRID_STEP)]
        )
        y_grid = _pchip_interpolate(x, y_smooth, x_grid)

        is_ours = label.startswith("SKA-DU (Proposed")
        ax.plot(
            x_grid, y_grid, label=label,
            color=style["color"], marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.1 if is_ours else 1.6,
            markersize=4.8 if is_ours else 4.3,
            markevery=markevery_stride,
            markeredgecolor="white", markeredgewidth=0.5,
            zorder=5 if is_ours else 3,
        )

    ax.set_xlim(0.0, MAX_STEP)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Weighted Sum Rate (bps/Hz)")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95, edgecolor="black")

    save_fig(fig, OUT_DIR, CONVERGENCE_STEM)


def main() -> None:
    """Render the combined, standalone and convergence figures."""
    apply_ieee_style()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=300)
    draw_module_ablation(axes[0])
    draw_quintiles(axes[1])
    save_fig(fig, OUT_DIR, COMBINED_STEM)

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=300)
    draw_module_ablation(ax)
    save_fig(fig, OUT_DIR, ABLATION_STEM)

    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=300)
    draw_quintiles(ax)
    save_fig(fig, OUT_DIR, QUINTILE_STEM)

    plot_convergence()


if __name__ == "__main__":
    main()
