# -*- coding: utf-8 -*-
"""P1 figure: physics edge-selection rule versus an equal-edge random control.

Reads the per-sample CSV produced by ``scripts/evaluate/p1_analyze.py`` and
renders

  (a) per-topology mean WSR for all four arms, and
  (b) the paired per-topology difference (physics - random), with the
      topology-grouped bootstrap 95 % interval.

Statistics: average training seeds per sample and aggregate fading WITHIN a
topology first; the independent unit is the TOPOLOGY. Boxes show the spread of
per-topology means, and the paired bootstrap resamples topologies.

The title states what was compared, never which side "won" -- the figure must
be readable whether or not the physics rule turns out to be better.

Usage:
  python scripts/plot/plot_p1_edge_selection.py --csv <p1_per_sample_K30.csv> \
      --out-dir plots --stem edge_selection_ablation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cf_mimo.viz import apply_ieee_style

ARMS = ["serving", "random", "physics", "dense"]
PRETTY = {
    "serving": "Serving only",
    "random":  "Random, equal edges",
    "physics": "Physics rule",
    "dense":   "Dense",
}
COLORS = {"serving": "0.55", "random": "C1", "physics": "C0", "dense": "C3"}


def cols_for(df, arm, seeds) -> list[str]:
    """Return the per-seed column names for ``arm`` that exist in ``df``."""
    return [f"{arm}_s{s}" for s in seeds if f"{arm}_s{s}" in df.columns]


def main() -> int:
    """Render the P1 edge-selection figure and print the paired statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="plots")
    ap.add_argument("--stem", type=str, default="edge_selection_ablation")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    topo = df["topology_idx"].to_numpy()
    ids = np.unique(topo)

    present, per_topo = [], {}
    for arm in ARMS:
        cs = cols_for(df, arm, args.seeds)
        if not cs:
            continue
        present.append(arm)
        # Average over training seeds per sample, then aggregate fading WITHIN
        # topology -- both steps before any comparison.
        sample_mean = df[cs].to_numpy().mean(axis=1)
        per_topo[arm] = np.array([sample_mean[topo == t].mean() for t in ids])

    if "physics" not in per_topo or "random" not in per_topo:
        raise SystemExit(
            f"need at least physics and random columns in {args.csv}; "
            f"found columns {list(df.columns)}"
        )

    # Draw at the final width: the paper places this in a single column
    # (~3.45 in), and an earlier side-by-side version was 8.8 in wide and got
    # shrunk to 39 %, leaving ~3.5 pt text.
    apply_ieee_style()

    fig, axes = plt.subplots(1, 2, figsize=(9.20, 2.56))

    ax = axes[0]
    data = [per_topo[a] for a in present]
    # Matplotlib >= 3.9 renamed `labels` to `tick_labels`; fall back for older.
    try:
        bp = ax.boxplot(data, tick_labels=[PRETTY[a] for a in present], widths=0.6,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="k", lw=1.0))
    except TypeError:
        bp = ax.boxplot(data, labels=[PRETTY[a] for a in present], widths=0.6,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="k", lw=1.0))
    for patch, a in zip(bp["boxes"], present):
        patch.set_facecolor(COLORS[a])
        patch.set_alpha(0.55)
        patch.set_edgecolor("k")
        patch.set_linewidth(0.6)
    # Overlay the individual topologies so the spread is visible, not hidden.
    jitter_rng = np.random.default_rng(0)
    for i, a in enumerate(present, start=1):
        x = np.full(len(per_topo[a]), i) + jitter_rng.normal(0, 0.045, len(per_topo[a]))
        ax.plot(x, per_topo[a], ".", ms=1.8, color="k", alpha=0.35, zorder=3)
    ax.set_ylabel("per-topology mean WSR", fontsize=8)
    ax.set_title("(a) WSR by graph construction", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)

    d = per_topo["physics"] - per_topo["random"]
    rng = np.random.default_rng(12345)
    n = len(d)
    boot = d[rng.integers(0, n, size=(args.boot, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    ax = axes[1]
    ax.axvspan(lo, hi, color="C0", alpha=0.13, lw=0)
    ax.hist(d, bins=20, color="0.55", edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color="k", lw=0.9, ls="--")
    ax.axvline(d.mean(), color="C0", lw=1.3)
    ax.set_xlabel(r"per-topology WSR difference (physics $-$ random)", fontsize=8)
    ax.set_ylabel("topologies", fontsize=8)
    ax.set_title(f"(b) paired difference: mean {d.mean():+.2f}, "
                 f"95% CI [{lo:+.2f}, {hi:+.2f}]", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)

    # No figure-level suptitle: the long one that used to sit here duplicated
    # the caption, consumed width, and forced the panels to shrink.
    fig.tight_layout(pad=0.35)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"{args.stem}.{ext}"
        fig.savefig(p)
        print(f"wrote {p}")

    print(f"\nper-topology means (n={len(ids)}):")
    for a in present:
        print(f"  {a:8s} {per_topo[a].mean():9.4f}")
    print(f"\nphysics - random: mean {d.mean():+.4f} "
          f"median {np.median(d):+.4f} std {d.std(ddof=1):.4f}")
    print(f"  topology bootstrap 95% CI = [{lo:+.4f}, {hi:+.4f}]")
    print(f"  topologies favouring physics: {(d > 0).sum()}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
