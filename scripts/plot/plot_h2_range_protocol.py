# -*- coding: utf-8 -*-
"""Rebuild the channel-magnitude distribution figure from the protocol test set.

The published figure came from ``plot_pruning_week_figures.py``, which drew ONE
topology x 6 channel realizations (9000 values) and then hardcoded the
annotation "(dynamic range ~1e11, ~110 dB)".  Measured on that data the real
range is 4.97e10 = 107 dB, approximately right FOR THAT FIGURE -- but the
paper's body text generalises it to "across the considered scenarios", i.e. the
protocol test set (100 topologies x 10 fadings, 1.5M values), whose range is
9.23e14 = 149.7 dB.

This script renders the figure from the protocol test set and prints the range
it actually shows, so the caption can quote a measured number.  The original
figure is left in place.

Usage:
  python scripts/plot/plot_h2_range_protocol.py --out plots/h2_dynamic_range_protocol
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cf_mimo.evaluation import EvalConfig, build_multi_map_test_set
from cf_mimo.viz import apply_ieee_style


def main() -> None:
    """Sample the protocol test set, print its dynamic range, and draw the histogram."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="plots/h2_dynamic_range_protocol")
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--bins", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    _, H, _ = build_multi_map_test_set(cfg, 30)
    H = H.to(torch.complex64)
    h2 = (H.real ** 2 + H.imag ** 2).sum(dim=2).reshape(-1).numpy()
    h2 = h2[h2 > 0]

    lo, hi = float(h2.min()), float(h2.max())
    dyn = hi / lo
    dyn_db = 10.0 * math.log10(dyn)
    print(f"source       : protocol test set, {args.num_maps} topologies x "
          f"{args.test_size} fadings, K=30")
    print(f"values       : {h2.size}")
    print(f"log10 min/max: {math.log10(lo):.2f} / {math.log10(hi):.2f}")
    print(f"REAL dynamic range: {dyn:.3e}  =  {dyn_db:.1f} dB")

    apply_ieee_style()
    # Sized for its final placement: a single-column figure at width=\linewidth
    # (~3.45 in).  Rendering at a larger size and letting LaTeX shrink it would
    # change the effective font size.
    fig, ax = plt.subplots(figsize=(4.40, 3.00))
    ax.hist(np.log10(h2), bins=args.bins, color="#d62728", alpha=0.8,
            edgecolor="white", lw=0.25)
    ax.set_xlabel(r"$\log_{10}\|\mathbf{h}_{m,k}\|_2^2$")
    ax.set_ylabel("count")
    # The range in the annotation is COMPUTED, never hardcoded.
    ax.set_title(f"range $\\approx 10^{{{math.log10(dyn):.1f}}}$ "
                 f"($\\approx {dyn_db:.0f}$~dB)", fontsize=9)
    fig.tight_layout(pad=0.3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=300)
        print(f"wrote {out.with_suffix(ext)}")


if __name__ == "__main__":
    main()
