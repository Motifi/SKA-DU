# -*- coding: utf-8 -*-
"""Rebuild the two CSI-removal robustness figures from the archived sweep CSVs.

The published ``robustness_random.png`` / ``robustness_targeted.png`` could not
be tied to a data file: the archived ``*_sweep.csv`` files carry a 2026/03
timestamp while the figures are from 2026/08, and the numbers were only shown
to be self-consistent.  Rendering the figures straight from the CSVs removes
the question entirely.  NEW files are written; the originals are left in place
for audit comparison.

Normalisation: every series is divided by the ``RZF_perfectCSI`` value of the
same row and multiplied by 100, which is the "average WSR of perfect-CSI RZF is
the 100 % reference" convention the captions state.  That is also why the
RZF (Perfect CSI) curve is flat at 100.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cf_mimo.viz import apply_ieee_style, normalize_algorithm_name

SERIES = [
    ("RZF",            dict(color="#8c564b", ls="--", marker="+", ms=8, lw=2.2,
                            label="RZF")),
    ("ADAPTIVE_UNFOLDING", dict(color="#CC79A7", ls="--", marker="o", ms=7, lw=2.6,
                            label="Sparse unfolding")),
    ("SKA_DU", dict(color="#D55E00", ls="-", marker="o", ms=7, lw=2.6,
                    label="SKA-DU")),
    ("RZF_perfectCSI", dict(color="0.45", ls=":", marker=None, lw=2.6,
                            label="RZF (Perfect CSI)")),
]


def read_sweep(path: Path, drop_full: bool = False):
    """Read a sweep CSV and return (drop-ratio column name, x percent, series).

    ``drop_full`` drops the x = 100 % point.  It is set for the RANDOM
    interference-link figure only: at 100 % removal every non-serving link is
    zeroed, so the association rebuilt from the corrupted CSI is determined
    entirely by the untouched serving links and coincides with the perfect-CSI
    association.  The per-AP RZF baseline only uses an AP's own associated UEs'
    channels, so it is unaffected and its normalized value returns to exactly
    100 %.  That point is therefore a property of the association-
    reconstruction rule at the limit rather than an operating condition
    comparable with the rest of the curve.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # Normalize exact names, keeping adaptive history distinct from SKA-DU.
    for i, row in enumerate(rows):
        names = [normalize_algorithm_name(name) for name in row]
        if len(set(names)) != len(names):
            raise ValueError("Conflicting algorithm columns in CSI sweep")
        rows[i] = dict(zip(names, row.values()))
    if drop_full:
        rows = [r for r in rows if float(r[[k for k in r if "drop_ratio" in k][0]]) < 1.0]
    key = [k for k in rows[0] if "drop_ratio" in k][0]
    x = [float(r[key]) * 100.0 for r in rows]          # ratio -> percent
    ref = [float(r["RZF_perfectCSI"]) for r in rows]
    series = {name: [100.0 * float(r[name]) / rf for r, rf in zip(rows, ref)]
              for name, _ in SERIES if name in rows[0]}
    return key, x, series


def plot(csv_path: Path, xlabel: str, out_base: Path, title_note: str,
         drop_full: bool = False) -> None:
    """Render one CSI-removal figure and print its per-x curve values."""
    key, x, series = read_sweep(csv_path, drop_full=drop_full)
    apply_ieee_style()
    # Sized for its final placement: a single-column figure at width=\linewidth
    # (~3.45 in).  Rendering larger and letting LaTeX shrink it would change the
    # effective font size and make this figure look unlike its neighbours.
    fig, ax = plt.subplots(figsize=(4.40, 3.18))
    for name, style in SERIES:
        if name in series:
            ax.plot(x, series[name], **style)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Performance Percentage (%)")
    ax.legend(loc="lower left", framealpha=0.95, handlelength=1.6,
              borderpad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out_base.with_suffix(ext), dpi=300)
        print(f"wrote {out_base.with_suffix(ext)}")

    print(f"\n  data source: {csv_path}  (column '{key}')")
    print(f"  {'x(%)':>6} " + " ".join(f"{n:>12}" for n, _ in SERIES if n in series))
    for i, xv in enumerate(x):
        print(f"  {xv:6.1f} " + " ".join(f"{series[n][i]:12.2f}" for n, _ in SERIES))
    for name in ("SKA_DU", "ADAPTIVE_UNFOLDING"):
        if name in series:
            print(f"  {title_note}: {name} {series[name][0]:.1f} -> "
                  f"{series[name][-1]:.1f}  (relative loss "
                  f"{100*(1-series[name][-1]/series[name][0]):.2f}%)")
    best = [max((series[n][i], n) for n, _ in SERIES if n in series and n != "RZF_perfectCSI")[1]
            for i in range(len(x))]
    print(f"  highest mean-normalised WSR per x: {best}")


def main() -> None:
    """Parse the CLI arguments and render both CSI-removal figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-csv", type=str,
                    default="compare/results/imperfect_csi_random_sweep.csv")
    ap.add_argument("--targeted-csv", type=str,
                    default="compare/results/imperfect_csi_targeted_sweep.csv")
    ap.add_argument("--out-dir", type=str, default="plots")
    args = ap.parse_args()
    out = Path(args.out_dir)

    print("=== random interference-link CSI drop ===")
    plot(Path(args.random_csv),
         "Percentage of Randomly Dropped Interference CSI (%)",
         out / "csi_removal_random_protocol",
         "random drop",
         drop_full=True)
    print("\n=== weakest complete-CSI coefficient removal ===")
    plot(Path(args.targeted_csv),
         "Percentage of Weakest Complete CSI Dropped (%)",
         out / "csi_removal_targeted_protocol",
         "targeted removal")


if __name__ == "__main__":
    main()
