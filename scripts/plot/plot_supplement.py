"""IEEE vector figures from the verified 1,000-realization tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from cf_mimo.viz import apply_ieee_style, get_style


STYLES = {
    "WMMSE": get_style("WMMSE_100"), "G-R-WMMSE": get_style("G_R_WMMSE"),
    "deepfp": get_style("DEEPFP_CF"),
    "deepfp_large": dict(color="#213D59", marker="x", linestyle=":", label="DeepFP-CF-Large"),
    "direct": dict(color="#8756A4", marker="D", linestyle="--", label="GNN-Direct"),
    "residual": dict(color="#C44E89", marker=">", linestyle="-.", label="RZF + GNN-Res"),
    "mrt": get_style("MRT"),
    "rzf": dict(color="#805434", marker="h", linestyle="-.", label=r"Fast RZF ($V^{(0)}$)"),
    "ska": get_style("SKA_DU"),
}


def draw(ax, x, y, key, label=None):
    st = STYLES[key]
    ours = key == "ska"
    # Preserve both DeepFP markers when their means are nearly identical.
    size = {"ska": 5.4, "deepfp": 6.0, "deepfp_large": 3.6, "rzf": 4.0}.get(key, 4.8)
    ax.plot(x, y, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
            linewidth={"ska": 1.8, "deepfp": 1.65, "deepfp_large": 1.0}.get(key, 1.25),
            label=label or st["label"],
            markerfacecolor=st["color"] if ours else "white", markeredgewidth=1.05,
            markersize=size, zorder=6 if ours else 3)


def save(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (stem + ".pdf"), bbox_inches="tight", pad_inches=.035)
    fig.savefig(folder / (stem + ".png"), bbox_inches="tight", pad_inches=.035, dpi=300)
    plt.close(fig)


def wsr_plot(data, folder):
    fig, ax = plt.subplots(figsize=(5.15, 3.35))
    for key in STYLES:
        group = data[data.method == key].sort_values("K")
        if group.K.tolist() != [10, 20, 30, 40, 50]:
            raise ValueError(key)
        draw(ax, group.K, group.mean_wsr, key)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlim(8.7, 51.3)
    ax.set_ylim(10 * (data.mean_wsr.min() // 10) - 5, 240)
    ax.set_xlabel(r"Number of Users ($K$)")
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, frameon=False,
              fontsize=8, columnspacing=1.1, handletextpad=.45, handlelength=2.5)
    save(fig, folder, "compare_wsr")


def tradeoff(data, folder):
    fig, ax = plt.subplots(figsize=(7.05, 3.65))
    for key in ("WMMSE", "G-R-WMMSE"):
        group = data[data.method == key].sort_values("budget")
        draw(ax, group.cpu_mean_ms, group.mean_wsr, key, key + " (1–100 iters)")
        for t in group.itertuples():
            if t.budget not in (1, 5, 10, 100):
                continue
            off = (0, 6) if key == "WMMSE" else (0, -11)
            ax.annotate(str(t.budget), (t.cpu_mean_ms, t.mean_wsr), xytext=off,
                        textcoords="offset points", ha="center", color=STYLES[key]["color"],
                        fontsize=7.7)
    annotations = {"direct": ("GNN-Direct", -14, -13), "residual": ("RZF + GNN-Res", -14, 12),
                   "mrt": ("MRT", 14, 10), "rzf": ("Fast RZF", 16, -5)}
    for key in ("deepfp", "deepfp_large", "direct", "residual", "mrt", "rzf"):
        t = data[data.method == key].iloc[0]
        draw(ax, [t.cpu_mean_ms], [t.mean_wsr], key)
        if key in annotations:
            label, dx, dy = annotations[key]
            ax.annotate(label, (t.cpu_mean_ms, t.mean_wsr), xytext=(dx, dy),
                        textcoords="offset points", ha="left" if dx > 0 else "right",
                        va="center", color="#333333", fontsize=7.5,
                        arrowprops=dict(arrowstyle="-", lw=.65, color=STYLES[key]["color"],
                                        shrinkA=1.5, shrinkB=3))
    depths = data[data.method.isin(["L1", "L2", "ska", "L6"])].sort_values("layers_or_iters")
    draw(ax, depths.cpu_mean_ms, depths.mean_wsr, "ska", "SKA-DU (1–6 layers)")
    for row, (dx, dy) in zip(depths.itertuples(), [(-9, 7), (-9, 8), (-5, 10), (9, 7)]):
        ax.annotate(f"$L={row.layers_or_iters}$", (row.cpu_mean_ms, row.mean_wsr),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8, ha="center",
                    color="#A34000", zorder=8)
    ax.set_xscale("log")
    ax.set_xlim(data.cpu_mean_ms.min() / 1.5, data.cpu_mean_ms.max() * 1.6)
    ax.set_xticks([.3, 1, 3, 10, 30, 100, 300, 1000])
    ax.set_ylim(10 * (data.mean_wsr.min() // 10) - 10, 235)
    ax.set_xlabel("CPU Single-Thread Latency (ms/sample)")
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.grid(True, which="minor", linestyle=":", linewidth=.35, alpha=.27)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3, frameon=False,
              fontsize=8.3, columnspacing=1.6, handletextpad=.5, handlelength=2.6)
    save(fig, folder, "pareto_wsr_latency_K30_v14_cpu20")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plots", type=Path, required=True)
    args = parser.parse_args()
    apply_ieee_style()
    wsr_plot(pd.read_csv(args.data / "compare_wsr.csv"), args.plots)
    tradeoff(pd.read_csv(args.data / "pareto.csv"), args.plots)
