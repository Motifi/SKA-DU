"""Publication plots with vector text. All source data are saved CSV files."""
import argparse
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from cf_mimo.evaluation.step3 import OUT, S2, LEVELS, read, C

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.labelsize":10,
                     "axes.spines.right":False, "axes.spines.top":False, "axes.axisbelow":True,
                     "axes.grid":True, "grid.alpha":.25, "grid.linewidth":.6, "axes.linewidth":.75,
                     "legend.frameon":False, "legend.fontsize":8.5, "pdf.fonttype":42,
                     "lines.linewidth":1.6, "lines.markersize":5.5, "savefig.pad_inches":.05})
colors = ["#1254a1", "#c14b17", "#078173", "#7342a5", "#a37700", "#b23b71", "#44505c", "#1684b7"]
markers = ["o", "s", "^", "D", "v", "P", "X", "<"]


def save(fig, name):
    folder = OUT/"figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        path = folder/f"{name}.{ext}"
        if path.exists():
            continue
        buf = io.BytesIO()
        fig.savefig(buf, dpi=300, format=ext, bbox_inches="tight")
        with path.open("xb") as f:
            f.write(buf.getvalue())
    plt.close(fig)


def line(ax, x, y, i, label):
    ax.plot(x, y, color=colors[i], marker=markers[i], label=label, linestyle="-" if i<2 else "--",
            markeredgewidth=.9, markerfacecolor=colors[i] if i<2 else "white", zorder=10-i)


def load_plot():
    a = read(OUT/"3a/summary.csv").pivot(index="K", columns="key", values="mean_wsr")
    b = read(S2/"fig3/summary.csv").pivot(index="K", columns="key", values="mean_wsr")
    fig, ax = plt.subplots(figsize=(5.9, 3.8))
    for i, (v, name) in enumerate([(b["SKA-DGU"], "SKA-DU, L=10"), (b.GR100, "G-R-WMMSE-100"),
                                  (a.pmmse_weighted, "P-MMSE, weighted"), (a.pmmse_equal, "P-MMSE, equal"),
                                  (a.rzf_weighted, "Masked RZF, weighted"), (a.rzf_equal, "Masked RZF, equal")]):
        line(ax, a.index, v, i, name)
    ax.set(xlabel="Number of users K", ylabel="Mean WSR (bit/s/Hz)", xticks=a.index)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.01), columnspacing=1.2)
    save(fig, "3a_load")


def error_plot():
    frame = pd.concat([read(OUT/f"3b/{arm}.csv") for arm in ("zero", "ft")])
    y = frame.pivot(index="scenario", columns="key", values="mean_wsr").loc[[f"nmse{d}" for d in LEVELS]]
    fig, ax = plt.subplots(figsize=(6.35, 3.8))
    x = np.arange(len(y))
    for i, (key, name) in enumerate([("ska30", "SKA-DU"), ("ft", "SKA-DU, fine-tuned"),
                    ("gr100", "G-R-WMMSE-100"), ("wmmse5", "WMMSE-5"), ("deepfp", "DeepFP"),
                    ("gat", "Bipartite-GAT"), ("pmmse", "P-MMSE")]):
        line(ax, x, y[key], i, name)
    ax.set_xticks(x, ["Perfect", "−25", "−20", "−15", "−10", "−5"])
    ax.set(xlabel="Nominal estimation NMSE (dB)", ylabel="True-channel WSR (bit/s/Hz)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01), columnspacing=1.)
    save(fig, "3b_estimation")


def large_plot():
    data = pd.concat([read(OUT/f"3c/{arm}.csv") for arm in ("large", "matched")]).set_index("key")
    timing = read(OUT/"timing/summary.csv")
    lat = timing[(timing.K==60)&(timing.batch==1)&~timing.compiled].pivot(
        index="key", columns="device", values="mean_ms")
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.9))
    for i, keys in enumerate([["l4_sparse","ska30","ska50"], ["l4_dense","ska30_dense","ska50_dense"]]):
        for j, (ax, ys) in enumerate(zip(axes, (data.mean_wsr, lat.cpu, lat.cuda))):
            x = np.arange(3)+(i-.5)*.36
            ax.bar(x, ys[keys], width=.34, color=colors[i], label=f"C={C if not i else 100}")
            for offset, val in zip(x, ys[keys]):
                short = j==1 and val<35
                ax.text(offset, val+4 if short else val*.5, f"{val:.1f}", fontsize=8.5,
                        ha="center", va="bottom" if short else "center", rotation=90,
                        color=colors[i] if short else "white", fontweight="semibold")
            ax.set_xticks(np.arange(3), ["L=4\nK=60", "L=10\nK=30", "L=10\nK=50"])
            ax.grid(False, axis="x")
            ax.set_ylabel(["WSR (bit/s/Hz)", "CPU latency (ms)", "GPU latency (ms)"][j])
            ax.set_ylim(0, ys.max()*1.13 if not j else max(ys[keys].max()*1.18, ax.get_ylim()[1]))
    axes[1].legend(ncol=2, loc="lower center", bbox_to_anchor=(.5,1.02))
    fig.tight_layout(w_pad=1.1)
    save(fig, "3c_scale")


def cluster_plot():
    df = read(OUT/"3c/slow.csv")
    base = df.pivot(index="key", columns="scenario", values="mean_instant")
    keys = ["ska30", "wmmse100", "gr100", "deepfp", "gat", "pmmse"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, (sc, name) in enumerate([("beta", "S"), ("beta_both", "S and α"),
                                   ("geometry", "S, fixed"), ("geometry_both", "S and α, fixed")]):
        y = 100*((base[sc]/base.instant).loc[keys]-1)
        ax.bar(np.arange(len(keys))+.2*(i-1.5), y, width=.19, color=colors[i], label=name)
    ax.axhline(0, color="#313b45", linewidth=.7)
    ax.set_xticks(range(len(keys)), ["SKA-DU", "WMMSE", "G-R-WMMSE", "DeepFP", "GAT", "P-MMSE"])
    ax.set_ylabel("WSR change at original α (%)")
    ax.grid(False, axis="x")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01))
    save(fig, "3c_clusters")


def throughput_plot():
    df = read(OUT/"timing/summary.csv")
    data = df[(df.K==30)&(df.device=="cuda")&~df.compiled].pivot(index="batch", columns="key", values="ms_rb")
    fig, ax = plt.subplots(figsize=(6.3, 3.65))
    for i, (key, name) in enumerate([("ska30", "SKA-DU, L=10"), ("L4", "SKA-DU, L=4"),
                ("L5", "SKA-DU, L=5"), ("deepfp", "DeepFP"), ("deepfp_large", "DeepFP-Large"),
                ("gat", "Bipartite-GAT"), ("gr100", "G-R-WMMSE-100"), ("pmmse", "P-MMSE")]):
        line(ax, np.arange(4), data[key], i, name)
    ax.set_xticks(np.arange(4), data.index)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set(xlabel="Parallel resource blocks per batch", ylabel="GPU time per RB (ms, log scale)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01), columnspacing=1.)
    save(fig, "3d_batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    early = parser.parse_args().early
    load_plot()
    error_plot()
    if not early:
        large_plot()
        cluster_plot()
        throughput_plot()
