"""Generate the three data-dependent TCOM R2 figures and the convergence audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from cf_mimo.evaluation.final_r2 import DEPTH, OUT, ROOT
from cf_mimo.viz.tcom_r2 import axes, legend, save, setup, style

WSR = "Weighted Sum Rate (bps/Hz)"
BLUE = "G-R-WMMSE"
KEY = {"WMMSE": "wmmse", BLUE: "gr", "deepfp_large": "large", **{k: "ska" for k in DEPTH}}


def bottom(fig, curves, cols=2):
    # Matplotlib fills the legend by column. Arrange paired methods by row.
    ordered = [h for i in range(cols) for h in curves[i::cols]]
    return legend(fig, handles=ordered, loc="lower center", bbox_to_anchor=(.5, .022),
                  ncol=cols, borderaxespad=0, columnspacing=1.35, labelspacing=.23, borderpad=.35)


def fig3(dest):
    df = pd.read_csv(OUT / "compare_wsr.csv")
    l = json.loads((OUT / "selection.json").read_text())["L_best"]
    entries = [("WMMSE", "WMMSE (100 iters)"), (BLUE, "G-R-WMMSE (100 iters)"),
               (f"L{l}", rf"SKA-DU ($L={l}$)"), ("deepfp", "DeepFP-CF"),
               ("gat", "Bipartite-GAT"), ("rzf", r"Fast RZF ($V^{(0)}$)")]
    assert len(df) == 30 and set(df.method) == {k for k, _ in entries}
    fig, ax = plt.subplots(figsize=(4.8, 3.55))
    fig.subplots_adjust(left=.14, right=.982, bottom=.316, top=.967)
    curves = []
    labels = {"WMMSE": 237., f"L{l}": 222., BLUE: 207., "gat": 192., "deepfp": 177., "rzf": 62.}
    for key, name in entries:
        p = df[df.method == key].sort_values("K")
        assert list(p.K) == [10, 20, 30, 40, 50]
        fmt = style(KEY.get(key, key))
        curves.extend(ax.plot(p.K, p.mean_wsr, label=name, **fmt))
        y = p.mean_wsr.iloc[-1]
        ax.annotate(f"{y:.2f}", (50, y), xytext=(52.9, labels[key]), textcoords="data",
                    ha="left", va="center", color=fmt["color"], fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", lw=.58, color=fmt["color"],
                                    shrinkA=.5, shrinkB=3.2))
    axes(ax)
    ax.set(xlim=(8, 57.8), ylim=(30, 249), xticks=range(10, 51, 10),
           xlabel=r"Number of Users ($K$)", ylabel=WSR)
    ax.yaxis.set_major_locator(MultipleLocator(40))
    bottom(fig, curves)
    save(fig, dest / "compare_wsr")


def fig4(dest):
    df = pd.read_csv(OUT / "selection_points.csv")
    if (OUT / "pareto.csv").exists():
        final = pd.read_csv(OUT / "pareto.csv")
        cols = ["method", "budget", "mean_wsr", "cpu_mean_ms", "nondominated"]
        pd.testing.assert_frame_equal(df[cols], final[cols])
    gr = df[df.method == BLUE]
    assert len(gr) == 8 and gr.implementation.eq("grwmmse_parallel_vectorized").all()
    fig, ax = plt.subplots(figsize=(4.8, 3.55))
    fig.subplots_adjust(left=.14, right=.982, bottom=.361, top=.976)
    curves = []
    for k, name in [("WMMSE", "WMMSE (AP-seq., 1–100 iters)"),
                    (BLUE, "G-R-WMMSE (AP-par., 1–100 iters)"),
                    ("ska", "SKA-DU"), ("deepfp", "DeepFP-CF"),
                    ("deepfp_large", "DeepFP-CF-Large"), ("gat", "Bipartite-GAT"),
                    ("rzf", "Fast RZF"), ("mrt", "MRT")]:
        sub = df[df.method.isin(DEPTH) if k == "ska" else df.method == k].sort_values("layers_or_iters")
        kwargs = style(KEY.get(k, k))
        if len(sub) == 1:
            kwargs["ls"] = "none"
            # At the true GAT coordinate the interpolated depth line passes
            # through the diamond. Draw the isolated marker on the same plane.
            if k == "gat":
                kwargs["zorder"] = 10
        curves.extend(ax.plot(sub.cpu_mean_ms, sub.mean_wsr, label=name, **kwargs))
    ax.set_xscale("log")
    ax.set(xlim=(.21, max(2050, df.cpu_mean_ms.max()*1.38)), ylim=(43, 238),
           xlabel="CPU Single-Thread Latency (ms/sample)", ylabel=WSR)
    axes(ax)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    for key, name, offset in (("mrt", "MRT", (1, 14)), ("rzf", "Fast RZF", (25, 2))):
        r = df[df.method == key].iloc[0]
        color = "#996900" if key == "mrt" else style(key)["color"]
        ax.annotate(name, (r.cpu_mean_ms, r.mean_wsr), xytext=offset, textcoords="offset points",
                    ha="center", va="center", color=color, fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", lw=.53, color=color, shrinkA=.5, shrinkB=3.))
    offsets = {1: (-15, 3), 2: (-16, 6), 4: (-15, 9), 6: (-13, 16), 8: (5, 19), 10: (24, 10)}
    for row in df[df.method.isin(DEPTH)].itertuples():
        l = int(row.layers_or_iters)
        dx, dy = offsets[l]
        ax.annotate(rf"$L={l}$", (row.cpu_mean_ms, row.mean_wsr), xytext=(dx, dy),
                    textcoords="offset points", ha="center", va="center", color="#863907",
                    fontsize=8.5, zorder=12, arrowprops=dict(arrowstyle="-", lw=.53,
                    shrinkA=.35, shrinkB=3.3, color="#B45313"))
    bottom(fig, curves)
    save(fig, dest / "pareto_wsr_latency_K30_v14_cpu20")


def fig8(dest):
    data = pd.read_csv(OUT / "fig8/summary.csv")
    fig, aa = plt.subplots(1, 3, figsize=(9.2, 2.85), sharey=True)
    fig.subplots_adjust(left=.068, right=.988, bottom=.288, top=.885, wspace=.11)
    names = [
        ("rayleigh", "(a) Rayleigh", r"Rayleigh Scale ($\eta_{\mathrm{Ray}}$)"),
        ("rician", "(b) Rician", r"Rician $K$-Factor ($\kappa$)"),
        ("los", "(c) LoS", r"LoS Strength ($\gamma_{\mathrm{LoS}}$)"),
    ]
    curves = []
    for ax, (key, title, label) in zip(aa, names):
        d = data[data.sweep == key].sort_values("x")
        assert d.n.eq(1000).all() and np.allclose(d.gr100_pct, 100)
        axes(ax)
        for field, mode, name in (("gr100_pct", "gr", "G-R-WMMSE baseline"),
                                  ("ska_pct", "ska", r"SKA-DU ($L=4$)"),
                                  ("deepfp_pct", "deepfp", "DeepFP-CF")):
            line, = ax.plot(d.x, d[field], label=name, markevery=2 if len(d) == 19 else 1,
                            **style(mode))
            if ax is aa[0]:
                curves.append(line)
        ax.set_title(title, pad=4)
        ax.set_xlabel(label)
        if key == "los":
            ax.set(xlim=(-.16, 4.16), xticks=np.arange(0, 4.1, 1))
        else:
            ax.set(xlim=(.12, 9.88), xticks=[.5, 2, 4, 6, 8, 9.5])
    low = min(data.ska_pct.min(), data.deepfp_pct.min())
    aa[0].set_ylim(np.floor((low - 1.5)/5)*5, 101.8)
    aa[0].set_ylabel("Relative WSR (%)")
    aa[0].yaxis.set_major_locator(MultipleLocator(5))
    bottom(fig, curves, 3)
    save(fig, dest / "channel_generalization_percent")


def convergence(dest):
    fig, aa = plt.subplots(1, 2, figsize=(8.6, 3.15))
    fig.subplots_adjust(left=.084, bottom=.175, right=.985, top=.89, wspace=.22)
    frame = []
    for l in (8, 10):
        d = pd.read_csv(ROOT / f"L{l}/run_1/M50_K30/train_log.csv")
        assert len(d) == 31 and d.step.iloc[-1] == 6000
        frame.append(d.assign(L=l))
        for ax, first in zip(aa, (1, 4000)):
            f = d[d.step >= first]
            fmt = style("ska")
            if l == 8:
                fmt.update(ls="--", mfc="white", mec=fmt["color"], mew=.9, zorder=9, lw=1.35)
            ax.plot(f.step, f.val_wsr, label=rf"SKA-DU ($L={l}$)", markevery=3 if first == 1 else 1, **fmt)
    for ax, left, right, title in zip(aa, (-180, 3930), (6180, 6070),
                                      ("(a) Full training", "(b) Final 2,000 steps")):
        axes(ax)
        ax.set(xlim=(left, right), xlabel="Training Step", title=title)
        legend(ax, loc="center right")
    aa[0].set_ylabel("Validation WSR (bps/Hz)")
    pd.concat(frame, ignore_index=True).to_csv(OUT / "validation_depth.csv", index=False)
    save(fig, dest / "validation_depth_K30")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fig", nargs="+", choices=["3", "4", "8", "depth"], default=["3", "4", "8", "depth"])
    p.add_argument("--output", type=Path, default=OUT / "figures")
    args = p.parse_args()
    setup()
    for choice in args.fig:
        {"3": fig3, "4": fig4, "8": fig8, "depth": convergence}[choice](args.output)
