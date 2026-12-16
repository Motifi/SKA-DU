"""Single source of paper legends and R2 typography for the seven R3 vector figures."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, ScalarFormatter
import numpy as np
import pandas as pd

from cf_mimo.evaluation.final_r3 import OUT, LABEL, MAIN, TRANSFER, save as write_table
from cf_mimo.viz.tcom_r2 import axes, legend, save, setup, style

WSR = "Weighted Sum Rate (bps/Hz)"
DEST = OUT / "figures"
STYLE = dict(WMMSE100="wmmse", WMMSE5="wmmse", GR100="gr", L10="ska",
             gat="gat", deepfp="deepfp", fixed="ska", ska="ska")


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def paper_label(name):
    """Rename the legend entry only, preserving algorithm names in the CSVs."""
    return name.replace("SKA-DU", "SKA-DGU", 1)


def box(ax, handles, cols=2, **kwargs):
    return legend(ax, handles=handles, ncol=cols, columnspacing=1.05, labelspacing=.27,
                  borderpad=.38, borderaxespad=0, **kwargs)


def bottom(fig, handles, cols=2, y=.02):
    box(fig, handles, cols, loc="lower center", bbox_to_anchor=(.5, y))


def fig3():
    df = read("compare_wsr")
    assert len(df) == 25
    fig, ax = plt.subplots(figsize=(4.8, 3.55))
    fig.subplots_adjust(left=.139, right=.985, bottom=.304, top=.967)
    axes(ax)
    ax.set(xlim=(8, 57.5), ylim=(105, 238), xticks=range(10, 51, 10),
           xlabel=r"Number of Users ($K$)", ylabel=WSR)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    curves, values = [], {}
    for key in MAIN:
        name = LABEL[key]
        d = df[df.algorithm == name].sort_values("K")
        assert list(d.K) == [10, 20, 30, 40, 50]
        values[key] = d
        curves.extend(ax.plot(d.K, d.mean_wsr, label=paper_label(name), **style(STYLE[key])))
    # Preserve endpoint ranks. The text, never the observations, is separated.
    rank = sorted(MAIN, key=lambda key: values[key].mean_wsr.iloc[-1], reverse=True)
    for key, level in zip(rank, (232., 221., 210., 198., 187.)):
        y = values[key].mean_wsr.iloc[-1]
        color = style(STYLE[key])["color"]
        ax.annotate(f"{y:.2f}", xy=(50, y), xytext=(52.25, level), color=color,
                    ha="left", va="center", fontsize=8.5, zorder=14,
                    bbox=dict(boxstyle="square,pad=.025", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", color=color, lw=.55, shrinkA=.1, shrinkB=2.9))
    # Magnify only the two close competitors. Independent ticks keep the inset
    # quantitative without an arrow or guide line across the other series.
    zoom = ax.inset_axes([.449, .133, .488, .365], zorder=19)
    axes(zoom)
    zoom.set(xlim=(28.5, 51.5), ylim=(200.5, 221), xticks=[30, 40, 50], yticks=[204, 211, 218])
    zoom.tick_params(labelsize=8.5, length=2.5, pad=1.8)
    for key in ("GR100", "L10"):
        d = values[key].iloc[2:]
        fmt = style(STYLE[key])
        fmt.update(ms=3.5, lw=1.1 if key == "GR100" else 1.35, mew=.7 if key == "GR100" else .5)
        zoom.plot(d.K, d.mean_wsr, **fmt)
    bottom(fig, [curves[i] for i in (0, 2, 1, 3, 4)])
    save(fig, DEST / "compare_wsr")


def fig4():
    df = read("pareto")
    assert len(df) == 24
    fig, ax = plt.subplots(figsize=(4.8, 3.55))
    fig.subplots_adjust(left=.139, right=.959, bottom=.31, top=.97)
    ax.set_xscale("log")
    ax.set(xlim=(4, 2000), ylim=(100, 226),
           xlabel="CPU Single-Thread Latency (ms/sample)", ylabel=WSR)
    ax.set_xticks([5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    axes(ax)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    curves = []
    for key, name, prefix in (
            ("wmmse", "WMMSE (AP-seq., 1–100 iters)", "WMMSE ("),
            ("gr", "G-R-WMMSE (AP-par., 1–100 iters)", "G-R-WMMSE ("),
            ("ska", "SKA-DGU", "SKA-DU ("),
            ("deepfp", "DeepFP", "DeepFP"), ("gat", "Bipartite-GAT", "Bipartite-GAT")):
        d = df[df.algorithm.str.startswith(prefix)].sort_values("layers_or_iters")
        fmt = style(key)
        if key in ("wmmse", "gr"):
            assert d.budget.tolist() == [1, 2, 3, 5, 10, 20, 50, 100]
        if key == "gr":
            assert d.implementation.eq("grwmmse_parallel_vectorized").all()
        if key in ("deepfp", "gat"):
            assert len(d) == 1
            fmt.update(ls="none", zorder=11)
        curves.extend(ax.plot(d.cpu_mean_ms, d.mean_wsr, label=name, **fmt))
        if key == "ska":
            offsets = {1: (12, -10), 2: (-15, 8), 4: (-18, 9), 6: (-16, 14),
                       8: (-2, 18), 10: (23, 10)}
            assert d.layers_or_iters.tolist() == list(offsets)
            for r in d.itertuples():
                n = int(r.layers_or_iters)
                ax.annotate(rf"$L={n}$", (r.cpu_mean_ms, r.mean_wsr), xytext=offsets[n],
                            textcoords="offset points", color="#863907", fontsize=8.5,
                            ha="center", va="center", zorder=14, arrowprops=dict(
                                arrowstyle="-", lw=.55, color="#B45313", shrinkA=.3, shrinkB=3.))
    bottom(fig, curves)
    save(fig, DEST / "pareto_wsr_latency_K30_v14_cpu20")


def fig5():
    raw = read("fig5/rates_K10")
    fig, ax = plt.subplots()
    fig.subplots_adjust(left=.132, right=.98, top=.966, bottom=.164)
    curves, rows = [], []
    for key in ("WMMSE100", "GR100", "L10", "deepfp", "gat"):
        name = LABEL[key]
        values = raw[raw.algorithm == name].rate.to_numpy()
        assert len(values) == 10000 and np.isfinite(values).all() and values.min() >= 0
        x, count = np.unique(values, return_counts=True)
        x, y = np.r_[0., x], np.r_[0., np.cumsum(count)/len(values)]
        rows.append(pd.DataFrame(dict(algorithm=name, rate=x, cdf=y)))
        curves.extend(ax.step(x, y, where="post", label=paper_label(name),
                              **(style(STYLE[key]) | {"marker": ""})))
    write_table(pd.concat(rows), OUT / "fig5/cdf.csv")
    axes(ax)
    ax.set(xlim=(0, raw.rate.max()*1.025), ylim=(0, 1.025),
           xlabel="Per-user spectral efficiency (bps/Hz)", ylabel="CDF")
    box(ax, curves, 1, loc="upper left", bbox_to_anchor=(.024, .962))
    save(fig, DEST / "per_user_rate_cdf_K10")


def fig6():
    df = read("convergence_v2_K30")
    fig, ax = plt.subplots()
    fig.subplots_adjust(left=.143, right=.975, top=.965, bottom=.156)
    for key, d in df.groupby("style_key", sort=False):
        if key.startswith("arm"):
            col, ls, marker = {"arm1": ("#8FB8D8", "-.", "P"), "arm2": ("#4E86B8", "-", "D")}[key]
            fmt = dict(color=col, mec=col, mfc="white", mew=1., lw=1.35, ms=4.6, ls=ls,
                       marker=marker, zorder=4)
        else:
            fmt = style(key)
        ax.plot(d.step, d.val_wsr, label=paper_label(d.algorithm.iloc[0]), markevery=30, **fmt)
    axes(ax)
    ax.set(xlim=(-180, 6180), ylim=(57, 194), xticks=range(0, 6001, 1000),
           xlabel="Training Step", ylabel="Validation Weighted Sum Rate (bps/Hz)")
    legend(ax, loc="lower right")
    save(fig, DEST / "convergence_v2_K30")


def fig7():
    df = read("fig7/summary")
    display = {
        "WMMSE100": "WMMSE (100 iters)",
        "L10": r"SKA-DGU ($L=10$, $K_{\mathrm{train}}=K_{\mathrm{test}}$)",
        "fixed": r"SKA-DGU ($L=10$, $K_{\mathrm{train}}=50$)",
        "deepfp": r"DeepFP ($K_{\mathrm{train}}=50$)",
        "gat": r"Bipartite-GAT ($K_{\mathrm{train}}=50$)",
    }
    fig, ax = plt.subplots()
    fig.subplots_adjust(left=.141, right=.977, top=.967, bottom=.167)
    curves = []
    for key, name in TRANSFER.items():
        d = df[df.algorithm == name].sort_values("K")
        assert len(d) == 5
        fmt = style(STYLE[key])
        if key == "L10":
            fmt.update(ms=7.5, mew=1.2, mfc="none", mec=fmt["color"], ls="--", lw=1.35, zorder=11)
        if key == "fixed":
            fmt["ms"] = 4.5
        curves.extend(ax.plot(d.K, d.mean_wsr, label=display[key], **fmt))
    axes(ax)
    ax.set(xticks=range(10, 51, 10), xlim=(8, 52), ylim=(91, 237),
           xlabel=r"Test Number of Users ($K_{\mathrm{test}}$)", ylabel=WSR)
    box(ax, curves, 1, loc="lower right", bbox_to_anchor=(.976, .034))
    save(fig, DEST / "diff_user_compare")


def fig8():
    df = read("fig8/summary")
    assert len(df) == 188
    fig, panels = plt.subplots(1, 3, figsize=(9.2, 2.85), sharey=True)
    fig.subplots_adjust(left=.067, right=.986, bottom=.295, top=.878, wspace=.108)
    curves = []
    names = [("rayleigh", "(a) Rayleigh", r"Rayleigh Scale ($\eta_{\mathrm{Ray}}$)"),
             ("rician", "(b) Rician", r"Rician $K$-Factor ($\kappa$)"),
             ("los", "(c) LoS", r"LoS Strength ($\gamma_{\mathrm{LoS}}$)")]
    for ax, (sweep, title, xlabel) in zip(panels, names):
        axes(ax)
        for key in ("L10", "deepfp", "gat", "GR100"):
            name = LABEL[key]
            d = df[(df.sweep == sweep) & (df.algorithm == name)].sort_values("x")
            label = "G-R-WMMSE baseline" if key == "GR100" else paper_label(name)
            # Interleave markers where curves nearly coincide, keeping all
            # original x coordinates in the paths and in the exported CSV.
            stride = (1 if key in ("GR100", "gat") else 0, 2)
            line, = ax.plot(d.x, d.pct, label=label, markevery=stride, **style(STYLE[key]))
            if ax is panels[0]:
                curves.append(line)
        ax.set_title(title, pad=4.)
        ax.set_xlabel(xlabel)
        ax.set_xticks([0, 1, 2, 3, 4] if sweep == "los" else [.5, 2, 4, 6, 8, 9.5])
        ax.margins(x=.044)
    panels[0].set_ylabel("Relative WSR (%)")
    panels[0].set_ylim(np.floor((df.pct.min()-1.5)/2)*2, np.ceil((df.pct.max()+1.5)/2)*2)
    bottom(fig, curves, 4, .022)
    save(fig, DEST / "channel_generalization_percent")


def fig9():
    df = read("fig9/summary")
    fig, panels = plt.subplots(1, 2, figsize=(8.6, 3.15))
    fig.subplots_adjust(left=.08, right=.982, top=.89, bottom=.295, wspace=.228)
    curves = []
    titles = [("random", "(a) Random Interference Link Drop", r"$\rho_{\mathrm{rand}}$ (%)"),
              ("targeted", "(b) Weakest CSI Coefficient Drop", r"$\rho_{\mathrm{targ}}$ (%)")]
    for ax, (panel, title, label) in zip(panels, titles):
        axes(ax)
        for key in ("GR100", "WMMSE5", "L10", "deepfp", "gat"):
            name = LABEL[key]
            d = df[(df.panel == panel) & (df.algorithm == name)].sort_values("x_percent")
            assert d.x_percent.tolist() == list(range(0, 101, 10))
            line, = ax.plot(d.x_percent, d.mean_wsr, label=paper_label(name), **style(STYLE[key]))
            if ax is panels[0]:
                curves.append(line)
        ax.set_title(title, pad=5)
        ax.set(xticks=range(0, 101, 20), xlim=(-3, 103), ylim=((55, 215) if panel == "random" else (-8, 215)),
               xlabel=label, ylabel=WSR)
        d = df[df.panel == panel]
        if d.mean_wsr.min() < ax.get_ylim()[0] + 3:
            ax.set_ylim(bottom=d.mean_wsr.min()-8)
    bottom(fig, curves, 5, .025)
    save(fig, DEST / "robustness_combined_abs")


if __name__ == "__main__":
    setup()
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", type=int, default=range(3, 10))
    for number in p.parse_args().only:
        globals()[f"fig{number}"]()
