"""Plot the archived and frozen-model curves with paired WSR differences."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from cf_mimo.evaluation.step0_gate import GRID, OUT

INK, FULL, GATE, FAIL = "#162d40", "#506379", "#007e77", "#b83424"


def plot(curves, output, limit):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#c8d4db",
                         "xtick.color": "#45596b", "ytick.color": "#45596b",
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(2, 5, figsize=(15.8, 6.2), height_ratios=(1.25, 1))
    fig.subplots_adjust(left=.058, right=.983, top=.756, bottom=.155, hspace=.22, wspace=.33)
    fig.text(.04, .92, "SKA-DGU   /   Closed-form MMSE anchors at L = 10",
             fontsize=19, weight="bold")
    fig.text(.04, .862, "K = 30     •     100 topologies × 10 fades per point     •     Same checkpoint across all five sweeps",
             fontsize=11, color=FULL)
    names = [r"Rayleigh   $\eta_{\rm Ray}$", r"Rician   $\kappa$", r"LoS   $\gamma_{\rm LoS}$",
             r"Random drop   $\rho_{\rm rand}$", r"Weakest first   $\rho_{\rm targ}$"]
    ticks = [[.5, 3, 6, 9.5]] * 2 + [[0, 1, 2, 3, 4]] + [[0, .25, .5, .75, 1]] * 2
    low = min(-limit, curves.ci95_low.min())
    high = max(.1, curves.ci95_high.max())
    margin = .08 * (high - low)
    for i, (panel, count) in enumerate(GRID.items()):
        top, diff = axes[:, i]
        d = curves[curves.panel == panel].sort_values("x")
        if len(d) != count:
            raise ValueError(panel)
        x = d.x.to_numpy()
        y_full, y_gate = (d.full_pct, d.pct) if i < 3 else (d.full_mean, d.mean_wsr)
        top.set_title(names[i], loc="left", color=INK, fontsize=12, weight="bold", pad=10)
        for ax in (top, diff):
            ax.grid(axis="y", color="#dbe4e9", linewidth=.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5, labelsize=9)
            ax.set_xticks(ticks[i], [f"{t:g}" for t in ticks[i]])
            ax.set_xlim(x.min() - .035 * np.ptp(x), x.max() + .035 * np.ptp(x))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        top.tick_params(labelbottom=False)
        top.plot(x, y_full, "--o", lw=1.6, color=FULL, mfc="white", markersize=4)
        top.plot(x, y_gate, lw=1.8, color=GATE)
        top.margins(y=.12)
        diff.axhline(0, color=FULL, lw=.9)
        diff.axhline(-limit, color=FAIL, lw=1.2, ls="--")
        diff.fill_between(x, d.ci95_low.to_numpy(), d.ci95_high.to_numpy(), color=GATE, alpha=.16, lw=0)
        diff.plot(x, d.delta, "-o", color=GATE, markersize=3.3, lw=1.6)
        bad = d.delta < -limit
        diff.scatter(x[bad], d.delta[bad], color=FAIL, s=20, zorder=4)
        diff.set_ylim(low - margin, high + margin)
    axes[0, 0].set_ylabel("WSR / G-R-WMMSE (%)", labelpad=8)
    axes[0, 3].set_ylabel("WSR (bps/Hz)", labelpad=8)
    axes[1, 0].set_ylabel("Δ WSR (bps/Hz)", labelpad=8)
    fig.legend(handles=[
        Line2D([], [], ls="--", marker="o", mfc="white", color=FULL, label="Full"),
        Line2D([], [], color=GATE, lw=2, label=r"w/o $F_U, F_W$"),
        Line2D([], [], color=FAIL, ls="--", label=f"−{limit:g} bps/Hz")],
        loc="upper right", bbox_to_anchor=(.99, .976), frameon=False, ncol=3, fontsize=11)
    fig.text(.04, .043, "Bottom row    Δ = ablated − Full. Shading shows pointwise 95% intervals across paired topology means. "
             "Red markers indicate losses above the threshold.", color=FULL, fontsize=10.5)
    with output.open("xb") as file:
        fig.savefig(file, dpi=145, format="png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import json
    rules = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["gate"]
    frames = [pd.read_csv(OUT / f"evaluation/fig{f}_summary.csv") for f in (8, 9)]
    plot(pd.concat(frames, ignore_index=True), OUT / "curves.png", rules["max_point_loss"])
