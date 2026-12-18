"""Retraining versus changing only the graph at inference. No extra inference."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from cf_mimo.evaluation.step1 import GRID, OUT, SWEEP, read_json, tag


def main():
    def wsr(train, test):
        return read_json(OUT / f"quality/{tag(4, train)}/test_C{test}.json")["mean_wsr"]

    trained = np.array([wsr(c, c) for c in GRID])
    sweep = np.array([[wsr(c, t) for t in GRID] for c in SWEEP])
    delta = sweep - trained[None, :]
    choice = read_json(OUT / "selection.json")
    idx = GRID.index(choice["candidate"])
    ink, gray, teal, red = "#152f42", "#526576", "#007f76", "#ac382b"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "font.size": 11,
                         "axes.labelcolor": gray, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#ccdae2", "xtick.color": gray, "ytick.color": gray})
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(14.6, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(top=.72, bottom=.225, left=.068, right=.975, wspace=.23)
    fig.text(.04, .907, "SKA-DGU     /     Graph budget at training and inference", weight="bold", fontsize=18)
    fig.text(.04, .835, "L = 4     •     K = 30     •     Mean WSR over 100 topologies × 10 fades     •     Seed 42",
             fontsize=11, color=gray)
    x = np.arange(len(GRID))
    ax.set_title("Retrained at each budget", fontsize=13, loc="left", weight="bold", pad=12, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ea", lw=.7)
    ax.plot(x, trained, "-o", color=teal, lw=2.2, ms=5)
    ax.scatter(idx, trained[idx], s=90, facecolor="white", edgecolor=teal, lw=2, zorder=5)
    for i, value in enumerate(trained):
        ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 11), textcoords="offset points",
                    ha="center", color=ink, size=10)
    ax.axhline(choice["wsr_floor"], ls="--", lw=1.25, color=red)
    ax.text(6.14, choice["wsr_floor"]+.08, "99% of dense", ha="right", color=red, fontsize=10)
    ax.set_ylabel("WSR (bps/Hz)")
    ax.set_xticks(x, GRID)
    ax.set_ylim(choice["wsr_floor"]-.16, trained.max()+.5)
    ax.set_xlabel("Training and test C", labelpad=9)
    diff.set_title("Test-time change relative to retraining (bps/Hz)", fontsize=13,
                   weight="bold", pad=12, loc="left", color=ink)
    cmap = LinearSegmentedColormap.from_list("loss", [red, "#faf3ef", teal])
    norm = TwoSlopeNorm(vcenter=0, vmin=-5., vmax=1.)
    diff.imshow(delta, cmap=cmap, norm=norm, aspect="auto")
    for (row, col), value in np.ndenumerate(delta):
        text = "0.00" if GRID[col] == SWEEP[row] else f"{value:+.2f}"
        diff.text(col, row, text, ha="center", va="center", fontsize=11,
                  weight="bold", color="white" if value < -3 or value > .65 else ink)
    diff.set_yticks(range(3), [f"Train {c}" for c in SWEEP])
    diff.set_xticks(x, GRID)
    diff.set_xlabel("Test C", labelpad=9)
    diff.set_xticks(np.arange(.5, 6), minor=True)
    diff.set_yticks(np.arange(.5, 2), minor=True)
    diff.grid(which="minor", color="white", lw=2)
    for axis in (ax, diff):
        axis.tick_params(which="both", length=0, pad=7)
    fig.text(.04, .042, "Each cell compares a frozen checkpoint with the model retrained at the same test C. "
             "Colors saturate below −5 and above +1. The ring marks the 1B candidate.", color=gray, fontsize=10)
    with (OUT / "sweep.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
