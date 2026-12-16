"""Shared final TCOM figure specification. Dimensions are physical inches."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

_SPECS = {
    "ska": ("#D55E00", "-", "o", 1.8, 5., .6),
    "wmmse": ("#222222", "--", "^", 1.35, 4.6, 1.),
    "gr": ("#0072B2", "-.", "P", 1.35, 4.8, 1.),
    "deepfp": ("#009E73", "--", "s", 1.35, 4.5, 1.),
    "large": ("#1F3A68", ":", "X", 1.25, 4.8, 1.1),
    "gat": ("#7B3294", "-.", "D", 1.35, 4.5, 1.),
    "rzf": ("#8C564B", "-.", "h", 1.25, 4.5, 1.),
    "mrt": ("#E69F00", "--", "v", 1.25, 4.5, 1.),
}


def setup():
    findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5,
        "axes.labelsize": 10.5, "axes.titlesize": 10.5, "axes.linewidth": .8,
        "axes.edgecolor": "#222222", "axes.axisbelow": True, "axes.grid": True,
        "grid.linestyle": "--", "grid.linewidth": .5, "grid.alpha": .35,
        "grid.color": "#B0B0B0", "legend.fontsize": 8.5, "legend.fancybox": False,
        "legend.frameon": True, "legend.edgecolor": "#BBBBBB",
        "legend.facecolor": "white", "legend.framealpha": .92,
        "legend.handlelength": 2.45, "legend.handletextpad": .55,
        "legend.columnspacing": 1.2, "legend.borderpad": .45,
        "legend.labelspacing": .35, "figure.figsize": (4.6, 3.3),
        "savefig.bbox": None, "savefig.facecolor": "white",
        **{f"{axis}tick.{prop}": val for axis in ("x", "y") for prop, val in
           (("labelsize", 9.5), ("direction", "in"), ("major.size", 3.2),
            ("major.width", .75), ("minor.width", .6), ("minor.size", 1.8))},
    })


def style(key):
    color, ls, marker, lw, ms, mew = _SPECS[key]
    return dict(color=color, ls=ls, marker=marker, lw=lw, ms=ms, mew=mew,
                mec="white" if key == "ska" else color,
                mfc=color if key in ("ska", "large") else "white",
                zorder=10 if key == "ska" else 3)


def axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#B0B0B0", alpha=.35, ls="--", lw=.5)
    ax.tick_params(direction="in", length=3.2, width=.75, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set(linewidth=.8, edgecolor="#222222")
    return ax


def legend(ax, *args, **kwargs):
    obj = ax.legend(*args, **kwargs)
    obj.get_frame().set(linewidth=.7, edgecolor="#BBBBBB", facecolor="white", alpha=.92)
    obj.set_zorder(20)
    return obj


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
