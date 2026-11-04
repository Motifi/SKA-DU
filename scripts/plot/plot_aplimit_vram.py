# -*- coding: utf-8 -*-
"""Inference and training VRAM versus AP association limit (historical adaptive and dense graph unfolding)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style


def plot_aplimit_vram(csv_path: str | Path, out_png: str | Path,
                      out_pdf: str | Path | None = None) -> None:
    """Plot peak inference and training VRAM against ``AP_limit``."""
    csv_path = Path(csv_path)
    out_png = Path(out_png)
    out_pdf = Path(out_pdf) if out_pdf is not None else None

    if not csv_path.exists():
        print(f"[Error] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    # The profile producer defines DUGNN here as the dense model.
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {
        f"{old}_{kind}_VRAM_MB": f"{new}_{kind}_VRAM_MB"
        for old, new in (("AS_DUGNN", "ADAPTIVE_UNFOLDING"),
                         ("DUGNN", "DENSE_UNFOLDING"))
        for kind in ("Inf", "Train")
    }
    columns = [aliases.get(c, c) for c in df.columns]
    if len(set(columns)) != len(columns):
        raise ValueError("Conflicting profile columns after normalization")
    df.columns = columns

    required_cols = [
        "AP_limit",
        "ADAPTIVE_UNFOLDING_Inf_VRAM_MB",
        "ADAPTIVE_UNFOLDING_Train_VRAM_MB",
        "DENSE_UNFOLDING_Inf_VRAM_MB",
        "DENSE_UNFOLDING_Train_VRAM_MB",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[Error] Missing columns: {missing}")
        print(f"[Info] Available columns: {list(df.columns)}")
        return

    df = df.sort_values("AP_limit").reset_index(drop=True)

    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.2, 6.8), dpi=300)
    plot_items_inf = [
        ("ADAPTIVE_UNFOLDING", df["ADAPTIVE_UNFOLDING_Inf_VRAM_MB"]),
        ("DENSE_UNFOLDING", df["DENSE_UNFOLDING_Inf_VRAM_MB"]),
    ]
    plot_items_train = [
        ("ADAPTIVE_UNFOLDING", df["ADAPTIVE_UNFOLDING_Train_VRAM_MB"]),
        ("DENSE_UNFOLDING", df["DENSE_UNFOLDING_Train_VRAM_MB"]),
    ]

    for alg_name, y in plot_items_inf:
        style = get_style(alg_name)
        ax1.plot(
            df["AP_limit"], y,
            label=style.get("label", alg_name),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            linewidth=1.7,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )

    ax1.set_xlabel(r"AP Association Limit ($L_{\mathrm{AP}}$)")
    ax1.set_ylabel("Peak VRAM Usage (MB)")
    ax1.set_xticks(df["AP_limit"])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=8)

    for alg_name, y in plot_items_train:
        style = get_style(alg_name)
        ax2.plot(
            df["AP_limit"], y,
            label=style.get("label", alg_name),
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linestyle=style.get("linestyle", "-"),
            linewidth=1.7,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )

    ax2.set_xlabel(r"AP Association Limit ($L_{\mathrm{AP}}$)")
    ax2.set_ylabel("Peak VRAM Usage (MB)")
    ax2.set_xticks(df["AP_limit"])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=8)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout(h_pad=0.9)
    plt.savefig(out_png, bbox_inches="tight")
    print(f"[Done] Saved PNG to: {out_png}")

    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_pdf, bbox_inches="tight")
        print(f"[Done] Saved PDF to: {out_pdf}")

    plt.close(fig)


if __name__ == "__main__":
    csv_file = PROJECT_ROOT / "compare" / "results" / "aplimit_latency_vram_profile.csv"
    out_png = PROJECT_ROOT / "plots" / "results" / "aplimit_vram_comparison.png"
    out_pdf = PROJECT_ROOT / "plots" / "results" / "aplimit_vram_comparison.pdf"

    plot_aplimit_vram(
        csv_path=csv_file,
        out_png=out_png,
        out_pdf=out_pdf,
    )
