# -*- coding: utf-8 -*-
"""Rebuild the refresh-frequency ablation figure from traceable data.

Panel (a) -- WSR vs graph-refresh frequency at K=30, read from the checkpoints
of ``runs/prune_week`` (run_6 refresh=1, run_10 refresh=2, run_9 refresh=4).

Panel (b) -- per-sample CPU latency for rebuild-every-layer vs build-once,
read from ``measure_refresh_ablation.py``'s output JSON, where each K uses ONE
checkpoint evaluated twice with only ``graph_refresh_every`` changed.

Writes a NEW file; the original ``refresh_frequency_ablation.*`` is left in
place.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style

# (refresh frequency, run dir) -- all M=50, K=30, 8k steps (protocol.md section 9).
WSR_RUNS = [
    (1, PROJECT_ROOT / "runs/prune_week/run_6/M50_K30"),
    (2, PROJECT_ROOT / "runs/prune_week/run_10/M50_K30"),
    (4, PROJECT_ROOT / "runs/prune_week/run_9/M50_K30"),
]


def main() -> int:
    """Render the WSR-vs-refresh and latency-vs-refresh panels."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-json", type=str, required=True)
    ap.add_argument("--out", type=str,
                    default="plots/results/refresh_frequency_ablation_protocol.png")
    args = ap.parse_args()

    refresh, wsr = [], []
    for refresh_every, run_dir in WSR_RUNS:
        checkpoint = run_dir / "best.pt"
        if not checkpoint.exists():
            print(f"[skip] missing {checkpoint}")
            continue
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        refresh.append(refresh_every)
        wsr.append(float(payload["best_val_wsr"]))
        print(f"  refresh={refresh_every}  {run_dir}  best_val_wsr={wsr[-1]:.4f}")

    lat = json.loads(Path(args.refresh_json).read_text())
    K = [r["K"] for r in lat["rows"]]
    r1 = [r["refresh_1_ms"] for r in lat["rows"]]
    r4 = [r["refresh_4_ms"] for r in lat["rows"]]

    # Drawn at the final width: the paper places this in a single column
    # (~3.45 in), and drawing it at 7 in and letting LaTeX shrink it halved the
    # effective font size.
    apply_ieee_style()

    fig, axes = plt.subplots(1, 2, figsize=(4.40, 2.39))

    ax = axes[0]
    ax.plot(refresh, wsr, marker="o", color="C3", lw=1.5)
    # Stagger the value labels vertically: at refresh 2 and 4 the points are
    # ~0.04 apart and centred labels would overlap.
    for i, (x, y) in enumerate(zip(refresh, wsr)):
        dy = 6 if i % 2 == 0 else -12
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=8)
    ax.set_xticks(refresh)
    ax.set_xlabel("refresh every $L$ layers", fontsize=8)
    ax.set_ylabel("validation WSR (bps/Hz)", fontsize=8)
    ax.set_title("(a) WSR vs refresh", fontsize=8)
    ax.margins(y=0.18)

    ax = axes[1]
    ax.plot(K, r1, marker="s", color="C0", lw=1.5, label="rebuild every layer")
    ax.plot(K, r4, marker="o", color="C3", lw=1.5, label="build once ($L=4$)")
    ax.set_xlabel("users $K$", fontsize=8)
    ax.set_ylabel("latency (ms/sample)", fontsize=8)
    sav = [100 * (1 - b / a) for a, b in zip(r1, r4)]
    ax.set_title(f"(b) saving {min(sav):+.1f}% to {max(sav):+.1f}%", fontsize=8)
    # Reserve a band below the data for the legend; inside the data the two
    # curves (0.95-1.15 ms) run through it.  No fixed y-limit: the latency
    # scale changed by ~20x when the measurement moved from GPU to CPU, and a
    # hardcoded range silently produced an EMPTY panel (the script still exited 0).
    ax.margins(y=0.12)
    ax.legend(frameon=False, loc="lower right", handlelength=1.4, fontsize=7)

    # No figure-level suptitle: it duplicated the caption and stole width.
    fig.tight_layout(pad=0.35)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix("." + ext), bbox_inches="tight")
        print(f"wrote {out.with_suffix('.' + ext)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
