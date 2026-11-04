# -*- coding: utf-8 -*-
"""Cross-K latency from the cached parallel/distributed benchmark.

Classical curves include the RZF initializer and use the distributed model:
AP-sequential JT-WMMSE versus AP-parallel G-R-WMMSE.  Learned curves are CUDA
batch-one head-pipeline measurements, not distributed multi-AP measurements.
No solvers or learned inference are rerun by this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, PROJECT_ROOT
from cf_mimo.viz import apply_ieee_style, get_style, save_fig

DATA_PATH = PROJECT_ROOT / "compare" / "results" / "baseline_v3" / "parallel_latency_K30.json"
OUT_DIR = PLOTS_RESULTS_ROOT / "baseline_v3"
SERIES = (
    ("WMMSE", 100, "WMMSE (100 iters)", "WMMSE_100"),
    ("WMMSE", 5, "WMMSE (5 iters)", "WMMSE"),
    ("G-R-WMMSE", 100, "G-R-WMMSE (100 iters)", "G_R_WMMSE"),
    ("G-R-WMMSE", 10, "G-R-WMMSE (10 iters)", "G_R_WMMSE_10"),
    (None, None, "DeepFP-CF", "DEEPFP_CF"),
    (None, None, "SKA-DU (Ours)", "SKA_DU"),
)


def load_latency_table(path: Path = DATA_PATH) -> pd.DataFrame:
    """Extract exactly the six requested series, without running inference."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    sparse_identity = None
    for k_text, distributed in payload["mode2_distributed"].items():
        k = int(k_text.removeprefix("K"))
        gpu = payload["mode1_gpu_cuda"][k_text]
        for algo, iters, label, style_key in SERIES:
            if algo is None:
                if label == "DeepFP-CF":
                    model = "DeepFP-CF"
                else:
                    candidates = [name for name in ("SKA_DU", "SKA-DU", "AS-DUGNN v2", "Sparse unfolding", "ADAPTIVE_UNFOLDING") if name in gpu]
                    if len(candidates) != 1:
                        raise ValueError(f"Expected one sparse-model benchmark key, got {candidates}")
                    model = candidates[0]
                    identity = "generic" if model in ("Sparse unfolding", "ADAPTIVE_UNFOLDING") else "paper"
                    if sparse_identity is not None and sparse_identity != identity:
                        raise ValueError("Mixed generic and paper checkpoint series across K")
                    sparse_identity = identity
                    if identity == "generic":
                        label = "Sparse unfolding"
                ms = gpu[model]["head_pipeline"]["mean_ms"]
                mode = "CUDA, batch=1, head pipeline"
            else:
                ms = distributed[algo][f"{algo}@{iters}"]["distributed_total_ms"]
                mode = "Distributed model, RZF init included"
            rows.append({"K": k, "Algorithm": label, "Latency (ms)": ms,
                         "Measurement": mode})
    table = pd.DataFrame(rows)
    expected = {s[2] for s in SERIES}
    if sparse_identity == "generic":
        expected.remove("SKA-DU (Ours)")
        expected.add("Sparse unfolding")
    assert set(table["Algorithm"]) == expected
    assert set(table["K"]) == {10, 20, 30, 40, 50}
    assert table["Latency (ms)"].notna().all()
    return table


def plot_latency(table: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.8), dpi=300)
    for _, _, label, style_key in SERIES:
        if label == "SKA-DU (Ours)" and "Sparse unfolding" in set(table["Algorithm"]):
            label, style_key = "Sparse unfolding", "ADAPTIVE_UNFOLDING"
        style = dict(get_style(style_key))
        series = table[table["Algorithm"] == label].sort_values("K")
        ax.plot(series["K"], series["Latency (ms)"], label=label,
                color=style["color"], linestyle=style["linestyle"],
                marker=style["marker"], linewidth=1.8, markersize=5.5,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(9.0, 3000.0)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlabel("Number of Users ($K$)")
    ax.set_ylabel("Latency (ms/sample, log scale)")
    ax.set_title("Distributed Solvers; Learned Models on CUDA", fontsize=9)
    ax.grid(True, which="major", linestyle="--", linewidth=0.4, alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.2)
    # The 21-104 ms band is empty at every K (G-R-WMMSE@10 tops out at 20.3 ms,
    # WMMSE@5 bottoms out at 104.1 ms), so the legend sits there.  Anchoring it
    # at the left (the previous choice) hid the G-R-WMMSE@100 points at K=10-20.
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.285), ncol=2, fontsize=7.0,
              framealpha=0.95, edgecolor="black", columnspacing=1.1,
              handlelength=2.4, borderpad=0.5)
    fig.tight_layout()
    save_fig(fig, out_dir, "latency_vs_K_distributed")
    table.to_csv(out_dir / "latency_vs_K_distributed.csv", index=False)


if __name__ == "__main__":
    plot_latency(load_latency_table())
