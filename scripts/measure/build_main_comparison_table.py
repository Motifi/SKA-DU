# -*- coding: utf-8 -*-
"""Assemble a historical K=30 comparison from local result caches.

The caches predate the v10 manuscript and use different solver and latency
protocols. This output is not the v10 paper table.
"""
from pathlib import Path

import pandas as pd

from cf_mimo.paths import PLOTS_RESULTS_ROOT, RESULTS_ROOT

OUT_DIR = RESULTS_ROOT / "baseline_v3"


def main() -> None:
    print("[Warning] Historical cache comparison; not the v10 paper table.")
    main = pd.read_csv(RESULTS_ROOT / "main_table_K30.csv")
    latency = pd.read_csv(PLOTS_RESULTS_ROOT / "baseline_v3" / "latency_vs_K_distributed.csv")
    latency = latency[latency["K"] == 30].set_index("Algorithm")["Latency (ms)"]
    rows = [
        ("WMMSE (100 iters)", "WMMSE@100", "WMMSE (100 iters)", ""),
        ("WMMSE (5 iters)", "WMMSE@5", "WMMSE (5 iters)", ""),
        ("G-R-WMMSE (100 iters)", "G-R-WMMSE@100", "G-R-WMMSE (100 iters)", ""),
        ("G-R-WMMSE (10 iters)", "G-R-WMMSE@10", "G-R-WMMSE (10 iters)", ""),
        ("DeepFP-CF", "DeepFP-CF", "DeepFP-CF", "143376"),
        ("SKA-DU (Ours)", "AS-DUGNN v2 (Ours)", "AS-DUGNN (Ours)", "568632"),
    ]
    records = []
    for label, key, latency_key, params in rows:
        entry = main[main["row"] == key].iloc[0]
        records.append({
            "Algorithm": label,
            "WSR (bps/Hz)": entry["mean_wsr_bps_hz"],
            "Single-thread CPU (ms)": entry["latency_ms_per_sample_cpu_1thread"],
            "Parallel/GPU (ms)": latency[latency_key],
            "Real parameters": params,
        })
    table = pd.DataFrame(records)
    table.to_csv(OUT_DIR / "main_comparison_K30.csv", index=False, float_format="%.6f")

    def row(record):
        params = f"{int(record['Real parameters']):,}".replace(",", "{,}") if record["Real parameters"] else "--"
        return (f"{record['Algorithm']} & {record['WSR (bps/Hz)']:.2f} & "
                f"{record['Single-thread CPU (ms)']:.2f} & {record['Parallel/GPU (ms)']:.2f} & {params} \\\\")

    body = "\n".join(row(r) for _, r in table.iterrows())
    tex = rf"""\begin{{table}}[t]
\centering
\footnotesize
\caption{{Historical cache comparison (not the v10 paper table) at $K=30$ ($M=50$, $N=4$, hotspot scenario, 100 topologies $\times$ 10 fades, seed 42). WSR is in bps/Hz. The classical parallel times are distributed wall-clock estimates including initialization; learned parallel times are CUDA batch-one head-pipeline measurements. CPU times are the single-thread protocol and are shown separately. The SKA-DU parameter count covers the active forward path; its stored module includes additional inactive compatibility heads. The G-R-WMMSE results are at their stated iteration budgets, not a claim of solver convergence.}}
\label{{tab:main_comparison_k30}}
\begin{{tabular}}{{lcccc}}
\toprule
Algorithm & WSR & CPU (ms) & Par./GPU (ms) & Params \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (OUT_DIR / "main_comparison_K30.tex").write_text(tex, encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
