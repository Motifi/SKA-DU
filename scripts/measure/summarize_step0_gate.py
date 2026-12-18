"""Check saved measurements, compare to the requested paper row and decide once."""
from pathlib import Path

import numpy as np
import pandas as pd

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step0_gate import (
    GATE, GRID, OUT, PAPER, RUN, decide, paired_stats, write_json,
)
from cf_mimo.paths import PROJECT_ROOT


def read(name):
    return pd.read_csv(OUT / "evaluation" / f"{name}.csv", float_precision="round_trip")


def validate_scores(rows, stats):
    np.testing.assert_array_equal(rows.sample_id, np.arange(1000))
    np.testing.assert_array_equal(rows.map_idx, rows.sample_id // 10)
    np.testing.assert_array_equal(rows.fade_idx, rows.sample_id % 10)
    np.testing.assert_allclose(rows.wsr - rows.full_wsr, rows.delta, atol=1e-10, rtol=0)
    if rows.max_power.max() > .200002 or rows.leakage.abs().max() != 0:
        raise ValueError("Infeasible beam")
    for key, value in paired_stats(rows).items():
        np.testing.assert_allclose(stats[key], value, atol=1e-9, rtol=0)


def main():
    if PROJECT_ROOT != Path.cwd():
        raise ValueError("Use this checkout's src")
    sources = paper.read_json(OUT / "sources.json")
    for name, expected in sources.items():
        if paper.sha(PROJECT_ROOT / name) != expected:
            raise ValueError(f"Reference changed: {name}")
    protocol = paper.read_json(OUT / "protocol.json")
    metrics = paper.read_json(OUT / "evaluation/metrics.json")
    if (paper.sha(RUN / "best.pt") != metrics["gate"]["sha256"] or
            any(int(metrics[k]) != 1 for k in ("omp", "mkl", "torch_threads", "interop", "batch"))):
        raise ValueError("Wrong timing or checkpoint")
    nominal = read("nominal")
    validate_scores(nominal, metrics["nominal"])
    archive = pd.read_csv(paper.OUT / "table_II.csv").set_index("algorithm").loc[paper.LABEL["L10"]]
    np.testing.assert_allclose([archive.mean_wsr, archive.std_wsr],
                               [nominal.full_wsr.mean(), nominal.full_wsr.std()], atol=1e-9, rtol=0)
    timed = read("latency_samples")
    latency, errors = {}, {}
    for key, column in (("L10", "full_wsr"), (GATE, "wsr")):
        latency[key], errors[key] = {}, {}
        for device in ("cpu", "cuda"):
            rows = timed[(timed.method == key) & (timed.device == device)]
            np.testing.assert_array_equal(rows.sample_id, np.arange(20))
            if not np.isfinite(rows.ms).all() or rows.ms.min() <= 0:
                raise ValueError("Bad timing sample")
            latency[key][device + "_ms"] = rows.ms.mean()
            errors[key][device] = abs(rows.wsr.to_numpy() - nominal[column].to_numpy()[:20]).max()
    curves = []
    for fig in (8, 9):
        df = read(f"fig{fig}_samples")
        summary = read(f"fig{fig}_summary")
        for (panel, x), block in df.groupby(["panel", "x"]):
            stats = summary[(summary.panel == panel) & (summary.x == x)].iloc[0]
            validate_scores(block, stats)
        if len(df) != len(summary) * 1000:
            raise ValueError("Missing raw rows")
        curves.append(summary.assign(figure=fig))
    curves = pd.concat(curves, ignore_index=True)
    ref = pd.read_csv(OUT / "source_audit.csv").set_index(["panel", "x"]).sort_index()
    measured = curves.set_index(["panel", "x"]).sort_index()
    pd.testing.assert_index_equal(ref.index, measured.index)
    np.testing.assert_allclose(ref["mean"], measured.full_mean, atol=1e-9, rtol=0)
    rules = protocol["gate"]
    result = decide(nominal.wsr.mean(), latency[GATE]["cpu_ms"], curves, rules)
    curves["pass_point"] = curves.delta >= -rules["max_point_loss"]
    curves.to_csv(OUT / "curves.csv", index=False, mode="x")
    worst = [curves[curves.panel == panel].nsmallest(1, "delta") for panel in GRID]
    pd.concat(worst).to_csv(OUT / "worst_points.csv", index=False, mode="x")
    test = dict(mean_wsr=nominal.wsr.mean(), std_wsr=nominal.wsr.std(),
                params=metrics["active"], **latency[GATE])
    actual = dict(mean_wsr=archive.mean_wsr, std_wsr=archive.std_wsr, params=int(archive.active_params),
                  cpu_ms=archive.cpu_mean_ms, cuda_ms=archive.cuda_mean_ms)
    diff = {k: test[k] - v for k, v in PAPER.items()}
    percent = {k: 100 * diff[k] / v for k, v in PAPER.items()}
    paired_reduction = {k: 100 * (1 - v / latency["L10"][k]) for k, v in latency[GATE].items()}
    result.update(thresholds=rules, requested_full=PAPER, archive_full=actual, gate=test,
                  delta_vs_requested=diff, change_pct=percent, retimed_full=latency["L10"],
                  reduction_pct_vs_retimed=paired_reduction, max_latency_wsr_error=errors,
                  paired_nominal=metrics["nominal"], training=metrics["training"],
                  checkpoint=metrics["gate"], verified_reference_files=len(sources))
    comparison = pd.DataFrame(dict(requested_full=PAPER, archived_full=actual, gate=test,
                                   delta=diff, change_pct=percent))
    comparison.to_csv(OUT / "comparison.csv", index_label="metric", mode="x")
    write_json(OUT / "decision.json", result)
    print(comparison.to_string(), result["verdict"], result["passed"], sep="\n")


if __name__ == "__main__":
    main()
