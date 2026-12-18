"""Rebuild the three comparisons from paired sample CSVs and one timing run."""
import numpy as np
import pandas as pd

from cf_mimo.evaluation.step1 import (
    GRID, OUT, RULES, S0, SWEEP, directory, job_list, read, read_json, selection, sha,
    tag, verify_step0, write_csv, write_json,
)


def contrast(scores, reference):
    delta = scores - reference
    clusters = delta.reshape(100, 10).mean(1)
    margin = 1.9842169515 * clusters.std(ddof=1) / 10
    return dict(delta_wsr=delta.mean(), ci95_low=delta.mean()-margin, ci95_high=delta.mean()+margin,
                retention_pct=100*scores.mean()/reference.mean())


def verify_rows(name, c):
    base = OUT / f"quality/{name}/test_C{c}"
    info = read_json(base.with_suffix(".json"))
    if (info["csv_sha256"] != sha(base.with_suffix(".csv")) or info["test_C"] != c
            or info["name"] != name or sha(directory(name) / "best.pt") != info["sha256"]):
        raise ValueError("Changed checkpoint or score source")
    rows = read(base.with_suffix(".csv"))
    ids = np.arange(1000)
    np.testing.assert_array_equal(rows.sample_id, ids)
    np.testing.assert_array_equal(rows.map_idx, ids // 10)
    np.testing.assert_array_equal(rows.fade_idx, ids % 10)
    if (not np.isfinite(rows.select_dtypes("number")).all().all() or rows.max_power.max() > .200002
            or rows.leakage.abs().max() > 0 or (rows.edges < rows.serving).any()
            or not rows.name.eq(name).all() or not rows.test_C.eq(c).all()):
        raise ValueError(f"Invalid rows for {name}/{c}")
    np.testing.assert_allclose(
        [rows.wsr.mean(), rows.wsr.std(), rows.edges.mean()/30, rows.edges.mean()/15],
        [info[k] for k in ("mean_wsr", "std_wsr", "edges_per_ue", "density_pct")],
        rtol=0, atol=1e-9)
    return info, rows


def main():
    unchanged = verify_step0()
    decision = read_json(OUT / "selection.json")
    cand = decision["candidate"]
    protocol = read_json(OUT / "timing/protocol.json")
    samples = read(OUT / "timing/samples.csv")
    if (any(protocol[key] != 1 for key in ("batch", "torch_threads", "interop", "omp", "mkl", "warmup"))
            or protocol["timed"] != 20 or not samples.pid.eq(protocol["pid"]).all()
            or not samples.run_id.eq(protocol["run_id"]).all() or not samples.ms.gt(0).all()
            or not np.isfinite(samples.ms).all() or samples.leakage.abs().max() != 0
            or samples.max_power.max() > .200002):
        raise ValueError("Timing protocol mismatch")
    order = [(tag(*j), j[1]) for j in job_list(cand)]
    order += [(tag(4, t), c) for t in SWEEP for c in GRID if t != c]
    if len(samples) != 40 * len(order) or order != list(map(tuple, protocol["order"])):
        raise ValueError("Missing measurements")
    rows, scores = {}, {}
    for index, (name, c) in enumerate(order):
        info, frame = verify_rows(name, c)
        scores[name, c] = frame.wsr.to_numpy()
        for device in ("cpu", "cuda"):
            block = samples[(samples.device == device) & (samples.position == index)]
            np.testing.assert_array_equal(block.sample_id, np.arange(20))
            if not (block.name.eq(name) & block.test_C.eq(c) & block.sha256.eq(info["sha256"])).all():
                raise ValueError("Timing keys differ from sample rows")
            info[device+"_ms"] = block.ms.mean()
            info[device+"_std_ms"] = block.ms.std()
        info.update(pid=protocol["pid"], run_id=protocol["run_id"])
        rows[name, c] = info

    def compare(arm, base):
        result = rows[arm].copy()
        result.update(contrast(scores[arm], scores[base]), reference=base[0], reference_C=base[1])
        ratio = rows[base]["cpu_ms"] / result["cpu_ms"]
        result.update(cpu_speedup=ratio, cpu_speedup_pct=100*(ratio-1),
                      cpu_reduction_pct=100*(1-1/ratio))
        return result

    dense = (tag(4, 50), 50)
    default = (tag(4, cand), cand)
    a = pd.DataFrame([compare((tag(4, c), c), dense) for c in GRID])
    if selection(a) != decision:
        raise ValueError("Candidate choice changed")
    sweep = pd.DataFrame([compare((tag(4, train), c), (tag(4, train), train))
                          for train in SWEEP for c in GRID])
    for train in SWEEP:
        series = sweep[sweep.C == train].set_index("test_C")
        for metric in ("mean_wsr", "std_wsr", "cpu_ms", "cuda_ms"):
            a[f"from_C{train}_{metric}"] = a.C.map(series[metric])
        np.testing.assert_allclose(series.edges_per_ue, a.edges_per_ue, rtol=0, atol=.001)
    b = pd.DataFrame([compare((tag(4, cand, r), cand), default) for r in ("dual", *RULES)])
    b["edge_difference"] = b.edges_per_ue - b.edges_per_ue.iloc[0]
    matching = read_json(OUT / "matching.json")
    b["mean_top_budget"] = [cand] + [matching["rules"][r]["mean_budget"] for r in RULES]
    if b.edge_difference.abs().max() > .01:
        raise ValueError("Unmatched 1B edge budget")
    groups = [(4, cand), (4, 24), (8, 0), (10, 0), (10, cand), (10, 24), (10, 50)]
    c = pd.DataFrame([compare((tag(depth, budget), budget),
                             (tag(10, 50), 50) if depth == 10 else default)
                      for depth, budget in dict.fromkeys(groups)])
    prev_wsr = read(S0 / "evaluation/nominal.csv").wsr.to_numpy()
    drift = abs(scores[tag(10, 24), 24] - prev_wsr).max()
    extra = [(8, 0, 4, cand), (8, 0, 4, 24), (10, cand, 10, 0), (10, cand, 10, 24),
             (10, 24, 10, 50), (4, cand, 4, 0), (4, 24, 4, 50)]
    contrasts = pd.DataFrame([compare((tag(l1, c1), c1), (tag(l2, c2), c2))
                              for l1, c1, l2, c2 in extra])
    audit = dict(timing_id=protocol["run_id"], timing_pid=protocol["pid"], configurations=len(order),
                 new_models=len(job_list(cand))-1, verified_step0_outputs=unchanged,
                 step0_max_wsr_error=drift, samples_per_configuration=1000, timed_rows=len(samples),
                 max_timed_wsr_error=samples.abs_wsr_diff.max(), max_edge_diff=int(samples.edge_diff.abs().max()),
                 selection=decision, matching=matching, test=protocol["test"])
    for label, df in (("table_1a", a), ("sweep", sweep), ("table_1b", b), ("table_1c", c),
                      ("contrasts", contrasts)):
        write_csv(OUT / (label + ".csv"), df)
        audit[label] = df.to_dict("records")
        print(label, df[["name", "test_C", "mean_wsr", "edges_per_ue", "cpu_ms", "cuda_ms"]].to_string(index=False))
    write_json(OUT / "summary.json", audit)


if __name__ == "__main__":
    main()
