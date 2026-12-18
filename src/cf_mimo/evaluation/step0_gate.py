"""Paired TCOM Step 0 measurements. Positive WSR deltas favor the compact model."""
import json

import numpy as np
import pandas as pd

from cf_mimo.models.supplement import GATE
from cf_mimo.paths import PROJECT_ROOT, RUNS_ROOT

OUT = PROJECT_ROOT / "results_tcom_v2/step0_gate"
FULL = RUNS_ROOT / "tcom_final_r2/L10/run_1/M50_K30"
RUN = OUT / "runs" / GATE / "run_1/M50_K30"
PAPER = dict(mean_wsr=204.71, std_wsr=27.48, cpu_ms=42.12, cuda_ms=39.86, params=1421580)
GRID = dict(rayleigh=19, rician=19, los=9, random=11, targeted=11)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def paired_rows(values, reference):
    """Match exactly 100 complete topology clusters in canonical fade order."""
    ids = np.arange(1000)
    if (values.shape != (1000, 3) or not np.isfinite(values).all()
            or (values < 0).any() or values[:, 1].max() > .200002 or values[:, 2].max() != 0):
        raise ValueError("Invalid WSR, power or leakage")
    for name, index in (("sample_id", ids), ("map_idx", ids // 10), ("fade_idx", ids % 10)):
        np.testing.assert_array_equal(reference[name].to_numpy(), index)
    full = reference.wsr.to_numpy()
    if not np.isfinite(full).all():
        raise ValueError("Invalid Full scores")
    return pd.DataFrame(dict(sample_id=ids, map_idx=ids // 10, fade_idx=ids % 10,
                             full_wsr=full, wsr=values[:, 0], delta=values[:, 0] - full,
                             max_power=values[:, 1], leakage=values[:, 2]))


def paired_stats(rows):
    # Two-sided pointwise t interval, df=99. Fades within a topology are paired
    # and averaged first. This is not a simultaneous band or a training-seed CI.
    by_map = rows.groupby("map_idx").delta.mean()
    if len(by_map) != 100 or not rows.groupby("map_idx").size().eq(10).all():
        raise ValueError("Incomplete cluster")
    half = 1.9842169515 * by_map.std(ddof=1) / 10
    delta = rows.delta.mean()
    return dict(n=len(rows), full_mean=rows.full_wsr.mean(), full_std=rows.full_wsr.std(),
                mean_wsr=rows.wsr.mean(), std_wsr=rows.wsr.std(), delta=delta,
                ci95_low=delta - half, ci95_high=delta + half,
                max_power=rows.max_power.max(), leakage=rows.leakage.max())


def decide(nominal, cpu_ms, curves, thresholds):
    """Apply the specified rounded paper reference. Never accept a partial grid."""
    if curves.groupby("panel").size().to_dict() != GRID or curves.duplicated(["panel", "x"]).any():
        raise ValueError("Incomplete or duplicated OOD grid")
    if (not np.isfinite([nominal, cpu_ms]).all() or cpu_ms <= 0 or
            not np.isfinite(curves.delta).all() or not curves.n.eq(1000).all()):
        raise ValueError("Invalid Gate inputs")
    failures = curves[curves.delta < -thresholds["max_point_loss"]]
    reduction = 100 * (PAPER["cpu_ms"] - cpu_ms) / PAPER["cpu_ms"]
    tests = dict(wsr=bool(nominal >= PAPER["mean_wsr"] - thresholds["max_loss"]),
                 cpu=bool(cpu_ms <= PAPER["cpu_ms"] * (1 - thresholds["min_cpu_reduction_pct"] / 100)),
                 curves=failures.empty)
    return dict(verdict="GO" if all(tests.values()) else "NO-GO", passed=tests,
                loss_wsr=PAPER["mean_wsr"] - nominal, cpu_reduction_pct=reduction,
                failures=failures[["panel", "x", "delta", "ci95_low", "ci95_high"]].to_dict("records"))
