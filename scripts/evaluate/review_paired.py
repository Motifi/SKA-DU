"""Paired percentile bootstrap for the archived TCOM v2 Tables II and V."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def interval(x, seed=42, draws=100_000):
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(0, draws, 1000):
        block = means[i:i + 1000]
        indices = rng.integers(len(x), size=(len(block), len(x)))
        block[:] = x[indices].mean(axis=1)
    return np.quantile(means, [.025, .975])


def pairs(left, right, maps):
    ids = ["sample_id", "map_idx", "fade_idx"]
    df = left[ids + ["wsr"]].merge(right[ids + ["wsr"]], on=ids, how="outer",
                                  validate="one_to_one", suffixes=("_ska", "_gr"))
    df = df.sort_values("sample_id")
    sid = np.arange(maps * 10)
    np.testing.assert_array_equal(df[ids], np.column_stack((sid, sid // 10, sid % 10)))
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Missing or invalid pair")
    return df.assign(delta=df.wsr_ska - df.wsr_gr)


def main(out):
    root = Path("results_tcom_v2")
    small = root / "step2_main_and_ablation/quality"
    large = root / "step3_tcom_strengthening/3c/samples"
    ref = pd.read_csv(small / "paper_K30.csv")
    rows, archived_protocol = [], []
    for name, df in [
        ("II", pairs(pd.read_csv(small / "L10_K30.csv"), ref[ref.key == "GR100"], 100)),
        ("V", pairs(pd.read_csv(large / "M100_ska50.csv"),
                    pd.read_csv(large / "M100_gr100.csv"), 20)),
    ]:
        df.to_csv(out / f"{name}_pairs.csv", index=False, mode="x")
        by_map = df.groupby("map_idx")[["wsr_ska", "wsr_gr", "delta"]].mean()
        by_map.to_csv(out / f"{name}_maps.csv", mode="x")
        for unit, data in [("sample", df), ("map", by_map)]:
            x = data.delta.to_numpy()
            lo, hi = interval(x)
            # Step 3 used 10,000 replicates with the same seed.
            old_lo, old_hi = interval(x, draws=10_000)
            archived_protocol.append(dict(table=name, unit=unit, lo=old_lo, hi=old_hi))
            rows.append(dict(table=name, unit=unit, n=len(x), ska=data.wsr_ska.mean(),
                             gr=data.wsr_gr.mean(), delta=x.mean(), lo=lo, hi=hi,
                             wins=(x > 0).sum(), ties=(x == 0).sum(), pct=100*(x > 0).mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "bootstrap.csv", index=False, mode="x")
    pd.DataFrame(archived_protocol).to_csv(out / "bootstrap_10000.csv", index=False, mode="x")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    main(folder)
