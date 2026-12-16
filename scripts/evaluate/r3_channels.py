"""Pair all R3 Fig. 8 predictions with authenticated R2 vectorized denominators."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r3 import (
    OUT, R2, LABEL, inputs, read_json, reference, save, score, selected, sha,
)
import r2_channels as old

FOLDER = OUT / "fig8"


def checked(part, point, hashes):
    path = old.path(part, *point)
    md = read_json(path.with_suffix(".json"))
    if ((md["sweep"], md["x"]) != point or md["component"] != part or
            sha(path) != md["sha256"] or not all(md[k] == v for k, v in hashes.items())):
        raise ValueError(f"R2 coordinate or input mismatch at {path}")
    src = pd.read_csv(path, float_precision="round_trip")
    sid = np.arange(1000)
    assert np.array_equal(src.sample_id, sid) and np.array_equal(src.map_idx, sid//10)
    assert np.array_equal(src.fade_idx, sid%10)
    return src, md["sha256"]


def compute(part):
    store = FOLDER / part
    store.mkdir(exist_ok=True, parents=True)
    audit = []
    for point in old.POINTS_UNIQUE:
        sweep, x = point
        path = store / f"{sweep}_{x:.1f}.csv"
        cf, h, s, a = old.data(*point)
        digests = inputs(h, s, a)
        if part == "inputs":
            gr, solver_hash = checked("gr", point, digests)
            learned, net_hash = checked("learned", point, digests)
            audit.append(dict(sweep=sweep, x=x, **digests, solver_sha256=solver_hash,
                              learned_sha256=net_hash))
            blocks = []
            for key, name, src in (("GR100", "gr100", gr), ("deepfp", "deepfp", learned)):
                blocks.append(src[["sample_id", "map_idx", "fade_idx"]].assign(
                    algorithm=LABEL[key], wsr=src[name], max_power=src[name+"_power"],
                    leakage=src[name+"_leakage"]))
        else:
            evidence = pd.read_csv(FOLDER / "inputs.csv").set_index(["sweep", "x"])
            assert all(evidence.loc[point, k] == v for k, v in digests.items())
            if path.exists():
                continue
            keys = ("L10", "gat") if part == "networks" else ("deepfp",)
            if part == "deepfp" and selected() == "original":
                raise ValueError("Reuse the archived DeepFP samples")
            blocks = [score(key, 30, cf, h, s, a)[0].drop(columns=["K", "train_K"]) for key in keys]
        df = pd.concat(blocks, ignore_index=True).assign(sweep=sweep, x=x)
        save(df, path)
        print(part, sweep, x, df.groupby("algorithm").wsr.mean().round(5).to_dict(), flush=True)
    if audit:
        save(pd.DataFrame(audit), FOLDER / "inputs.csv")


def collate():
    blocks = []
    tag = selected()
    for sweep, x in old.POINTS:
        actual = old.NOMINAL if (sweep, x) == ("los", 0.) else (sweep, x)
        name = f"{actual[0]}_{actual[1]:.1f}.csv"
        for part in (["inputs", "networks"] + (["deepfp"] if tag != "original" else [])):
            d = pd.read_csv(FOLDER / part / name, float_precision="round_trip")
            if part == "inputs" and tag != "original":
                d = d[d.algorithm != LABEL["deepfp"]]
            assert d.sweep.eq(actual[0]).all() and d.x.eq(actual[1]).all()
            assert (d.map_idx == d.sample_id//10).all() and (d.fade_idx == d.sample_id%10).all()
            blocks.append(d.assign(sweep=sweep, x=x))
    df = pd.concat(blocks, ignore_index=True)
    assert np.isfinite(df[["wsr", "max_power", "leakage"]]).all().all()
    assert df.max_power.max() < .200002 and df.leakage.abs().max() == 0
    summary = []
    for (sweep, x), group in df.groupby(["sweep", "x"], sort=False):
        gr = group[group.algorithm == LABEL["GR100"]].wsr.mean()
        assert gr > 0
        for name, row in group.groupby("algorithm", sort=False):
            assert np.array_equal(row.sample_id, np.arange(1000))
            if (sweep, x) == old.NOMINAL:
                key = next(k for k, v in LABEL.items() if v == name)
                target = reference(key, 30)
                if key == "deepfp" and tag != "original":
                    target = pd.read_csv(OUT / "main/deepfp_K30.csv").wsr
                np.testing.assert_allclose(row.wsr, target, rtol=0, atol=.01)
            summary.append(dict(sweep=sweep, x=x, algorithm=name, n=len(row), mean_wsr=row.wsr.mean(),
                                std_wsr=row.wsr.std(), pct=100 * (row.wsr.mean() / gr)))
    assert len(summary) == 47 * 4
    save(df, FOLDER / "samples.csv")
    save(pd.DataFrame(summary), FOLDER / "summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("inputs", "networks", "deepfp", "collate"))
    part = p.parse_args().part
    torch.set_num_threads(1)
    if part == "collate":
        collate()
    else:
        compute(part)
