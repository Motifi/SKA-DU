"""Matched user rates, per-load WSR and K=50 transfer, all on 100x10 samples."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r3 import (
    KS, LABEL, MAIN, OUT, PREV, TRANSFER, TRIALS, MIN_GAIN, dataset, inputs, read_json,
    reference, save, score, select, selected, fp_checkpoint, fp_dir, sha,
)
from cf_mimo.evaluation.r3_rates import summarize

NAMES = {"WMMSE100": "WMMSE", "GR100": "G-R-WMMSE", "L10": "SKA-DU",
         "deepfp": "DeepFP", "gat": "Bipartite-GAT"}


def decision():
    scores, runs, curves = {}, [], []
    for tag in TRIALS:
        ck = fp_checkpoint(tag, 30)
        root = fp_dir(tag, 30)
        val = torch.load(root / "H_val_scaled.pt", map_location="cpu", weights_only=False)
        if tag == "original":
            original = val
        else:
            assert torch.equal(original, val)
        curve = pd.read_csv(root / "train_log.csv")
        assert len(curve) == 31 and curve.step.iloc[-1] == 6000
        assert np.isfinite(curve.values).all()
        assert abs(curve.val_wsr.max() - ck["best_val_wsr"]) < .0001
        curves.append(curve.assign(trial=tag, algorithm=LABEL["deepfp"]))
        scores[tag] = float(ck["best_val_wsr"])
        runs.append(dict(trial=tag, algorithm=LABEL["deepfp"], step=ck["step"],
                         validation=scores[tag], gain=scores[tag]-scores["original"],
                         hash=sha(root / "best.pt"), last_val=curve.val_wsr.iloc[-1]))
    # Commit the validation decision BEFORE looking at the paired test scores.
    result = dict(validation=scores, threshold=MIN_GAIN, selected=select(scores))
    dest = OUT / "decision.json"
    if dest.exists() and read_json(dest) != result:
        raise ValueError("An earlier selection exists for different validation scores")
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)
    save(pd.concat(curves), OUT / "deepfp_curves.csv")
    data = dataset(30)
    for row in runs:
        tag = row["trial"]
        df, _ = score("deepfp", 30, *data, trial=tag)
        if tag == "original":
            np.testing.assert_allclose(df.wsr, reference("deepfp", 30), atol=.001, rtol=0)
        save(df.assign(trial=tag), OUT / f"pilots/{tag}.csv")
        row.update(mean_wsr=df.wsr.mean(), std_wsr=df.wsr.std(), n=len(df),
                   selected=tag == result["selected"], max_power=df.max_power.max(),
                   leakage=df.leakage.max())
    save(pd.DataFrame(runs), OUT / "deepfp_audit.csv")
    print(pd.DataFrame(runs).drop(columns="hash").to_string(index=False))


def infer(part):
    for k in KS:
        data = dataset(k)
        if part == "networks":
            for key in ("L10", "gat"):
                if k in (10, 30) and (key == "L10" or k == 10):
                    df, rates = score(key, k, *data)
                    np.testing.assert_allclose(df.wsr, reference(key, k), atol=.01, rtol=0)
                    save(df, OUT / f"fig5/validation/{key}_K{k}.csv")
                    np.save(OUT / f"fig5/{key}_K{k}.npy", rates)
                transfer(key, k, data)
        else:
            tag = selected()
            if tag != "original" or k == 10:
                if k == 30:
                    df = pd.read_csv(OUT / f"pilots/{tag}.csv").drop(columns="trial")
                else:
                    df, rates = score("deepfp", k, *data)
                if k == 10:
                    np.save(OUT / "fig5/deepfp_K10.npy", rates)
                if tag == "original":
                    np.testing.assert_allclose(df.wsr, reference("deepfp", k), atol=.001, rtol=0)
                save(df, OUT / f"main/deepfp_K{k}.csv")
            if tag != "original" and k == 30:
                save(score("deepfp_large", 30, *data)[0], OUT / "main/deepfp_large_K30.csv")
            transfer("deepfp", k, data)


def per_k(key, k):
    if key.startswith("deepfp") and selected() != "original":
        return pd.read_csv(OUT / f"main/{key}_K{k}.csv", float_precision="round_trip").wsr.to_numpy()
    return reference(key, k)


def transfer(key, k, data):
    if k == 50:
        return  # identical checkpoint and inputs, use the archived diagonal exactly
    df, _ = score(key, 50, *data)
    df["algorithm"] = TRANSFER["fixed" if key == "L10" else key]
    print(k, df.algorithm.iloc[0], df.wsr.mean(), df.wsr.std(), flush=True)
    save(df, OUT / f"fig7/{key}_K{k}.csv")


def rates_table(k):
    _, h, s, a = dataset(k)
    keys = MAIN if k == 10 else ("WMMSE100", "L10")
    rates, refs = {}, {}
    for key in keys:
        label = NAMES[key]
        refs[label] = per_k(key, k)
        if key in ("WMMSE100", "GR100"):
            folder = PREV / "solvers" / f"{label}_K{k}"
            meta = read_json(folder / "inputs.json")
            assert all(meta[name] == value for name, value in inputs(h, s, a).items())
            assert meta["max_iter"] == 100 and meta["maps"] == 100 and meta["fades"] == 10
            rows = []
            for sid in range(1000):
                with np.load(folder / f"{sid:04d}.npz") as data:
                    rows.append(data["rates"])
            rates[label] = np.stack(rows)
        else:
            rates[label] = np.load(OUT / f"fig5/{key}_K{k}.npy")
    raw, stats, audit = summarize(rates, a.numpy(), refs, k)
    for df in (raw, stats, audit):
        if "algorithm" in df:
            df["algorithm"] = df.algorithm.map({v: LABEL[key] for key, v in NAMES.items()})
            assert not df.algorithm.isna().any()
    save(raw, OUT / f"fig5/rates_K{k}.csv")
    save(stats, OUT / ("fig5/percentiles.csv" if k == 10 else "fig5/quintiles.csv"))
    save(audit, OUT / f"fig5/audit_K{k}.csv")
    print(stats.to_string(index=False))


def collate():
    frames = {"fig7": [], "main": []}
    ids = np.arange(1000)
    for k in KS:
        for group, labels in (("main", {key: LABEL[key] for key in MAIN}), ("fig7", TRANSFER)):
            for key, label in labels.items():
                name = "L10" if key == "fixed" else key
                fixed = group == "fig7" and key in ("fixed", "gat", "deepfp")
                if fixed and k != 50:
                    data = pd.read_csv(OUT / f"fig7/{name}_K{k}.csv", float_precision="round_trip")
                    assert data.K.eq(k).all() and data.train_K.eq(50).all() and data.algorithm.eq(label).all()
                    assert np.array_equal(data.sample_id, ids)
                    wsr = data.wsr.to_numpy()
                else:
                    wsr = per_k(name, k)
                assert np.isfinite(wsr).all() and len(wsr) == 1000 and min(wsr) >= 0
                frames[group].append(pd.DataFrame(dict(K=k, algorithm=label, sample_id=ids,
                    map_idx=ids//10, fade_idx=ids%10, wsr=wsr)))
    for group, blocks in frames.items():
        df = pd.concat(blocks, ignore_index=True)
        summary = df.groupby(["K", "algorithm"], sort=False).wsr.agg(
            n="size", mean_wsr="mean", std_wsr="std").reset_index()
        assert len(summary) == 25 and summary.n.eq(1000).all()
        save(df, OUT / group / "samples.csv")
        save(summary, OUT / ("compare_wsr.csv" if group == "main" else "fig7/summary.csv"))
    for k in (10, 30):
        rates_table(k)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("decision", "networks", "deepfp", "collate"))
    part = p.parse_args().part
    torch.set_num_threads(1)
    if part == "decision":
        decision()
    elif part == "collate":
        collate()
    else:
        infer(part)
