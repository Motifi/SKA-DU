"""Independent replay checks for the TCOM supplement, after timing has stopped."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.supplement import KS, head, load_method, methods, samples
from cf_mimo.models.supplement import VARIANTS
from cf_mimo.paths import RESULTS_ROOT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validation_and_training(root, output):
    provenance = pd.read_csv(output / "provenance.csv")
    rows = []
    for k in KS:
        rng = random.Random(42)
        streams = []
        for _ in range(5):
            cycles = [dict(maps=[rng.randint(0, 10**9) for _ in range(200)],
                           fade_bases=[rng.randint(0, 10**9) for _ in range(200)])
                      for _ in range(5)]
            streams.append(cycles)
        sampler, validation = set(), set()
        panel = provenance[(provenance.K == k) & provenance.checkpoint.notna()]
        for r in panel.itertuples():
            folder = Path(r.checkpoint).parent
            if r.method in VARIANTS:
                if not folder.is_relative_to(root.resolve()):
                    raise ValueError(folder)
                meta = json.loads((folder / "streams.json").read_text())
                if meta["cycles"] != streams[KS.index(k)] or meta["witnesses"] == 0:
                    raise ValueError(f"Bad training stream: {folder}")
                sampler.add(meta["sampler_state"])
            maps = {m for c in streams[0 if r.method.startswith("deepfp") else KS.index(k)]
                    for m in c["maps"]}
            if maps & (set(range(42, 142)) | set(range(1_000_000, 1_000_100))):
                raise ValueError("Reconstructed training and held-out topology seeds overlap")
            val = torch.load(folder / "H_val_unscaled.pt", map_location="cpu", weights_only=True)
            if val.shape != (300, 50, 4, k):
                raise ValueError(f"Unexpected validation set: {folder}")
            val_hash = digest(val.numpy().tobytes())
            validation.add(val_hash)
            log = pd.read_csv(folder / "train_log.csv")
            if (log.step.iloc[-1] != 6000 or not np.isfinite(log.val_wsr).all()
                    or abs(log.val_wsr.max() - r.validation) > .00006
                    or abs(log.loc[log.step == r.best_step, "val_wsr"].item() - r.validation) > .00006):
                raise ValueError(f"Invalid best step: {folder}")
            rows.append(dict(K=k, method=r.method, step=int(r.best_step),
                             best_validation=r.validation, validation_hash=val_hash,
                             training_topologies=len(maps), held_out_overlap=0))
        if len(validation) != 1 or len(sampler) != 1:
            raise ValueError((k, validation, sampler))
    pd.DataFrame(rows).to_csv(output / "validation_audit.csv", index=False)


def reference_wsr(h, v, weights, noise):
    # Direct coherent JT sum, with the desired diagonal removed before
    # accumulating interference. Independent of Torch's evaluation helpers.
    h = np.asarray(h, dtype=np.complex128)
    v = np.asarray(v, dtype=np.complex128)
    g = np.einsum("bmnk,bmnj->bkj", h.conj(), v)
    power = np.abs(g)**2
    ii = np.arange(power.shape[1])
    desired = power[:, ii, ii].copy()
    power[:, ii, ii] = 0.
    return np.sum(weights * np.log2(1 + desired / (noise + 1e-20 + power.sum(axis=2))), axis=1)


@torch.inference_mode()
def replay(root, output):
    frame = pd.read_csv(output / "samples.csv")
    raw = pd.read_csv(RESULTS_ROOT / "baseline_v3" / "detailed_wsr_per_sample_allK.csv")
    historical, replayed = [], []
    for k in KS:
        cf, h, s, a = samples(k)
        for key, name in (("ska", "AS-DUGNN"), ("WMMSE", "WMMSE"), ("G-R-WMMSE", "G-R-WMMSE")):
            prev = raw[(raw.K == k) & (raw.Algorithm == "TopK Association + " + name)]
            data = frame[(frame.K == k) & (frame.method == key) & frame.budget.isin([0, 100])]
            pair = data.merge(prev, on=["K", "sample_id", "map_idx", "fade_idx"], validate="one_to_one")
            if len(pair) != 1000:
                raise ValueError((key, k))
            historical.append(dict(method=key, K=k, new_mean=pair.wsr.mean(), old_mean=pair.WSR.mean(),
                                   max_abs_delta=(pair.wsr - pair.WSR).abs().max()))
        for key in ("G-R-WMMSE", "WMMSE"):
            folder = output / "solvers" / f"{key}_K{k}"
            data = frame.query("method == @key and K == @k and budget == 100").sort_values("sample_id")
            scores = []
            for i, weights in enumerate(a.numpy().astype(float)):
                with np.load(folder / f"{i:04d}.npz") as f:
                    if f["max_power"].item() > .2000002 or f["leak"].item() > 1e-10:
                        raise ValueError((key, k, i))
                    scores.append(np.sum(weights * f["rates"]))
            delta = np.abs(data.wsr.to_numpy() - scores)
            if not np.allclose(delta, 0., atol=1e-10):
                raise ValueError((key, k, delta.max()))
            replayed.append(dict(method=key, K=k, n=len(delta), max_abs_delta=delta.max(),
                                 check="saved per-user rates times alpha"))
        if k != 30:
            continue
        for key in methods(k):
            model, _ = load_method(key, cf, root, "cuda")
            data = frame.query("method == @key and K == @k").set_index("sample_id")
            errors = []
            for start in (0, 490, 990):
                sl = slice(start, start + 10)
                scaled = h[sl].cuda() * (1. / np.sqrt(cf.noise_power))
                v = head(key, model, scaled, s[sl].cuda(), a[sl].cuda(), cf.P_max).cpu().numpy()
                score = reference_wsr(h[sl].numpy(), v, a[sl].numpy(), cf.noise_power)
                errors.extend(np.abs(score - data.loc[np.arange(start, start+10), "wsr"].to_numpy()))
            replayed.append(dict(method=key, K=k, n=len(errors), max_abs_delta=max(errors),
                                 check="independent complex128 JT sum from beams"))
    pd.DataFrame(historical).to_csv(output / "historical_audit.csv", index=False)
    checks = pd.DataFrame(replayed)
    checks.to_csv(output / "replay_audit.csv", index=False)
    print(checks.groupby("check").max_abs_delta.max().to_string())
    if not np.isfinite(checks.max_abs_delta).all():
        raise ValueError("Nonfinite reference scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    validation_and_training(args.root, args.output)
    replay(args.root, args.output)
