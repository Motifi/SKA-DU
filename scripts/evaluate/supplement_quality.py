"""Run one 100 x 10 test per method. Reuse the same SKA-DU row at C=24."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.supplement import (
    R2_GRAPH as GRAPH, KS, check_and_score, count_params, head, load_method, methods, samples,
)
from cf_mimo.models.supplement import R2_VARIANTS


def available(k):
    return methods(k) + R2_VARIANTS + (("C4", "C12", "C16") if k == 30 else ())


@torch.inference_mode()
def evaluate(key, cf, h, s, a, args, hashes):
    model, meta = load_method(key, cf, args.root, args.device)
    active, total = count_params(key, model)
    if key in ("direct", "residual", "deepfp_large", "gat") and abs(active / 568632 - 1) > .1:
        raise ValueError((key, active))
    rows = []
    for start in range(0, 1000, 10):
        hb, sb, ab = [x[start:start+10].to(args.device) for x in (h, s, a)]
        scaled = hb * (1 / math.sqrt(cf.noise_power))
        v = head(key, model, scaled, sb, ab, cf.P_max)
        wsr, power, leak = check_and_score(cf, hb, sb, ab, v)
        if key in GRAPH:
            mask = model.last_edge_mask.bool()
            if (sb.bool() & ~mask).any():
                raise ValueError("Missing service edges")
            if key == "C0" and not torch.equal(mask, sb.bool()):
                raise ValueError("Serving-only mismatch")
            if key == "C50" and not mask.all():
                raise ValueError("Dense graph mismatch")
            edges = mask.sum((1, 2)).cpu().numpy()
        else:
            edges = np.full(10, np.nan)
        ids = np.arange(start, start + 10)
        rows.append(pd.DataFrame(dict(method=key, K=cf.K, sample_id=ids, map_idx=ids//10,
            fade_idx=ids%10, wsr=wsr.cpu().numpy(), max_power=power.cpu().numpy(),
            leakage=leak.cpu().numpy(), edges=edges, serving=sb.sum((1, 2)).cpu().numpy())))
    df = pd.concat(rows, ignore_index=True)
    meta.update(K=cf.K, method=key, active=active, registered=total, **hashes)
    path = args.output / f"{key}_K{cf.K}"
    path.mkdir(exist_ok=False)
    df.to_csv(path / "samples.csv", index=False)
    (path / "inputs.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{key} K={cf.K}: {df.wsr.mean():.6f} ± {df.wsr.std():.6f}, "
          f"power={df.max_power.max():.8f}, active={active}, edges={df.edges.mean()}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--K", type=int, nargs="+", default=KS, choices=KS)
    p.add_argument("--methods", nargs="+", choices=available(30))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    for k in args.K:
        cf, h, s, a = samples(k)
        hashes = {name: hashlib.sha256(x.numpy().tobytes()).hexdigest()
                  for name, x in zip(("channels", "supports", "weights"), (h, s, a))}
        for key in (args.methods or methods(k)):
            if key not in available(k):
                raise ValueError((key, k))
            evaluate(key, cf, h, s, a, args, hashes)


if __name__ == "__main__":
    main()
