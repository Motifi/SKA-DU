"""Replay the archived, scaled-channel Fig. 9 protocol with R3 beamformers.

Run --part solvers, networks and deepfp independently, followed by --part
collate.  Each inference part stores the 21 unique points, including only one
drop-free point.  The two panels share that observation in the final tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.supplement import head, load_method, samples
from cf_mimo.evaluation.util import _prepare_weights, build_topk_association_batch
from cf_mimo.paths import RESULTS_ROOT
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B, cal_weighted_sum_rate

if __package__:
    from . import imperfect_csi_wmmse_baselines as archive
else:
    import imperfect_csi_wmmse_baselines as archive


HISTORY = RESULTS_ROOT / "baseline_v3"
WITNESS = RESULTS_ROOT / "tcom_supplement_20261208" / "quality" / "deepfp_K30"
PARTS = {"solvers": ("WMMSE5", "GR100"), "networks": ("L10", "gat"), "deepfp": ("deepfp",)}
SOLVERS = {"WMMSE5": ("WMMSE", 5), "GR100": ("G_R_WMMSE", 100)}
PANELS = ("random", "targeted")
LEVELS = tuple(range(0, 101, 10))
MASK_SEED = 42 + 99 + 10_000
COUNT = 1000


def corruptions(h_true, s_true):
    """Replay one full-size draw per nonzero ratio on a private device RNG."""
    rng = torch.Generator(device=h_true.device).manual_seed(MASK_SEED)
    b, m, _, k = h_true.shape
    yield "random", 0, h_true
    for x in LEVELS[1:]:
        draw = torch.rand((b, m, 1, k), device=h_true.device, generator=rng)
        drop = (s_true <= .5).unsqueeze(2) & (draw < x / 100)
        yield "random", x, h_true.masked_fill(drop, 0.)
    for x in LEVELS[1:]:
        # The archived targeted rule ranks all M*N*K complex coefficients
        # within each sample, including the coefficients of serving APs.
        yield "targeted", x, archive.apply_targeted_complete_csi_drop(h_true, x / 100)


def associate(cf, h_est, solver):
    if solver:
        return archive.build_topk_association_batched(h_est, cf.AP_limit, cf.UE_limit)
    # Preserve the historical tie breaking when many masked gains are zero.
    return build_topk_association_batch(h_est, cf)


def solve(key, cf, h_est, s_est, alpha_est):
    fn = archive.wmmse_jt_batched if key == "WMMSE5" else archive.grwmmse_parallel_batched
    extras = {} if key == "WMMSE5" else dict(beta=.7, beta_decay=.1)
    v, _ = fn(h_est, s_est, cf.P_max, 1., SOLVERS[key][1], user_weights=alpha_est,
              delta=1e-6, eigh_impl="real8", **extras)
    return _per_ap_leq_norm_B(_mask_by_S_B(v, s_est), cf.P_max)


def score(cf, h_true, s_est, v):
    """Validate before applying the rate head's internal S mask."""
    if v.shape != h_true.shape or not torch.is_complex(v):
        raise ValueError("Unexpected beam shape or dtype")
    power = v.abs().square().sum((2, 3)).amax(1)
    leakage = (v * (1. - s_est.unsqueeze(2))).abs().flatten(1).amax(1)
    alpha_true = _prepare_weights(h_true).to(h_true.real.dtype)
    wsr = cal_weighted_sum_rate(cf, h_true, v, s_est, alpha=alpha_true, noise_power=1.).sum(1)
    metrics = torch.stack((wsr, power, leakage), dim=1).double().cpu().numpy()
    if (not np.isfinite(metrics).all() or (metrics[:, 0] < 0).any()
            or metrics[:, 1].max() > cf.P_max * (1 + 1e-5) or metrics[:, 2].max() != 0):
        raise ValueError("Nonfinite score, invalid power or support leakage")
    return metrics


def fingerprint(model):
    """Include the initialization mode, which is not part of a state dict."""
    digest = hashlib.sha256()
    digest.update(repr((type(model).__qualname__, getattr(model, "init_mode", None))).encode())
    for key, value in sorted(model.state_dict().items()):
        digest.update(repr((key, value.shape, value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def point_metrics(api, cf, h_true, h_est, s_est, models, key):
    chunk = COUNT if key in SOLVERS else 32
    rows = []
    for start in range(0, len(h_true), chunk):
        sl = slice(start, start + chunk)
        h, s = h_est[sl], s_est[sl]
        alpha = _prepare_weights(h).to(h.real.dtype)
        if key in SOLVERS:
            v = solve(key, cf, h, s, alpha)
        elif key == "witness":
            v = head("deepfp", models[key], h, s, alpha, cf.P_max)
        else:
            v = api.predict(key, models[key], h, s, alpha, cf, start)
        rows.append(score(cf, h_true[sl], s, v))
    return np.concatenate(rows)


def point_path(folder, panel, x):
    return folder / f"{panel if x else 'random'}_{x:03d}.npz"


def packed(mask):
    return np.packbits(mask.cpu().numpy(), axis=None)


@torch.inference_mode()
def evaluate(api, part):
    folder = api.OUT / "fig9" / part
    folder.mkdir(parents=True, exist_ok=True)
    cf, raw, _, _ = samples(30)
    original = json.loads((WITNESS / "inputs.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
    if digest != original["channels"] or raw.shape != (COUNT, 50, 4, 30):
        raise ValueError("K=30 channels differ from the verified 100 x 10 panel")
    solver = part == "solvers"
    # Solvers scaled in complex128. The archived networks scaled in complex64.
    dtype = torch.complex128 if solver else torch.complex64
    h_true = raw.to("cuda", dtype=dtype) * (1. / math.sqrt(cf.noise_power))
    s_true = associate(cf, h_true, solver)
    models = {key: api.load_net(key, 30, "cuda") for key in PARTS[part] if key not in SOLVERS}
    if part == "deepfp":
        models["witness"], meta = load_method("deepfp", cf, None, "cuda")
        if meta["sha256"] != original["sha256"] or models["witness"].init_mode != "mrt":
            raise ValueError("Archived MRT-start DeepFP witness changed")
    states = {key: fingerprint(model) for key, model in models.items()}
    duplicate = part == "deepfp" and states["deepfp"] == states["witness"]
    info = dict(part=part, dtype=str(dtype), mask_seed=MASK_SEED, channels=digest,
                model_fingerprints=states, archived_deepfp=original["sha256"],
                initialization={key: getattr(model, "init_mode", None) for key, model in models.items()},
                reuse_witness=duplicate, torch=torch.__version__,
                samples=COUNT, topology_seed=42, maps=100, fades=10,
                scoring="scaled true channel, true weights, estimated association, noise=1")
    protocol = folder / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf-8")) != info:
        raise ValueError(f"Incompatible saved run in {folder}")
    protocol.write_text(json.dumps(info, indent=2), encoding="utf-8")

    for panel, x, h_est in corruptions(h_true, s_true):
        # Iterate even over completed points to advance the mask RNG correctly.
        path = point_path(folder, panel, x)
        if path.is_file():
            continue
        cached = point_path(api.OUT / "fig9" / "networks", panel, x)
        if part == "deepfp" and cached.exists():
            # Reuse the exact c64 association (including zero-gain tie breaking)
            # only after matching both the raw input and the entire drop mask.
            other = json.loads((cached.parent / "protocol.json").read_text(encoding="utf-8"))
            assert (other["channels"], other["dtype"]) == (digest, str(dtype))
            with np.load(cached) as point:
                np.testing.assert_array_equal(point["drop"], packed(h_est == 0))
                keep = np.unpackbits(point["support"], count=s_true.numel())
                s_est = torch.from_numpy(keep.reshape(s_true.shape)).to(s_true)
        else:
            s_est = associate(cf, h_est, solver) if x else s_true
        data = {key: point_metrics(api, cf, h_true, h_est, s_est, models, key)
                for key in PARTS[part]}
        if part == "deepfp":
            data["witness"] = (data["deepfp"] if duplicate else
                               point_metrics(api, cf, h_true, h_est, s_est, models, "witness"))
        trace = {key: round(float(values[:, 0].mean()), 6) for key, values in data.items()}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data, drop=packed(h_est == 0), support=packed(s_est > .5))
        tmp.replace(path)
        print(part, panel, x, trace, flush=True)


def historical_deepfp(panel, x):
    stem = "random_interference" if panel == "random" else "targeted_complete"
    path = HISTORY / f"imperfect_csi_{panel}_details" / f"{stem}_drop_{x/100:.2f}.csv"
    table = pd.read_csv(path).sort_values("idx")
    if not np.array_equal(table.idx, np.arange(COUNT)) or not np.isfinite(table.DEEPFP_CF).all():
        raise ValueError(f"Bad historical witness: {path}")
    return table.DEEPFP_CF.to_numpy()


def sample_frame(panel, x, label, values):
    if (values.shape != (COUNT, 3) or not np.isfinite(values).all() or (values < 0).any()
            or values[:, 1].max() > .200002 or values[:, 2].max() != 0):
        raise ValueError((panel, x, label, "invalid sample block"))
    ids = np.arange(COUNT)
    return pd.DataFrame(dict(panel=panel, x_percent=x, algorithm=label, sample_id=ids,
                             map_idx=ids//10, fade_idx=ids%10, wsr=values[:, 0],
                             max_power=values[:, 1], leakage=values[:, 2]))


def historical_stats(panel, x, key, data, ref):
    metric = SOLVERS[key][0]
    entry = ref[panel][f"{x/100:.1f}"] if x else ref["drop0"]
    if entry["n"] != len(data):
        raise ValueError("Reference panel size changed")
    # The old JSON used np.std with ddof=0. All R3 tables use ddof=1.
    old_mean = entry[metric + "_mean"]
    old_std = entry[metric + "_std"] * math.sqrt(len(data) / (len(data) - 1))
    return dict(panel=panel, x_percent=x, key=key, historical_mean=old_mean,
                historical_sample_std=old_std, mean_delta=data.mean()-old_mean,
                sample_std_delta=data.std(ddof=1)-old_std)


def mismatches(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


def collate(api):
    folder = api.OUT / "fig9"
    ref = json.loads((HISTORY / "imperfect_csi_wmmse_baselines.json").read_text(encoding="utf-8"))
    protocols = {part: json.loads((folder / part / "protocol.json").read_text(encoding="utf-8"))
                 for part in PARTS}
    if len({p["channels"] for p in protocols.values()}) != 1:
        raise ValueError("Fig. 9 components used different channels")
    blocks, checks, witness, masks = [], [], [], []
    for panel in PANELS:
        for x in LEVELS:
            evidence = {}
            for part, keys in PARTS.items():
                with np.load(point_path(folder / part, panel, x)) as point:
                    evidence[part] = (point["drop"], point["support"])
                    for key in keys:
                        block = sample_frame(panel, x, api.LABEL[key], point[key])
                        blocks.append(block)
                        if key in SOLVERS:
                            checks.append(historical_stats(panel, x, key, block.wsr.to_numpy(), ref))
                    if part == "deepfp":
                        old = historical_deepfp(panel, x)
                        new = sample_frame(panel, x, "witness", point["witness"]).wsr.to_numpy()
                        witness.append(pd.DataFrame(dict(panel=panel, x_percent=x,
                            sample_id=np.arange(COUNT), archived_wsr=old, replay_wsr=new,
                            delta=new-old, abs_delta=abs(new-old))))
            d, s = evidence["networks"]
            if any(not np.array_equal(a, b) for a, b in zip((d, s), evidence["deepfp"])):
                raise ValueError(f"Different learned inputs at {panel} {x}%")
            d128, s128 = evidence["solvers"]
            masks.append(dict(panel=panel, x_percent=x, dropped_c64=int(np.unpackbits(d).sum()),
                              dropped_c128=int(np.unpackbits(d128).sum()),
                              coefficient_mask_disagreements=mismatches(d, d128),
                              support_disagreements=mismatches(s, s128)))
    samples_all = pd.concat(blocks, ignore_index=True)
    summary = samples_all.groupby(["panel", "x_percent", "algorithm"], sort=False).agg(
        n=("wsr", "size"), mean_wsr=("wsr", "mean"), std_wsr=("wsr", "std")).reset_index()
    if len(summary) != 110 or not summary.n.eq(COUNT).all():
        raise ValueError("Incomplete Fig. 9 grid")
    audit = pd.DataFrame(checks)
    comparison = pd.concat(witness, ignore_index=True)
    details = comparison.groupby(["panel", "x_percent"], sort=False).agg(
        n=("delta", "size"), mean_delta=("delta", "mean"), mae=("abs_delta", "mean"),
        p95=("abs_delta", lambda x: x.quantile(.95)), max_abs_delta=("abs_delta", "max")).reset_index()
    for name, table in (("solver_history", audit), ("deepfp_witness_samples", comparison),
                        ("deepfp_witness", details), ("mask_audit", pd.DataFrame(masks))):
        table.to_csv(folder / f"{name}.csv", index=False)
    err = audit[["mean_delta", "sample_std_delta"]].abs().max()
    print("Max solver differences", err.to_dict(), flush=True)
    print("MRT DeepFP witness", details.to_string(index=False), flush=True)
    if not np.isfinite(err).all() or err.max() > 1e-5:
        raise ValueError("Solver history mismatch, see solver_history.csv")
    # A handful of tied associations can affect individual rows. A widespread
    # shift on the stochastic panel is a failed random-mask replay.
    if details.loc[details.panel == "random", "p95"].max() > .05:
        raise ValueError("Random-mask witness mismatch, see deepfp_witness_samples.csv")
    samples_all.to_csv(folder / "samples.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)


def main():
    from cf_mimo.evaluation import final_r3 as api
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=(*PARTS, "collate"), required=True)
    args = parser.parse_args()
    if args.part == "collate":
        collate(api)
    else:
        evaluate(api, args.part)


if __name__ == "__main__":
    main()
