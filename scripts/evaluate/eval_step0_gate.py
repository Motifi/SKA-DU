"""Replay the R2 latency and R3 quality protocols on the one frozen Gate model."""
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import platform
import time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step0_gate import (
    FULL, GATE, OUT, RUN, paired_rows, paired_stats, write_json,
)
from cf_mimo.evaluation.supplement import check_and_score, count_params, head, load_method
from cf_mimo.paths import PROJECT_ROOT

if __package__:
    from . import r2_channels as channels, r3_robustness as csi
else:
    import r2_channels as channels
    import r3_robustness as csi


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify_reference():
    """Record the immutable inputs and verify the paper's per-sample rows."""
    sources = [FULL / name for name in ("best.pt", "latest.pt", "streams.json", "H_val_scaled.pt",
                                        "H_val_unscaled.pt", "train_log.csv", "timing.csv")]
    sources.extend(paper.quality("L10") / name for name in ("inputs.json", "samples.csv"))
    sources.extend(paper.OUT / name for name in (
        "table_II.csv", "fig8/inputs.csv", "fig8/summary.csv", "fig8/samples.csv", "fig9/samples.csv",
        "fig9/summary.csv", "fig9/networks/protocol.json", "main/samples.csv", "provenance.csv"))
    label = paper.LABEL["L10"]
    raw = read(paper.quality("L10") / "samples.csv")
    master = read(paper.OUT / "main/samples.csv")
    published = master[(master.algorithm == label) & (master.K == 30)]
    np.testing.assert_allclose(raw.wsr, published.wsr, rtol=0, atol=1e-10)
    audit = []
    hashes = read(paper.OUT / "fig8/inputs.csv").set_index(["sweep", "x"])
    for fig, keys in ((8, ["sweep", "x"]), (9, ["panel", "x_percent"])):
        folder = paper.OUT / f"fig{fig}"
        df = read(folder / "samples.csv")
        archive = read(folder / "summary.csv").set_index([*keys, "algorithm"])
        for point, ref in df[df.algorithm == label].groupby(keys):
            panel, x = point
            scores = ref[["wsr", "max_power", "leakage"]].to_numpy()
            stats = paired_stats(paired_rows(scores, ref))
            entry = archive.loc[(*point, label)]
            np.testing.assert_allclose([stats["full_mean"], stats["full_std"]],
                                       [entry.mean_wsr, entry.std_wsr], rtol=0, atol=1e-9)
            if fig == 9:
                path = csi.point_path(folder / "networks", panel, x)
                with np.load(path) as saved:
                    np.testing.assert_array_equal(ref.wsr.to_numpy(), saved["L10"][:, 0])
            else:
                actual = channels.NOMINAL if point == ("los", 0.) else point
                path = channels.path("gr", *actual)
                if hashes.loc[actual, "solver_sha256"] != paper.sha(path):
                    raise ValueError(f"Changed denominator at {point}")
                gr = read(path).gr100.mean()
                np.testing.assert_allclose([gr, 100 * ref.wsr.mean() / gr],
                                           [archive.loc[(*point, paper.LABEL["GR100"]), "mean_wsr"],
                                            entry.pct], rtol=0, atol=1e-9)
            sources.append(path)
            audit.append(dict(fig=fig, panel=panel, x=x if fig == 8 else x / 100, n=len(ref),
                              mean=ref.wsr.mean(), std=ref.wsr.std(), matched=True))
    manifest = {p.relative_to(PROJECT_ROOT).as_posix(): paper.sha(p) for p in dict.fromkeys(sources)}
    if (OUT / "sources.json").exists():
        if paper.read_json(OUT / "sources.json") != manifest:
            raise ValueError("Reference files have changed")
    else:
        pd.DataFrame(audit).to_csv(OUT / "source_audit.csv", index=False, mode="x")
        write_json(OUT / "sources.json", manifest)
    print(f"Matched {len(manifest)} input files and {len(audit)} Full coordinates", flush=True)


def verify_training():
    protocol = paper.read_json(OUT / "protocol.json")
    timing = read(RUN / "timing.csv")
    grad = read(RUN / "gradient_norm.csv")
    log = read(RUN / "train_log.csv")
    np.testing.assert_array_equal(grad.step, np.arange(1, 6001))
    np.testing.assert_array_equal(log.step, [1, *range(200, 6001, 200)])
    if not np.isfinite(grad.pre_clip_l2).all() or timing.steps_in_cycle.sum() != 6000:
        raise ValueError("Training did not finish cleanly")
    for item in ("H_val_scaled.pt", "H_val_unscaled.pt"):
        torch.testing.assert_close(torch.load(RUN / item, map_location="cpu"),
                                   torch.load(FULL / item, map_location="cpu"), rtol=0, atol=0)
    if paper.sha(RUN / "streams.json") != paper.sha(FULL / "streams.json"):
        raise ValueError("RNG stream mismatch")
    for name in ("latest.pt", "best.pt"):
        ck = torch.load(RUN / name, map_location="cpu", weights_only=False)
        state = ck["model_state_dict"]
        opt = ck["optimizer_state_dict"]
        if (ck["args"] != protocol["args"] or not all(k.startswith("v_sub_nets.") for k in state)
                or len(opt["state"]) != len(state) or ck["resumed_from"]
                or any(int(v["step"]) != ck["step"] for v in opt["state"].values())):
            raise ValueError("Unexpected checkpoint parameters, optimizer state or resume")
    if abs(log.val_wsr.max() - ck["best_val_wsr"]) > .000051:
        raise ValueError("Validation peak mismatch")
    return dict(**paper.read_json(OUT / "wall_time.json"),
                cycle_minutes=timing.wall_seconds.sum() / 60,
                full_cycle_minutes=read(FULL / "timing.csv").wall_seconds.sum() / 60,
                train_steps=int(grad.step.max()), peak_step=int(ck["step"]),
                peak_validation=ck["best_val_wsr"], end_validation=log.val_wsr.iloc[-1],
                optimizer_tensors=len(opt["state"]), matched_validation_tensors=2,
                streams_sha256=paper.sha(RUN / "streams.json"))


def benchmark(cf, h, s, a, meta):
    rows = []
    for device in ("cpu", "cuda"):
        hp = (h[:20] * (1 / math.sqrt(cf.noise_power))).to(device)
        sp, ap = s[:20].to(device), a[:20].to(device)
        for key, root in (("L10", FULL.parents[2]), (GATE, OUT / "runs")):
            model, info = load_method(key, cf, root, device)
            if info["sha256"] != meta[key]["sha256"]:
                raise ValueError("Timing checkpoint mismatch")

            def call(i):
                return head(key, model, hp[i:i+1], sp[i:i+1], ap[i:i+1], cf.P_max)

            call(0)
            beams, times = [], []
            for i in range(20):
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter_ns()
                beam = call(i)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter_ns() - start) / 1e6)
                beams.append(beam)
            w, p, leak = check_and_score(cf, h[:20].to(device), sp, ap, torch.cat(beams))
            rows.extend(dict(device=device, method=key, sample_id=i, ms=ms, wsr=float(w[i]),
                             max_power=float(p[i]), leakage=float(leak[i]))
                        for i, ms in enumerate(times))
            print(device, key, f"{np.mean(times):.4f} ms", flush=True)
    return pd.DataFrame(rows)


def physical_scores(model, cf, h, s, a):
    # Identical batch boundaries and unscaled-channel score to R3 Fig. 8.
    results = []
    for i in range(0, 1000, 10):
        hb, sb, ab = (t[i:i+10].cuda() for t in (h, s, a))
        v = head(GATE, model, hb * (1 / math.sqrt(cf.noise_power)), sb, ab, cf.P_max)
        results.append(torch.stack(check_and_score(cf, hb, sb, ab, v), 1).cpu().numpy())
    return np.concatenate(results)


def sweep_channels(model, nominal):
    source = paper.OUT / "fig8"
    evidence = read(source / "inputs.csv").set_index(["sweep", "x"])
    baseline = read(source / "samples.csv")
    baseline = baseline[baseline.algorithm == paper.LABEL["L10"]].groupby(["sweep", "x"])
    archived = read(source / "summary.csv").set_index(["sweep", "x", "algorithm"])
    blocks, audit, stats = [], [], []
    for panel, x in channels.POINTS:
        point = (panel, x)
        actual = channels.NOMINAL if point == ("los", 0.) else point
        cf, h, s, a = channels.data(panel, x)
        hashes = paper.inputs(h, s, a)
        if any(evidence.loc[actual, k] != v for k, v in hashes.items()):
            raise ValueError(f"Changed Fig. 8 input at {point}")
        audit.append(dict(panel=panel, x=x, **hashes))
        values = nominal if actual == channels.NOMINAL else physical_scores(model, cf, h, s, a)
        rows = paired_rows(values, baseline.get_group(point)).assign(panel=panel, x=x)
        metrics = paired_stats(rows)
        gr = archived.loc[(*point, paper.LABEL["GR100"]), "mean_wsr"]
        full = archived.loc[(*point, paper.LABEL["L10"])]
        np.testing.assert_allclose([metrics["full_mean"], metrics["full_std"]],
                                   [full.mean_wsr, full.std_wsr], atol=1e-9, rtol=0)
        stats.append(dict(panel=panel, x=x, **metrics, gr100=gr, full_pct=full.pct,
                          pct=100 * metrics["mean_wsr"] / gr, delta_pp=100 * metrics["delta"] / gr))
        blocks.append(rows)
        print("Fig.8", panel, x, round(metrics["mean_wsr"], 5), round(metrics["delta"], 5), flush=True)
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(stats), pd.DataFrame(audit)


def sweep_csi(model, cf, h):
    source = paper.OUT / "fig9"
    protocol = paper.read_json(source / "networks/protocol.json")
    if (protocol["mask_seed"] != csi.MASK_SEED or protocol["channels"] != channels.digest(h)
            or protocol["dtype"] != "torch.complex64"):
        raise ValueError("Fig. 9 protocol drift")
    true = h.cuda() * (1 / math.sqrt(cf.noise_power))
    support = csi.associate(cf, true, False)
    baseline = read(source / "samples.csv")
    baseline = baseline[baseline.algorithm == paper.LABEL["L10"]].groupby(["panel", "x_percent"])
    blocks, stats, audit = [], [], []
    for panel, level, estimate in csi.corruptions(true, support):
        association = csi.associate(cf, estimate, False) if level else support
        masks = dict(drop=csi.packed(estimate == 0), support=csi.packed(association > .5))
        with np.load(csi.point_path(source / "networks", panel, level)) as saved:
            for key, mask in masks.items():
                np.testing.assert_array_equal(mask, saved[key])
            historic = saved["L10"][:, 0]
        values = csi.point_metrics(paper, cf, true, estimate, association, {GATE: model}, GATE)
        for label in (csi.PANELS if not level else (panel,)):
            ref = baseline.get_group((label, level))
            np.testing.assert_array_equal(ref.wsr.to_numpy(), historic)
            rows = paired_rows(values, ref).assign(panel=label, x=level / 100)
            metrics = paired_stats(rows)
            blocks.append(rows)
            stats.append(dict(panel=label, x=level / 100, **metrics))
            audit.append(dict(panel=label, x=level / 100, **{
                key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in masks.items()}))
            print("Fig.9", label, level, round(metrics["mean_wsr"], 5),
                  round(metrics["delta"], 5), flush=True)
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(stats), pd.DataFrame(audit)


@torch.inference_mode()
def main():
    if PROJECT_ROOT != Path.cwd():
        raise ValueError("Use this checkout's src")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_reference()
    train = verify_training()
    config = paper.read_json(OUT / "protocol.json")
    cf, h, s, a = channels.base()
    if paper.inputs(h, s, a) != config["test"]:
        raise ValueError("Different test set")
    model, info = load_method(GATE, cf, OUT / "runs", "cuda")
    active, total = count_params(GATE, model)
    if active != total or active != 1058670:
        raise ValueError("Unexpected parameter count")
    before = csi.fingerprint(model)
    metadata = dict(training=train, gate=info, active=active, registered=total,
                    model_fingerprint=before, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    cpu=platform.processor(), start=datetime.now(timezone.utc).isoformat(),
                    torch_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    omp=os.environ["OMP_NUM_THREADS"], mkl=os.environ["MKL_NUM_THREADS"],
                    batch=1, warmup=1, timed=20, cuda_sync="before and after",
                    mask_seed=csi.MASK_SEED, aoa_seed=12345, topology_seed=42, fade_offset=10000)
    dest = OUT / "evaluation"
    dest.mkdir(exist_ok=False)
    latency = benchmark(cf, h, s, a, {"L10": config["full"], GATE: info})
    latency.to_csv(dest / "latency_samples.csv", index=False)
    latency.groupby(["method", "device"]).ms.agg(["size", "mean", "std", "median", "min", "max"]
                                                 ).reset_index().to_csv(dest / "latency.csv", index=False)
    nominal = physical_scores(model, cf, h, s, a)
    ref = read(paper.quality("L10") / "samples.csv")
    rows = paired_rows(nominal, ref)
    rows.to_csv(dest / "nominal.csv", index=False)
    metadata["nominal"] = paired_stats(rows)
    print("K=30", metadata["nominal"], flush=True)
    for fig, func, args in ((8, sweep_channels, (model, nominal)), (9, sweep_csi, (model, cf, h))):
        detailed, stats, audit = func(*args)
        for suffix, frame in (("samples", detailed), ("summary", stats), ("inputs", audit)):
            frame.to_csv(dest / f"fig{fig}_{suffix}.csv", index=False)
    if before != csi.fingerprint(model) or paper.sha(RUN / "best.pt") != info["sha256"]:
        raise ValueError("Model changed during evaluation")
    metadata["end"] = datetime.now(timezone.utc).isoformat()
    write_json(dest / "metrics.json", metadata)


if __name__ == "__main__":
    main()
