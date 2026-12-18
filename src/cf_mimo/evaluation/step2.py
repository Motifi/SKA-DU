"""Step 2 experiment identity, data integrity and independent output paths."""
from argparse import Namespace
from pathlib import Path
import pandas as pd
import torch

from cf_mimo.evaluation.final_r2 import ROOT as R2_RUNS, quality
from cf_mimo.evaluation.final_r3 import KS, dataset, inputs, read_json, sha
from cf_mimo.evaluation.step1 import OUT as S1, S0, read, verify_step0, write_json, write_csv
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.models.supplement import COMPACT, build_variant
from cf_mimo.paths import PROJECT_ROOT

OUT = S1.parent / "step2_main_and_ablation"
LOCK = OUT / "selected_config.json"
DEPTHS = (1, 2, 4, 5, 6, 8, 10)
ARMS = ("no_curvature", "no_damping", "no_gradient", "no_ds", "with_uw")
DEPTH = [(l, 30, "full") for l in DEPTHS]
LOAD = [(10, k, "full") for k in KS if k != 30]
ABLATE = [(4, 30, a) for a in ARMS] + [(10, 30, "no_ds")]
JOBS = DEPTH + LOAD + ABLATE
REUSE = [(4, 30, "full"), (10, 30, "full")]
BASES = ("WMMSE100", "WMMSE5", "GR100", "GR10", "gat", "deepfp", "deepfp_large", "rzf")
GRID = (1, 2, 3, 5, 10, 20, 50, 100)
EXTRA = tuple(f"{s}{n}" for s in ("WMMSE", "GR") for n in GRID if f"{s}{n}" not in BASES)
ORIGINAL = ("ska", "L10")
SKA = "SKA-DGU"


def save(frame, path):
    """Resume without mutating already published data."""
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(path)
    if path.exists():
        pd.testing.assert_frame_equal(read(path), frame.reset_index(drop=True),
                                      rtol=1e-12, atol=1e-10, check_dtype=False)
    else:
        write_csv(path, frame)


def record(data, path):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Stale record: {path}")
    else:
        write_json(path, data)


def name(job):
    l, k, arm = job
    return f"L{l}_K{k}" + ("" if arm == "full" else "_" + arm)


def relative(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def path_for(job, c):
    l, k, _ = job
    root = S1 / f"runs/L{l}_C{c}" if job in REUSE else OUT / "runs" / name(job)
    return root / "run_1" / f"M50_K{k}"


def freeze_check():
    verify_step0()
    paths = {S1 / p: h for p, h in read_json(S1 / "manifest.json")["outputs"].items()}
    paths.update({PROJECT_ROOT / p: h for p, h in read_json(S0 / "sources.json").items()})
    for p, h in paths.items():
        if sha(p) != h:
            raise ValueError(f"Source modified: {p}")
    return len(paths)


def panel(k):
    data = dataset(k)
    if k == 30 and inputs(*data[1:]) != read_json(S1 / "summary.json")["test"]:
        raise ValueError("Step 1 input mismatch")
    return data


def choose(a, c):
    def ratio(frame, l, budget):
        sub = frame[frame.depth == l].set_index("C")
        return sub.loc[budget, "mean_wsr"] / sub.loc[50, "mean_wsr"]
    for b in (8, 12, 16):
        if b not in c.loc[c.depth == 10, "C"].values:
            raise ValueError(f"Missing 10-layer panel C={b}")
        x, y = ratio(a, 4, b), ratio(c, 10, b)
        if y >= .99 and (b == 8 or x >= .99):
            return int(b), {"L4": 100*x, "L10": 100*y}
    raise ValueError("No qualifying budget")


def select():
    if LOCK.exists():
        return read_json(LOCK)
    freeze_check()
    c, retention = choose(read(S1 / "table_1a.csv"), read(S1 / "table_1c.csv"))
    data = panel(30)
    for l, k, arm in REUSE:
        from cf_mimo.evaluation.step1 import load_checked
        load_checked(data[0], l, c, "dual", "cpu")
    reused = {name(j): relative(path_for(j, c) / "best.pt") for j in REUSE}
    new = {name(j): relative(path_for(j, c) / "best.pt") for j in JOBS if j not in REUSE}
    baselines = {}
    for key in ("gat", "deepfp", "deepfp_large"):
        for k in KS if key != "deepfp_large" else [30]:
            if not (quality(key, k) / "inputs.json").is_file():
                continue
            meta = read_json(quality(key, k) / "inputs.json")
            p = Path(meta["checkpoint"])
            if sha(p) != meta["sha256"]:
                raise ValueError(p)
            baselines[f"{key}_K{k}"] = relative(p)
    cfg = dict(C_STAR=c, C_h=c, C_eff=c, graph_rule="dual", variant=COMPACT,
               model="SKA-DGU", component="full", neural_uw=False, seed=42,
               retention_pct=retention, test_K30=inputs(*data[1:]), path_root="repository",
               checkpoints={**reused, **new}, reused_checkpoints=reused, new_checkpoints=new,
               baseline_checkpoints=baselines, main_checkpoint=reused["L10_K30"],
               checkpoint_sha256={n: sha(PROJECT_ROOT/p) for n,p in reused.items()},
               step1_manifest=sha(S1 / "manifest.json"), complete=False)
    write_json(LOCK, cfg)
    return cfg


def folder(job):
    cfg = read_json(LOCK)
    path = path_for(job, cfg["C_STAR"])
    if relative(path / "best.pt") != cfg["checkpoints"][name(job)]:
        raise ValueError("Unexpected path")
    return path


def args_for(job):
    l, k, arm = job
    cfg = read_json(LOCK)
    args = Namespace(**read_json(S0 / "protocol.json")["args"])
    args.run_dir = str(folder(job).parent)
    args.n_layers = args.graph_refresh_every = l
    args.K_list = [k]
    args.variant = COMPACT
    args.graph_budget, args.graph_rule = cfg["C_STAR"], "dual"
    if job not in REUSE:
        args.component = arm
        if arm == "no_ds":
            args.deep_supervision_weight = 0.
    return args


def witness(k):
    return R2_RUNS / "L10" / "run_1" / f"M50_K{k}"


def params(model, job):
    l, k, arm = job
    expected = (142158 if arm == "with_uw" else 105867) * l
    if (count_params(COMPACT, model) != (expected, expected)
            or model.component != arm or model.graph_budget != read_json(LOCK)["C_STAR"]
            or model.graph_rule != "dual" or model.n_layers != l
            or model.deep_supervision_weight != (0. if arm == "no_ds" else .3)):
        raise ValueError(f"Wrong architecture: {job}")
    return expected


def effective_params(model, job):
    """Exclude individual decoder rows unused under each forward-only clamp."""
    active = params(model, job)
    for sub in model.v_sub_nets:
        if job[2] == "no_damping":
            active -= sub.ap_param_head.in_features + 1
        if job[2] in ("no_curvature", "no_gradient"):
            layer = sub.edge_dec[-1]
            rows = 1 if job[2] == "no_curvature" else layer.out_features - 1
            active -= (layer.in_features + 1) * rows
    return active


def checked(job, cf, device="cpu"):
    path = folder(job)
    finish = read_json(path / "finished.json")
    best = path / "best.pt"
    digest = sha(best)
    if (digest != finish["best_sha256"] or sha(path / "latest.pt") != finish["latest_sha256"]
            or sha(path / "streams.json") != sha(witness(job[1]) / "streams.json")):
        raise ValueError(path)
    args = args_for(job)
    raw = torch.load(best, map_location="cpu", weights_only=False)
    last = torch.load(path / "latest.pt", map_location="cpu", weights_only=False)
    if (raw["args"] != vars(args) or last["args"] != vars(args) or last["step"] != 6000
            or last["best_val_wsr"] != raw["best_val_wsr"] or raw["K"] != job[1]):
        raise ValueError(f"Training mismatch: {job}")
    model = build_variant(args, cf, device)
    model.load_state_dict(raw["model_state_dict"], strict=True)
    n = params(model, job)
    history = read(path / "train_log.csv")
    if (history.step.tolist() != [1, *range(200, 6001, 200)] or
            abs(history.val_wsr.max() - raw["best_val_wsr"]) > .000051):
        raise ValueError("Bad validation trace")
    return model.eval(), dict(key=name(job), depth=job[0], K=job[1], arm=job[2],
                              params=n, effective_params=effective_params(model, job),
                              best_step=raw["step"], validation=raw["best_val_wsr"],
                              checkpoint=relative(best), sha256=digest, minutes=finish["minutes"],
                              source="step1" if job in REUSE else "step2")
