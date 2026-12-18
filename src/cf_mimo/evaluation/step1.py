"""Step 1 storage, fixed dataset and compact model configuration."""
from argparse import Namespace
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r3 import dataset, inputs, read_json, sha
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.models.supplement import COMPACT, build_variant
from cf_mimo.paths import PROJECT_ROOT

OUT = PROJECT_ROOT / "results_tcom_v2/step1_sparse_graph"
S0 = OUT.parent / "step0_gate"
PREVIOUS = S0 / "runs/L10_no_uw/run_1/M50_K30"
GRID = (0, 4, 8, 12, 16, 24, 50)
SWEEP = (12, 16, 24)
RULES = ("channel", "interference", "random")


def performance_cores(single=False):
    """Limit only the calling thread, without changing Windows or other jobs."""
    if os.name != "nt":
        return []
    import ctypes as ct
    import struct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    data, size = ct.create_string_buffer(65536), ct.c_ulong()
    if not kernel.GetSystemCpuSetInformation(data, len(data), ct.byref(size), None, 0):
        raise ct.WinError(ct.get_last_error())
    offset, cpus = 0, []
    while offset < size.value:
        length, kind, _, group, logical, physical, _, _, efficiency, flags = struct.unpack_from(
            "<IIIH6B", data, offset)
        if kind == 0 and group == 0 and not flags & 1:
            cpus.append((efficiency, physical, logical))
        offset += length
    best = max(item[0] for item in cpus)
    pool = sorted({physical: logical for level, physical, logical in reversed(cpus)
                   if level == best}.values())
    chosen = [pool[len(pool)//2]] if single else pool
    kernel.GetCurrentThread.restype = ct.c_void_p
    kernel.SetThreadAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
    kernel.SetThreadAffinityMask.restype = ct.c_size_t
    if not kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), sum(1 << i for i in chosen)):
        raise ct.WinError(ct.get_last_error())
    return chosen


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def tag(depth, c, rule="dual"):
    return f"L{depth}_C{c}" + ("" if rule == "dual" else "_" + rule)


def directory(name):
    if name == tag(10, 24):
        return PREVIOUS
    if Path(name).name != name or not name.startswith("L"):
        raise ValueError(name)
    return OUT / "runs" / name / "run_1/M50_K30"


def config(depth, c, rule="dual"):
    name = tag(depth, c, rule)
    if name == tag(10, 24):
        raise ValueError("Step 0 is read-only")
    args = Namespace(**read_json(S0 / "protocol.json")["args"])
    args.run_dir = str(directory(name).parent)
    args.n_layers = args.graph_refresh_every = depth
    args.variant = COMPACT
    args.graph_budget = c
    args.graph_rule = rule
    if rule != "dual":
        plan = read_json(OUT / "matching.json")
        if rule not in RULES or depth != 4 or plan["candidate"] != c:
            raise ValueError("Wrong control setting")
        args.control = plan["rules"][rule]
        args.graph_random_seed = args.seed
    return args


def checked_data():
    cf, h, s, a = dataset(30)
    checks = inputs(h, s, a)
    if checks != read_json(S0 / "protocol.json")["test"] or h.shape != (1000, 50, 4, 30):
        raise ValueError("Mismatched Step 0 test panel")
    return cf, h, s, a


def verify_step0():
    manifest = read_json(S0 / "manifest.json")["outputs"]
    if any(sha(S0 / p) != expected for p, expected in manifest.items()):
        raise ValueError("Step 0 outputs changed")
    if sha(PREVIOUS / "best.pt") != read_json(S0 / "decision.json")["checkpoint"]["sha256"]:
        raise ValueError("Wrong Step 0 checkpoint")
    return len(manifest)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(temp, index=False, mode="x")
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def job_list(c):
    jobs = [(4, b, "dual") for b in GRID]
    jobs += [(4, c, r) for r in RULES] + [(8, 0, "dual")]
    jobs += [(10, b, "dual") for b in dict.fromkeys((0, c, 24, 50))]
    return jobs


def load_checked(cf, depth, c, rule, device):
    name = tag(depth, c, rule)
    folder = directory(name)
    previous = folder == PREVIOUS
    if previous:
        args = read_json(S0 / "protocol.json")["args"]
        timing = read_json(S0 / "decision.json")
        expected = timing["checkpoint"]["sha256"]
        minutes = timing["training"]["minutes"]
    else:
        args = vars(config(depth, c, rule))
        timing = read_json(folder / "finished.json")
        expected, minutes = timing["best_sha256"], timing["minutes"]
        if sha(folder / "latest.pt") != timing["latest_sha256"]:
            raise ValueError(f"Invalid last checkpoint for {name}")
    if sha(folder / "best.pt") != expected or sha(folder / "streams.json") != sha(PREVIOUS / "streams.json"):
        raise ValueError(f"Invalid checkpoint or seeds for {name}")
    best, last = [torch.load(folder / f, map_location="cpu", weights_only=False)
                  for f in ("best.pt", "latest.pt")]
    history = read(folder / "train_log.csv")
    grad = read(folder / "gradient_norm.csv")
    np.testing.assert_array_equal(grad.step, np.arange(1, 6001))
    np.testing.assert_array_equal(history.step, [1, *range(200, 6001, 200)])
    if (not np.isfinite(grad.pre_clip_l2).all() or last["step"] != 6000 or last["args"] != args
            or best["args"] != args or best["best_val_wsr"] != last["best_val_wsr"]
            or abs(best["best_val_wsr"] - history.val_wsr.max()) > .000051
            or abs(history.loc[history.step == best["step"], "val_wsr"].item() - best["best_val_wsr"]) > .000051
            or read(folder / "timing.csv").steps_in_cycle.sum() != 6000):
        raise ValueError(f"Training metadata mismatch for {name}")
    model = build_variant(Namespace(**args), cf, device)
    model.load_state_dict(best["model_state_dict"], strict=True)
    active, total = count_params(COMPACT, model)
    if (active != total or total != 105867 * depth or model.graph_budget != c
            or model.graph_rule != rule or model.n_layers != depth
            or set(dict(model.named_children())) != {"v_sub_nets"}
            or len(last["optimizer_state_dict"]["state"]) != len(model.state_dict())):
        raise ValueError(f"Unexpected architecture for {name}")
    return model.eval(), dict(name=name, depth=depth, C=c, rule=rule, train_minutes=minutes,
                              source="step0" if previous else "step1", params=total, sha256=expected,
                              checkpoint=(folder / "best.pt").relative_to(PROJECT_ROOT).as_posix(),
                              best_step=best["step"], best_val=best["best_val_wsr"])


def selection(table):
    if sorted(table.C) != list(GRID) or not np.isfinite(table[["mean_wsr", "density_pct"]]).all().all():
        raise ValueError("Incomplete retrained grid")
    dense = table.loc[table.C == 50, "mean_wsr"].item()
    accurate = table[table.mean_wsr >= .99 * dense]
    eligible = sorted(accurate.loc[accurate.density_pct < 50, "C"].tolist())
    shortlist = [c for c in (8, 12, 16) if c in eligible]
    choices = shortlist or eligible
    if not choices:
        raise ValueError("No C meets both requirements")
    return dict(candidate=int(choices[0]), eligible=eligible, shortlist=shortlist,
                dense_wsr=dense, wsr_floor=.99 * dense, max_density_exclusive=50)
