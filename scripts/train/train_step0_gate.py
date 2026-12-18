"""One fresh, paired K=30 L10 ablation. Run from the checkout root."""
import json
import multiprocessing as mp
from pathlib import Path
import time

import torch

from cf_mimo.evaluation.final_r2 import ROOT, quality
from cf_mimo.evaluation.final_r3 import dataset, inputs, read_json, sha
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.models.ska_du_entry import forward_fn
from cf_mimo.models.supplement import GATE
from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.training import run_wsr_training
from train_supplement import options, paired_build

OUT = PROJECT_ROOT / "results_tcom_v2/step0_gate"
FULL = ROOT / "L10/run_1/M50_K30"


def checked_build(args, cfg, device):
    model = paired_build(args, cfg, device)
    folder = Path(args.run_dir) / "M50_K30"
    if read_json(folder / "streams.json") != read_json(FULL / "streams.json"):
        raise RuntimeError("Training stream differs from Full")
    if set(dict(model.named_children())) != {"v_sub_nets"}:
        raise RuntimeError("Unexpected registered modules")
    counts = count_params(GATE, model)
    if counts != (1058670, 1058670):
        raise RuntimeError(counts)
    print("Matched all Full training seeds and sampler state. Parameters:", counts, flush=True)
    return model


def main():
    if PROJECT_ROOT != Path.cwd() or not torch.cuda.is_available():
        raise RuntimeError("Use this checkout's src and CUDA")
    args = options("L10", 30, OUT / "runs")
    args.variant = GATE
    args.run_dir = str(OUT / "runs" / GATE / "run_1")
    meta = read_json(quality("L10") / "inputs.json")
    if sha(FULL / "best.pt") != meta["sha256"]:
        raise ValueError("Full checkpoint fingerprint mismatch")
    saved = torch.load(FULL / "best.pt", map_location="cpu", weights_only=False)["args"]
    if vars(args) != dict(saved, variant=GATE, run_dir=args.run_dir):
        raise ValueError("Configuration drift from Full L10")
    _, h, s, a = dataset(30)
    hashes = inputs(h, s, a)
    if h.shape != (1000, 50, 4, 30) or any(meta[k] != v for k, v in hashes.items()):
        raise ValueError("K30 data mismatch")
    folder = Path(args.run_dir) / "M50_K30"
    folder.mkdir(exist_ok=False, parents=True)
    protocol = dict(args=vars(args), optimizer="AdamW", test=hashes, full=meta,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    gate=dict(max_loss=0.5, min_cpu_reduction_pct=20, max_point_loss=0.5))
    with (OUT / "protocol.json").open("x", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
    print("Verified Full configuration and all test hashes", hashes, flush=True)
    start = time.perf_counter()
    run_wsr_training(args, checked_build, forward_fn, model_name=GATE,
                     project_outside=True, fade_seed_stride=10_000)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    with (OUT / "wall_time.json").open("x", encoding="utf-8") as f:
        json.dump(dict(training_engine_seconds=seconds, minutes=seconds / 60), f, indent=2)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
