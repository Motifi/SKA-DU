"""Train one fresh SKA-DGU. The Step 1 driver resumes at model boundaries."""
import argparse
import multiprocessing as mp
from pathlib import Path
import time

import torch

from cf_mimo.evaluation.step1 import (
    OUT, PREVIOUS, PROJECT_ROOT, RULES, checked_data, config, directory, sha, tag,
    performance_cores, verify_step0, write_json,
)
from cf_mimo.evaluation.supplement import count_params
from cf_mimo.models.ska_du_entry import forward_fn
from cf_mimo.training import run_wsr_training
from train_supplement import paired_build


def checked_build(args, cfg, device):
    model = paired_build(args, cfg, device)
    folder = Path(args.run_dir) / "M50_K30"
    if sha(folder / "streams.json") != sha(PREVIOUS / "streams.json"):
        raise ValueError("Sampler or training seeds changed")
    count = 105867 * args.n_layers
    if (set(dict(model.named_children())) != {"v_sub_nets"} or
            count_params(args.variant, model) != (count, count) or
            getattr(model, "graph_rule", "dual") != args.graph_rule):
        raise ValueError("Unexpected model")
    print("Verified paired training seeds and sampler. Active and registered:", count)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depth", type=int)
    p.add_argument("budget", type=int)
    p.add_argument("rule", choices=("dual", *RULES), default="dual", nargs="?")
    job = p.parse_args()
    if Path.cwd() != PROJECT_ROOT or not torch.cuda.is_available():
        raise RuntimeError("Use the current checkout and CUDA")
    cores = performance_cores()
    print("Training main thread CPU set", cores, flush=True)
    verify_step0()
    checked_data()
    args = config(job.depth, job.budget, job.rule)
    name = tag(job.depth, job.budget, job.rule)
    folder = directory(name)
    if not folder.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(folder)
    folder.mkdir(exist_ok=False, parents=True)
    write_json(folder / "arguments.json", vars(args))
    start = time.perf_counter()
    run_wsr_training(args, checked_build, forward_fn, model_name=name,
                     project_outside=True, fade_seed_stride=10_000)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    for file in ("H_val_scaled.pt", "H_val_unscaled.pt"):
        torch.testing.assert_close(torch.load(folder / file, map_location="cpu"),
                                   torch.load(PREVIOUS / file, map_location="cpu"), atol=0, rtol=0)
    write_json(folder / "finished.json", dict(name=name, seconds=seconds, minutes=seconds / 60,
                                             main_thread_cpus=cores,
                                             best_sha256=sha(folder / "best.pt"),
                                             latest_sha256=sha(folder / "latest.pt")))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
