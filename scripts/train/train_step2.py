"""One independent seeded SKA-DGU training job for Step 2."""
import argparse
import hashlib
import multiprocessing as mp
import time
from pathlib import Path

import torch
from cf_mimo.evaluation.step1 import performance_cores, write_json
from cf_mimo.evaluation.step2 import (
    JOBS, REUSE, OUT, PROJECT_ROOT, args_for, folder, name, panel, params, sha, witness,
)
from cf_mimo.models.ska_du_entry import forward_fn
from cf_mimo.training import run_wsr_training
from train_supplement import paired_build


def build(args, cf, device):
    job = (args.n_layers, cf.K, args.component)
    model = paired_build(args, cf, device)
    path = folder(job)
    if sha(path / "streams.json") != sha(witness(cf.K) / "streams.json"):
        raise ValueError("Sampler streams differ from paper")
    count = params(model, job)
    h = hashlib.sha256()
    for p in model.v_sub_nets.state_dict().values():
        h.update(p.cpu().numpy().tobytes())
    write_json(path / "init.json", dict(v_sha256=h.hexdigest(), params=count))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    key = parser.parse_args().key
    job = next(j for j in JOBS if name(j) == key and j not in REUSE)
    if Path.cwd() != PROJECT_ROOT or not torch.cuda.is_available():
        raise RuntimeError("Run from this checkout with CUDA")
    cores = performance_cores()
    panel(job[1])
    args = args_for(job)
    path = folder(job)
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(path)
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "arguments.json", vars(args))
    start = time.perf_counter()
    run_wsr_training(args, build, forward_fn, model_name=key, project_outside=True,
                     fade_seed_stride=10_000)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    for file in ("H_val_scaled.pt", "H_val_unscaled.pt"):
        torch.testing.assert_close(torch.load(path / file, map_location="cpu"),
                                   torch.load(witness(job[1]) / file, map_location="cpu"), atol=0, rtol=0)
    write_json(path / "finished.json", dict(key=key, seconds=seconds, minutes=seconds/60,
                                            main_thread_cpus=cores, best_sha256=sha(path / "best.pt"),
                                            latest_sha256=sha(path / "latest.pt")))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
