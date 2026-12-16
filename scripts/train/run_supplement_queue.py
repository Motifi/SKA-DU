"""Sequential GPU queue. Run after (or wait for) the five width-130 DeepFP jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.models.supplement import ABLATIONS, DEPTHS, GNN


def run(label, script, *options):
    command = [sys.executable, "-u", script, *map(str, options)]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), label, subprocess.list2cmdline(command), flush=True)
    with (out / "logs" / f"{label}.log").open("x", encoding="utf-8") as f:
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, stdout=f,
                       stderr=subprocess.STDOUT, check=True)


def completed(folder):
    return ((folder / "latest.pt").is_file() and (folder / "best.pt").is_file()
            and (folder / "timing.csv").is_file()
            and ",6000," in (folder / "timing.csv").read_text().splitlines()[-1])


def process(variant, k):
    folder = root / variant / "run_1" / f"M50_K{k}"
    if not completed(folder):
        run(f"{variant}_K{k}", "scripts/train/train_supplement.py",
            "--variant", variant, "--K", k, "--root", root)
    if not completed(folder):
        raise RuntimeError(f"Incomplete training: {folder}")
    if not (out / "quality" / f"{variant}_K{k}" / "inputs.json").exists():
        run(f"quality_{variant}_K{k}", "scripts/evaluate/supplement_quality.py",
            "--root", root, "--output", out / "quality", "--K", k, "--methods", variant)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wait-for-deepfp", action="store_true")
    args = p.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    ks = [10, 20, 30, 40, 50]
    if args.wait_for_deepfp:
        print("Waiting for the independent DeepFP-CF-Large queue.", flush=True)
        while True:
            logs = [out / "logs" / f"deepfp_large_K{k}.log" for k in ks]
            data = [f.read_text(encoding="utf-8", errors="replace") if f.exists() else "" for f in logs]
            if any("Traceback (most recent call last)" in x for x in data):
                raise RuntimeError("Inspect DeepFP logs before proceeding")
            if all("All K values trained successfully" in x for x in data):
                break
            time.sleep(30)
    for k in ks:
        if not completed(root / "deepfp_large" / "run_1" / f"M50_K{k}"):
            raise RuntimeError(f"DeepFP-CF-Large not ready for K={k}")
        process("deepfp_large", k)
    for k in (30, 10, 20, 40, 50):
        for variant in GNN:
            process(variant, k)
    for variant in (*DEPTHS, *ABLATIONS):
        process(variant, 30)
    for k in ks:
        for key in ("G-R-WMMSE", "WMMSE"):
            if not (out / "solvers" / f"{key}_K{k}" / "samples.csv").exists():
                raise RuntimeError(f"Solver evaluation not finished: {key}, K={k}")
    if not (out / "timing" / "protocol.json").exists():
        run("timing", "scripts/measure/supplement_latency.py", "--root", root,
            "--solvers", out / "solvers", "--output", out / "timing")
    print("Finished training, scoring and timing.", flush=True)
