"""Restart-safe R2 driver. Never continue or overwrite a partial training run."""
import argparse
import json
import os
import subprocess
import sys
import time

from cf_mimo.evaluation.final_r2 import OUT, ROOT, quality
from cf_mimo.paths import PROJECT_ROOT


def run(tag, script, *argv):
    command = [sys.executable, "-u", script, *map(str, argv)]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), tag, subprocess.list2cmdline(command), flush=True)
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with (OUT / "logs" / (tag + ".log")).open("a", encoding="utf-8") as fp:
        subprocess.run(command, env=env, cwd=PROJECT_ROOT, stdout=fp, stderr=subprocess.STDOUT, check=True)


def training(v, k):
    folder = ROOT / v / "run_1" / f"M50_K{k}"
    if not folder.exists():
        run(f"{v}_K{k}", "scripts/train/train_supplement.py", "--variant", v, "--K", k, "--root", ROOT)
    if not ((folder / "best.pt").is_file() and (folder / "latest.pt").is_file()
            and ",6000," in (folder / "timing.csv").read_text().splitlines()[-1]
            and len((folder / "gradient_norm.csv").read_text().splitlines()) == 6001):
        raise RuntimeError(f"Inspect partial job {folder}. No automatic restarts.")


def score(v, k):
    if not (quality(v, k) / "inputs.json").exists():
        run(f"quality_{v}_K{k}", "scripts/evaluate/supplement_quality.py",
            "--root", ROOT, "--output", OUT / "quality", "--K", k, "--methods", v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait-for-depth", action="store_true")
    args = p.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    if args.wait_for_depth:
        for v in ("L8", "L10"):
            while True:
                log = OUT / "logs" / f"{v}_K30.log"
                msg = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
                if "All K values trained successfully" in msg:
                    break
                if "Traceback (most recent call last)" in msg:
                    raise RuntimeError(log)
                time.sleep(15)
    for v in ("L8", "L10", "gat"):
        training(v, 30)
        score(v, 30)
    for v in ("C4", "C12", "C16"):
        score(v, 30)
    if not all((OUT / "fig8" / name).is_file() for name in
               ("summary.csv", "gr64/rayleigh_1.0.csv", "gr64/rayleigh_1.0.json")):
        for part in ("gr", "gr64", "learned", "collate"):
            run("fig8_" + part, "scripts/evaluate/r2_channels.py", part)
    if not (OUT / "timing/protocol.json").is_file():
        run("timing", "scripts/measure/r2_latency.py")
    if not (OUT / "selection.json").is_file():
        run("selection", "scripts/measure/r2_tables.py", "--select")
    best = json.loads((OUT / "selection.json").read_text())["L_best"]
    print(f"Frozen decision L_best={best}", flush=True)
    for k in (10, 20, 40, 50):
        for v in (f"L{best}", "gat"):
            training(v, k)
            score(v, k)
    run("tables", "scripts/measure/r2_tables.py")
    print("R2 raw tables complete.", flush=True)


if __name__ == "__main__":
    main()
