"""Restart Step 1 at model boundaries. Each trainer/evaluator has its own RNG."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from cf_mimo.evaluation.step1 import (
    GRID, OUT, PROJECT_ROOT, RULES, S0, checked_data, directory, read_json, sha,
    tag, verify_step0, write_json,
)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def execute(label, script, *args):
    cmd = [sys.executable, "-u", "scripts/" + script, *map(str, args)]
    print(stamp(), "start", label, *cmd, flush=True)
    log = OUT / "logs" / (label + ".log")
    with log.open("a", encoding="utf-8") as fp:
        fp.write(f"\n{stamp()} {cmd}\n")
        fp.flush()
        subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=fp, stderr=subprocess.STDOUT, check=True)
    print(stamp(), "done", label, flush=True)


def run(job, adopt=False):
    name = tag(*job)
    folder = directory(name)
    done = folder / "finished.json"
    if name != tag(10, 24) and not done.is_file():
        if adopt and name in ("L4_C0", "L4_C4") and folder.exists():
            print(stamp(), "waiting for running job", name, flush=True)
            while not done.is_file():
                log = OUT / f"logs/{name}.log"
                trace = folder / "gradient_norm.csv"
                if ("Traceback (most recent call last)" in log.read_text(encoding="utf-8", errors="replace")
                        or time.time() - max(trace.stat().st_mtime, log.stat().st_mtime) > 300):
                    raise RuntimeError(f"Inspect pending job {name}")
                time.sleep(3)
        elif folder.exists():
            raise RuntimeError(f"Inspect incomplete training in {folder}. Preserving all files.")
        else:
            execute(name, "train/train_step1.py", *job)
    complete = OUT / "quality" / name / "complete.json"
    if not complete.exists():
        execute("score_" + name, "evaluate/eval_step1.py", *job)
    if read_json(complete)["sha256"] != sha(folder / "best.pt"):
        raise RuntimeError(f"Stale scores for {name}")
    print(stamp(), "saved", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adopt-first", action="store_true", help="wait for L4 C0 and C4 already in progress")
    args = parser.parse_args()
    if PROJECT_ROOT != Path.cwd():
        raise ValueError("Use this checkout's src")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(PROJECT_ROOT / "src"),
                      PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "temp").mkdir(exist_ok=True)
    os.environ.update(TEMP=str(OUT / "temp"), TMP=str(OUT / "temp"))
    verify_step0()
    checked_data()
    if not (OUT / "protocol.json").exists():
        write_json(OUT / "protocol.json", dict(
            step0_decision="GO by user adjudication on the paired timing results",
            inherited=read_json(S0 / "protocol.json"), grid=GRID, train_concurrency=2,
            step0_manifest_sha256=sha(S0 / "manifest.json"), created=stamp(),
            candidate_rule="Minimum of 8,12,16 satisfying density <50% and WSR >=99% dense; "
                           "otherwise minimum qualifying C across 1A",
            timing="One isolated process, CPU then CUDA, batch=1, one warmup and samples 0..19"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = [pool.submit(run, (4, c, "dual"), args.adopt_first) for c in (0, 4, 50, 8, 24, 12, 16)]
        for result in first:
            result.result()
        if not (OUT / "matching.json").exists():
            execute("select", "evaluate/select_step1.py")
        c = read_json(OUT / "matching.json")["candidate"]
        print(stamp(), "selected C", c, flush=True)
        jobs = [(4, c, r) for r in RULES] + [(10, 50, "dual"), (8, 0, "dual"),
                                               (10, 0, "dual")]
        if c not in (0, 24, 50):
            jobs.append((10, c, "dual"))
        jobs.append((10, 24, "dual"))
        for _ in pool.map(run, jobs):
            pass
    # Both workers and all child processes have exited before benchmarking.
    verify_step0()
    if not (OUT / "timing/protocol.json").exists():
        execute("timing", "measure/measure_step1.py")
    if not (OUT / "summary.json").exists():
        execute("tables", "measure/tables_step1.py")
    print(stamp(), "Step 1 complete", flush=True)


if __name__ == "__main__":
    main()
