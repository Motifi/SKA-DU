"""Resume Step 2 at completed job boundaries. Keep all prior checkpoints read-only."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from cf_mimo.evaluation.step2 import (
    ABLATE, DEPTH, LOAD, OUT, PROJECT_ROOT, REUSE, folder, name, select, sha, read_json,
)


def run(label, script, *args):
    print(datetime.now().isoformat(timespec="seconds"), "start", label, flush=True)
    with (OUT / "logs" / f"{label}.log").open("a", encoding="utf-8") as log:
        cmd = [sys.executable, "-u", "scripts/" + script, *args]
        print(datetime.now().isoformat(), cmd, file=log, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(datetime.now().isoformat(timespec="seconds"), "done", label, flush=True)


def train(job):
    path, key = folder(job), name(job)
    if not (path / "finished.json").exists():
        if job in REUSE or path.exists():
            raise RuntimeError(f"Preserving unfinished or missing run {path}")
        run(key, "train/train_step2.py", key)
    if sha(path / "best.pt") != read_json(path / "finished.json")["best_sha256"]:
        raise ValueError(key)


def main():
    if Path.cwd() != PROJECT_ROOT:
        raise RuntimeError("Set PYTHONPATH to this checkout's src")
    for part in ("logs", "temp"):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    os.environ.update(TEMP=str(OUT / "temp"), TMP=str(OUT / "temp"),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTHONPATH=str(PROJECT_ROOT / "src"), PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    select()
    if not (OUT / "v_initialization.json").exists():
        run("audit", "train/audit_step2.py")
    for phase, jobs in (("depth", DEPTH), ("loads", LOAD), ("ablation", ABLATE)):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(train, jobs))
        run("eval_" + phase, "evaluate/eval_step2.py", phase)
    run("ood", "evaluate/ood_step2.py")
    run("cost", "measure/cost_step2.py")
    run("timing", "measure/measure_step2.py")
    run("tables", "measure/tables_step2.py")


if __name__ == "__main__":
    main()
