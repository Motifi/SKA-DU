# -*- coding: utf-8 -*-
"""
cf_mimo/training/infra.py

Run-directory helpers, seeds, LR schedules, checkpoint I/O, CSV logging and
code-version stamping.  Moved from ``common/training.py``.

NOTE: the data-side helpers (channel buffer, validation set, user weights,
Top-K batch) live in :mod:`cf_mimo.training.data`.  Everything is re-exported
from :mod:`cf_mimo.training`, so ``from cf_mimo.training import X`` always works.
"""

from __future__ import annotations

import csv
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg

_CODE_VERSION_CACHE: Optional[Dict[str, object]] = None


# =========================================================
# Basic helpers
# =========================================================
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def get_next_run_dir(base_dir: Path) -> Path:
    """
    base_dir 例如: runs/dusgnn
    返回下一个可用目录，例如 runs/dusgnn/run_4
    """
    ensure_dir(base_dir)

    max_idx = 0
    for p in base_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if name.startswith("run_"):
            suffix = name[4:]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))

    return base_dir / f"run_{max_idx + 1}"


def resolve_run_root(run_dir_arg: str) -> Path:
    """
    兼容两种写法：
    1) --run_dir runs/xxx       -> 自动变成 runs/xxx/run_i
    2) --run_dir runs/xxx/run_3 -> 若用户显式指定 run_i，则直接用

    路径统一相对仓库根解析（``cf_mimo.paths.resolve_run_arg``），旧写法
    ``runs_xxx`` 仍然可用。
    """
    p = resolve_run_arg(run_dir_arg)

    if p.name.startswith("run_") and p.name[4:].isdigit():
        ensure_dir(p)
        return p

    run_root = get_next_run_dir(p)
    ensure_dir(run_root)
    return run_root


def setup_cuda_flags(enable_sdp: bool = True):
    """TF32 matmul + (optionally) scaled-dot-product backend flags."""
    if enable_sdp:
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


# =========================================================
# LR schedules
# =========================================================
def apply_lr_schedule(
    optimizer: torch.optim.Optimizer,
    base_lrs: List[float],
    global_step: int,
    decay_steps: List[int],
    decay_scales: List[float],
):
    """Multiplicative schedule: lr = base_lr * scale(global_step)."""
    scale = 1.0
    for s, sc in zip(decay_steps, decay_scales):
        if global_step >= s:
            scale = sc
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * scale
    return [pg["lr"] for pg in optimizer.param_groups]


def apply_lr_schedule_absolute(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    global_step: int,
    decay_steps: List[int],
    decay_lrs: List[float],
):
    """Absolute schedule (mpgnn): lr jumps to preset values at decay steps."""
    lr = base_lr
    for s, lr_s in zip(decay_steps, decay_lrs):
        if global_step >= s:
            lr = lr_s
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


# =========================================================
# Code version / provenance
# =========================================================
_CODE_VERSION_CACHE: Optional[Dict[str, object]] = None


def _git_stdout(repo_root: Path, git_args: List[str]) -> Optional[str]:
    """Run a git command in repo_root; return stripped stdout or None on failure."""
    try:
        proc = subprocess.run(
            ["git", *git_args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def code_version(repo_root: Optional[Path] = None, refresh: bool = False) -> Dict[str, object]:
    """
    Provenance stamp for checkpoints: {"code_version", "code_version_sha",
    "code_version_dirty"}.

    code_version = `git rev-parse HEAD`, with a "-dirty" suffix appended when
    `git status --porcelain` is non-empty (uncommitted or untracked changes --
    such a checkpoint can NOT be reproduced from the SHA alone).
    Falls back to "unknown" when git is unavailable / not a repo.

    Computed ONCE per process and cached (checkpoints are written on the hot
    path -- every `--save_every` steps -- and must not shell out each time).
    Set SKA_DU_CODE_VERSION to override (used by tests / offline runs);
    the historical environment key remains a fallback. Overrides are taken
    verbatim and marked dirty=False.
    """
    global _CODE_VERSION_CACHE
    if _CODE_VERSION_CACHE is not None and not refresh:
        return _CODE_VERSION_CACHE

    override = os.environ.get("SKA_DU_CODE_VERSION") or os.environ.get("SDUGNN_CODE_VERSION")
    if override:
        _CODE_VERSION_CACHE = {
            "code_version": override,
            "code_version_sha": override,
            "code_version_dirty": False,
        }
        return _CODE_VERSION_CACHE

    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    sha = _git_stdout(root, ["rev-parse", "HEAD"])
    porcelain = _git_stdout(root, ["status", "--porcelain"])
    dirty = bool(porcelain)
    if sha is None:
        full = "unknown"
    else:
        full = f"{sha}-dirty" if dirty else sha

    _CODE_VERSION_CACHE = {
        "code_version": full,
        "code_version_sha": sha,
        "code_version_dirty": dirty,
    }
    return _CODE_VERSION_CACHE


# =========================================================
# Checkpoints
# =========================================================
def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_wsr: float,
    args,
    K_users: int,
    *,
    cycle_idx: Optional[int] = None,
    step_in_cycle: Optional[int] = None,
    resumed_from: Optional[List[dict]] = None,
):
    """
    Unified checkpoint payload. The first six keys are the historical layout
    read by compare/eval_common.py::load_checkpoint and the scripts; the
    provenance / resume keys below are additive.

    cycle_idx      : 1-based cycle number (matches stdout "Cycle i/N" and the
                     `cycle` column of timing.csv), None if not applicable
    step_in_cycle  : optimizer steps done inside that cycle (informational --
                     resume recomputes it as step % steps_per_cycle)
    resumed_from   : list of resume events, oldest first; None if never resumed
    """
    cv = code_version()
    torch.save(
        {
            "step": int(step),
            "best_val_wsr": float(best_val_wsr),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "K": K_users,
            # --- provenance (added 2026-09) ---
            "code_version": cv["code_version"],
            "code_version_sha": cv["code_version_sha"],
            "code_version_dirty": cv["code_version_dirty"],
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "cycle_idx": cycle_idx,
            "step_in_cycle": step_in_cycle,
            "resumed_from": resumed_from,
        },
        path,
    )




# =========================================================
# CSV logging
# =========================================================
class CSVLogger:
    """
    Tiny append-only CSV logger (header written on construction).

    append=True (used when a run is resumed) keeps an existing file instead of
    truncating it: the header is left untouched and new rows are appended, so a
    resumed run continues its train_log.csv / timing.csv rather than losing the
    pre-crash rows. If the on-disk header does not match, the file is rewritten
    with the requested header (and a warning is printed).
    """

    def __init__(
        self,
        path: Path,
        header: List[str],
        encoding: str = "utf-8",
        append: bool = False,
    ):
        self.path = Path(path)
        self.encoding = encoding
        self.header = [str(h) for h in header]

        keep_existing = False
        if append and self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "r", newline="", encoding=encoding) as f:
                first_line = f.readline().rstrip("\r\n")
            keep_existing = first_line == ",".join(self.header)
            if not keep_existing:
                print(
                    f"[warn] {self.path} exists but its header does not match; "
                    f"rewriting the file."
                )

        if not keep_existing:
            with open(self.path, "w", newline="", encoding=encoding) as f:
                csv.writer(f).writerow(self.header)

    def append(self, row: List) -> None:
        with open(self.path, "a", newline="", encoding=self.encoding) as f:
            csv.writer(f).writerow(row)


# Unified training-log header for all train_*.py scripts.
TRAIN_LOG_HEADER = [
    "step",
    "train_wsr",
    "loss",
    "lr",
    "val_wsr",
    "best_val_wsr",
    "train_maps",
    "train_fades",
    "val_maps",
    "val_fades",
]

# Per-cycle timing log, written next to train_log.csv as timing.csv.
#   cycle                 : 1-based cycle number (matches stdout "Cycle i/N")
#   step_start/step_end   : global_step before / after the cycle
#   wall_seconds          : total wall time of the cycle = refill + train + val
#   steps_in_cycle        : step_end - step_start (optimizer steps actually done)
#   sec_per_step          : pure training cost per step, i.e.
#                           (wall_seconds - refill_seconds - val in this cycle)
#                           / steps_in_cycle  -> excludes refill and validation
#   refill_seconds        : MultiMapBuffer.refill() time for this cycle
#   val_seconds_cumulative: evaluation time accumulated over the run so far
# Summing `wall_seconds` over the rows reproduces the training wall clock
# (minus val-set construction and process startup).
TIMING_LOG_HEADER = [
    "cycle",
    "step_start",
    "step_end",
    "wall_seconds",
    "steps_in_cycle",
    "sec_per_step",
    "refill_seconds",
    "val_seconds_cumulative",
]
