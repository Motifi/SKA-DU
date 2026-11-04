"""Single source of truth for repository paths.

Every script used to bootstrap ``sys.path`` from ``__file__`` with one of eight
different idioms.  Install the package (``pip install -e .``) and import from
here instead::

    from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg

Layout
------
All training/evaluation outputs live under ``runs/<name>`` (e.g.
``runs/as_dugnn``, ``runs/p1_phys_s42``).  Before the 2026-10 refactor they sat
directly at the repository root as ``runs_<name>``.  ``resolve_run_arg`` accepts
either spelling so old command lines keep working.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

# <repository>/src/cf_mimo/paths.py -> <repository>
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNS_ROOT = PROJECT_ROOT / "runs"
RESULTS_ROOT = PROJECT_ROOT / "compare" / "results"
PLOTS_RESULTS_ROOT = PROJECT_ROOT / "plots" / "results"

PathLike = Union[str, Path]


def run_root(name: str) -> Path:
    """Absolute *new-layout* run root for writing: ``<repo>/runs/<name>``.

    Accepts the legacy spelling too (``"runs_as_dugnn"`` -> ``runs/as_dugnn``)
    so a stale ``--run_dir`` default still lands in the new tree.
    """
    name = str(name).replace("\\", "/").strip("/")
    if name.startswith("runs_"):
        name = name[len("runs_"):]
    elif name == "runs":
        name = ""
    return RUNS_ROOT / name if name else RUNS_ROOT


def resolve_output_root(name: str) -> Path:
    """Resolve an existing run/output root, preferring the new layout.

    Returns ``runs/<name>`` if it exists, else the legacy ``runs_<name>`` at the
    repository root (one-release compatibility), else the new path (so a caller
    that creates it gets the modern location).
    """
    new = run_root(name)
    if new.exists():
        return new
    legacy = PROJECT_ROOT / f"runs_{name}"
    if legacy.exists():
        return legacy
    return new


def resolve_run_arg(arg: PathLike) -> Path:
    """Normalise a user-supplied run path to an absolute path.

    Accepted spellings, with ``<rest>`` optionally being ``/run_3/M50_K30``:

    * ``runs/<name>/<rest>``      -> ``<repo>/runs/<name>/<rest>``
    * ``runs_<name>/<rest>``      -> same (legacy spelling, with fallback)
    * an absolute path            -> returned unchanged
    * anything else               -> resolved against ``PROJECT_ROOT``
    """
    p = Path(arg)
    if p.is_absolute():
        return p

    parts = p.parts
    head = parts[0] if parts else ""
    rest = parts[1:]

    if head == "runs":
        candidate = RUNS_ROOT.joinpath(*rest)
        name = rest[0] if rest else ""
        if candidate.exists() or not name:
            return candidate
        legacy = PROJECT_ROOT.joinpath("runs_" + name, *rest[1:])
        return legacy if legacy.exists() else candidate

    if head.startswith("runs_"):
        name = head[len("runs_"):]
        candidate = RUNS_ROOT.joinpath(name, *rest)
        if candidate.exists():
            return candidate
        legacy = PROJECT_ROOT.joinpath(head, *rest)
        return legacy if legacy.exists() else candidate

    return PROJECT_ROOT / p
