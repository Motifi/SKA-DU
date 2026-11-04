"""Safety checks for opt-in, independently written paper evaluations."""
import os
from pathlib import Path


def validate_paper_selection(algorithms):
    """Do not run the paper and generic heads together or expand both via all."""
    if "topk_ska_du" not in algorithms:
        return
    if any(key in algorithms for key in ("all", "topk_dugnn", "topk_sparse_unfolding")):
        raise ValueError("topk_ska_du cannot be combined with all or topk_sparse_unfolding (topk_dugnn)")
    if len(set(algorithms)) != len(algorithms):
        raise ValueError("topk_ska_du evaluation requires distinct algorithm keys")


def reserve_paper_outputs(summary, detail):
    """Exclusively create both output files; never reuse existing results."""
    summary, detail = Path(summary), Path(detail)
    if summary.resolve() == detail.resolve():
        raise ValueError("summary and detailed CSV paths must differ")
    # Checking both first avoids leaving a new file on common collisions.
    for path in (summary, detail):
        if path.exists():
            raise FileExistsError(f"SKA-DU output already exists: {path}; choose a fresh save directory")
    with summary.open("x", encoding="utf-8") as handle:
        identity = os.fstat(handle.fileno())
    try:
        with detail.open("x", encoding="utf-8"):
            pass
    except BaseException:
        # Remove only the empty reservation we created, not a replacement.
        try:
            current = summary.stat()
            if (current.st_dev, current.st_ino, current.st_size) == (identity.st_dev, identity.st_ino, 0):
                summary.unlink()
        except FileNotFoundError:
            pass
        raise
