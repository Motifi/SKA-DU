# -*- coding: utf-8 -*-
"""Shared helpers for the ``scripts/plot/*.py`` figure scripts.

The canonical algorithm-name map lives in :mod:`cf_mimo.viz.style` (``ALIASES``);
everything here is a thin wrapper around it so the plotting scripts never have
to carry their own rename tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import style as _style


def import_style():
    """Return the shared style module."""
    return _style


def apply_ieee_style() -> None:
    """Apply the repository-wide IEEE rcParams."""
    _style.apply_ieee_style()


def get_style(alg_name):
    """Return the marker/colour/label dict for one algorithm name."""
    return _style.get_style(alg_name)


def normalize_algorithm_name(name) -> str:
    """Map one algorithm name (in any spelling) to its canonical key."""
    return _style.ALIASES.get(str(name).strip(), str(name).strip())


def normalize_algorithm_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and rename any known algorithm alias to its canonical key."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    canonical = [normalize_algorithm_name(c) for c in df.columns]
    duplicates = pd.Index(canonical)[pd.Index(canonical).duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f"Conflicting algorithm columns after normalization: {duplicates}")
    df.columns = canonical
    return df


def load_results_csv(path: Path, normalize: bool = True) -> pd.DataFrame:
    """Read a results CSV, stripping column names and (optionally) normalizing."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return normalize_algorithm_columns(df) if normalize else df


def as_csv_paths(csv_path) -> list[Path]:
    """Normalize a single path (str/Path) or an iterable of paths to a list of Paths."""
    if isinstance(csv_path, (str, Path)):
        return [Path(csv_path)]
    return [Path(p) for p in csv_path]


def read_csv_sources(csv_path, source_renames=None) -> pd.DataFrame | None:
    """Read one or more same-schema CSVs and concatenate them.

    ``csv_path`` may be a single path or an iterable of paths. Missing sources
    are reported with a ``[Skip]`` notice; ``None`` is returned only when no
    source exists.

    ``source_renames`` optionally maps an input path to an ``{old: new}`` dict
    that is applied to that frame's ``Algorithm`` column *before* the frames
    are concatenated.  This is what keeps two sources that use the same label
    for different operating points apart, e.g. the 100-iteration WMMSE in
    ``baseline_v3`` versus the 5-iteration WMMSE in ``wmmse_at5_detailed``.
    """
    renames = {Path(k): dict(v) for k, v in (source_renames or {}).items()}
    frames = []
    for path in as_csv_paths(csv_path):
        if not path.exists():
            print(f"[Skip] CSV not found: {path}")
            continue
        frame = pd.read_csv(path)
        rename = renames.get(path)
        if rename is not None and "Algorithm" in frame.columns:
            frame["Algorithm"] = (
                frame["Algorithm"].astype(str).str.strip().replace(rename)
            )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def pick_x_column(df: pd.DataFrame) -> str | None:
    """Return the first x-axis (K) column present in ``df``, or None."""
    for name in ("test_K", "Test_K", "K", "k"):
        if name in df.columns:
            return name
    return None


def pick_train_k(df: pd.DataFrame):
    """Return the single ``train_K`` value if the frame records exactly one."""
    for name in ("train_K", "Train_K", "traink"):
        if name in df.columns:
            vals = df[name].dropna().unique()
            if len(vals) == 1:
                return vals[0]
    return None


def variant_path(path: Path, suffix: str) -> Path:
    """Return ``path`` with ``suffix`` inserted before its extension.

    Used so ``--all-algorithms`` writes e.g. ``wsr_cdf_K30_all_algorithms.png``
    instead of overwriting the main-text figure.
    """
    path = Path(path)
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def save_fig(fig, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save a figure as .png and .pdf into ``out_dir``; returns (png_path, pdf_path)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"

    plt.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"[Plot] Saved to {png_path}")
    print(f"[Plot] Saved to {pdf_path}")
    plt.close(fig)
    return png_path, pdf_path
