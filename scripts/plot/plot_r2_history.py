# -*- coding: utf-8 -*-
"""Replay the four historical TCOM figures from their frozen data sources.

The script is deliberately read-only with respect to experiments: it does not
train, evaluate, or regenerate any model output.  It reads the archived CSVs /
training logs that produced the current paper figures, re-applies the historical
plot transformations, and writes a fresh preview under ``--output`` using the
shared ``cf_mimo.viz.tcom_r2`` style.

Figures reproduced
------------------
* ``per_user_rate_cdf_K10`` -- per-user rate ECDF at K=10 (paper Fig. 5).
* ``convergence_v2_K30``   -- validation WSR vs. training step at K=30 (Fig. 6).
* ``diff_user_compare``    -- cross-K generalization at train_K=50 (Fig. 7).
* ``robustness_combined_abs`` -- absolute WSR under random/targeted CSI loss
  (Fig. 9).

For every figure the script also writes the exact plot table used by Matplotlib
(``<stem>.csv``) and one ``history_sources.json`` that records the historical
source paths, SHA-256 fingerprints, transformations, and version decisions.

Run from the repository root (the editable install in this checkout points at a
different source tree, so ``PYTHONPATH=src`` is required)::

    $env:PYTHONPATH=(Resolve-Path .\\src).Path
    .\\.venv\\Scripts\\python.exe scripts\\plot\\plot_r2_history.py `
        --output compare\\results\\tcom_final_r2\\history_preview

The default output is that preview directory.  Historical figures and their
source files are never written to.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from cf_mimo.viz.tcom_r2 import axes as style_axes
from cf_mimo.viz.tcom_r2 import legend as style_legend
from cf_mimo.viz.tcom_r2 import save as style_save
from cf_mimo.viz.tcom_r2 import setup as setup_style
from cf_mimo.viz.tcom_r2 import style as style_for

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "compare" / "results" / "tcom_final_r2" / "history_preview"

FIG5_STEM = "per_user_rate_cdf_K10"
FIG6_STEM = "convergence_v2_K30"
FIG7_STEM = "diff_user_compare"
FIG9_STEM = "robustness_combined_abs"

CANVAS_SINGLE = (4.6, 3.3)
CANVAS_WIDE = (8.6, 3.15)
SAVE_DPI = 300

MAX_STEP = 6000.0
EMA_ALPHA = 0.45
GRID_STEP = 20.0
MARKER_EVERY_STEPS = 600
MARKER_STRIDE = max(1, int(round(MARKER_EVERY_STEPS / GRID_STEP)))  # 30 grid points

# ---------------------------------------------------------------------------
# Historical source fingerprint.  These hashes pin the exact files that
# produced the current paper figures; a mismatch is reported instead of being
# silently redrawn.  Use --allow-drifted-sources only when intentionally
# replaying a different archive.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceSpec:
    """One archived input file and the role it plays in a figure."""

    path: str
    sha256: str
    role: str
    kind: str = "csv"


EXPECTED_SOURCES = {
    "k10_rates": SourceSpec(
        "compare/results/user_rate_diagnostics_20261106/K10/per_user_rates_K10.csv",
        "7a8ac2e5216887ae6fce36e3589ebd3a90c7bce633d3cf4e7e3406c5c79b22d8",
        "K=10 per-user rates, 100 maps x 10 fades x 10 users x 4 algorithms",
    ),
    "conv_ska_du": SourceSpec(
        "runs/convergence_k30/ska_du/run_1/M50_K30/train_log.csv",
        "6b8c39b39ce7293ce366878fae7c148e38564662af51142978e620999bd99116",
        "K=30 proposed SM-DU convergence log",
    ),
    "conv_deepfp_cf": SourceSpec(
        "runs/convergence_k30/deepfp_cf/run_1/M50_K30/train_log.csv",
        "ad20bfe5d271a20833d4b3634b18f66b9201890b267c691448063f1199c50dcf",
        "K=30 DeepFP-CF convergence log",
    ),
    "conv_arm2": SourceSpec(
        "runs/convergence_k30/arm2/run_1/M50_K30/train_log.csv",
        "de0b82ddcd18bcde578c3a77a742829f2b8a9dae01a586a6ca9f3898ed874a24",
        "K=30 SKA-DU MMSE-UW + MLP-V arm log",
    ),
    "conv_arm1": SourceSpec(
        "runs/convergence_k30/arm1/run_1/M50_K30/train_log.csv",
        "33c58df6fcb4fd61b0c6c63c1ad4e01e344f42c4c69accbed08970d267cc927a",
        "K=30 SKA-DU Direct-UW + MLP-V arm log",
    ),
    "cross_k": SourceSpec(
        "compare/results/baseline_v3/diff_user_compare_crossK.csv",
        "7aac5eb69491ec8120f45c2d81935f744350a44bd0024b763f97624455b73eeb",
        "K=50-trained checkpoints evaluated at K=10..50",
    ),
    "comparison_metrics": SourceSpec(
        "compare/results/baseline_v3/comparison_metrics_all_K.csv",
        "9e2ee1291b360f18f40cf72c3190a8393baedb082d81949ad87b7c635f46dfc4",
        "per-K retrained reference rows (SKA-DU ceiling and WMMSE cross-check)",
    ),
    "csi_random": SourceSpec(
        "compare/results/baseline_v3/imperfect_csi_random_sweep.csv",
        "1a549f956fd6e781b47e40ff3faf3766d3316364b080e63a5173d2e57f3fc733",
        "random interference-CSI drop sweep at K=30",
    ),
    "csi_targeted": SourceSpec(
        "compare/results/baseline_v3/imperfect_csi_targeted_sweep.csv",
        "26218b36bc0ea809d5d144bdf07fc189e80cf24e1f0ec25ad8591fc3ed6bb0cb",
        "targeted weakest-link CSI drop sweep at K=30",
    ),
    "csi_wmmse_check": SourceSpec(
        "compare/results/baseline_v3/imperfect_csi_wmmse_baselines.json",
        "555df05f2514f4df14a0eb395b067c1cebb27578ae609ca98b3f33e08b96a78c",
        "independent WMMSE/GR-WMMSE sweep check (5 and 100 iterations)",
        kind="json",
    ),
}

# Canonical paper figures that this preview replaces.  The PDF copy under
# plots/paper_final is byte-identical for figures 6 and 7, but for figure 9 the
# baseline_v3 copy is newer (see VERSION_RESOLUTION in history_sources.json).
EXPECTED_PAPER_PDFS = {
    FIG5_STEM: SourceSpec(
        "plots/results/user_rate_diagnostics_20261106/per_user_rate_cdf_K10.pdf",
        "fc20c77eaa37582970130fd9a7b7957666c535528528075c06a9f1a9ff20ac99",
        "current paper PDF (Fig. 5)",
        kind="pdf",
    ),
    FIG6_STEM: SourceSpec(
        "plots/results/baseline_v3/convergence_v2_K30.pdf",
        "48d1d68978fb541d8404f7ab26fdf7a6d482eb5e78e5ba0f52b5dd0f93a4d51b",
        "current paper PDF (Fig. 6)",
        kind="pdf",
    ),
    FIG7_STEM: SourceSpec(
        "plots/results/baseline_v3/diff_user_compare.pdf",
        "186a41c55042ba045c58de6488e01c4ae8fa7ee437d5ce5736b11548d3471bf0",
        "current paper PDF (Fig. 7)",
        kind="pdf",
    ),
    FIG9_STEM: SourceSpec(
        "plots/results/baseline_v3/robustness_combined_abs.pdf",
        "cedab64e12200ebee6dc3f2c9bca4beafebd5075f643c5c61498011a454a1763",
        "current paper PDF (Fig. 9, baseline_v3 latest)",
        kind="pdf",
    ),
}

VERSION_RESOLUTION = [
    {
        "figure": FIG5_STEM,
        "decision": "plots/results/user_rate_diagnostics_20261106/per_user_rate_cdf_K10.pdf",
        "evidence": (
            "That directory's plot_metadata.json records input_sha256.K10="
            "7a8ac2e5... for the K10 CSV and output_sha256.per_user_rate_cdf_K10.pdf="
            "fc20c77e... for this exact PDF; both hashes still match."
        ),
        "rejected_alternatives": [
            ".build/cdf_label_20261107/per_user_rate_cdf_K10.pdf (earlier label draft)",
            ".build/user_rate_diagnostics_20261106_final/per_user_rate_cdf_K10.pdf (earlier draft)",
            ".build/github-sync-check-f50bb300/load/per_user_rate_cdf_K10.pdf (copy with different PDF metadata only)",
        ],
    },
    {
        "figure": FIG6_STEM,
        "decision": "plots/results/baseline_v3/convergence_v2_K30.pdf",
        "evidence": "Byte-identical to plots/paper_final/figures/convergence_v2_K30.pdf.",
        "rejected_alternatives": [],
    },
    {
        "figure": FIG7_STEM,
        "decision": "plots/results/baseline_v3/diff_user_compare.pdf",
        "evidence": "Byte-identical to plots/paper_final/figures/diff_user_compare.pdf.",
        "rejected_alternatives": [],
    },
    {
        "figure": FIG9_STEM,
        "decision": "plots/results/baseline_v3/robustness_combined_abs.pdf (2026-11-03 10:56)",
        "evidence": (
            "This copy was produced 46 s after the R3 G-R-WMMSE sweep update "
            "(imperfect_csi_random_sweep.csv mtime 10:56:21) and has the updated "
            "absolute range (panel (a) reaches ~203 bps/Hz)."
        ),
        "rejected_alternatives": [
            "plots/paper_final/figures/robustness_combined_abs.pdf (2026-11-02 18:09, "
            "older pre-R3 sweep, panel (a) tops out near 186 bps/Hz)"
        ],
    },
]

# ---------------------------------------------------------------------------
# Algorithm aliases used by the archived files.  These are intentionally local
# to the historical replay: the paper's AS-DUGNN is the current SKA-DU, but the
# repository-wide alias table maps AS_DUGNN to the sparse-unfolding lineage.
# ---------------------------------------------------------------------------

CDF_SERIES = (
    ("WMMSE (100 iters)", "wmmse"),
    ("G-R-WMMSE (100 iters)", "gr"),
    ("DeepFP-CF", "deepfp"),
    ("SKA-DU", "ska"),
)

K10_ALIASES = {
    "WMMSE (100 iters)": "wmmse",
    "WMMSE_100": "wmmse",
    "WMMSE@100": "wmmse",
    "G-R-WMMSE (100 iters)": "gr",
    "G-R-WMMSE@100": "gr",
    "G_R_WMMSE": "gr",
    "DeepFP-CF": "deepfp",
    "DEEPFP_CF": "deepfp",
    "SKA-DU": "ska",
    "AS-DUGNN": "ska",
    "AS_DUGNN": "ska",
}

CONVERGENCE_SERIES = (
    {
        "key": "ska",
        "label": "SKA-DU (MMSE-UW + Subproblem-V)",
        "source": "conv_ska_du",
    },
    {
        "key": "deepfp",
        "label": "DeepFP-CF",
        "source": "conv_deepfp_cf",
    },
    {
        "key": "arm2",
        "label": "SKA-DU (MMSE-UW + MLP-V)",
        "source": "conv_arm2",
        "custom": {
            "color": "#4E86B8",
            "ls": "-",
            "marker": "D",
            "lw": 1.35,
            "ms": 4.6,
            "mew": 1.0,
            "mfc": "white",
            "mec": "#4E86B8",
            "zorder": 4,
        },
    },
    {
        "key": "arm1",
        "label": "SKA-DU (Direct-UW + MLP-V)",
        "source": "conv_arm1",
        "custom": {
            "color": "#8FB8D8",
            "ls": "-.",
            "marker": "P",
            "lw": 1.35,
            "ms": 4.6,
            "mew": 1.0,
            "mfc": "white",
            "mec": "#8FB8D8",
            "zorder": 3,
        },
    },
)

DIFF_LABELS = {
    "wmmse": r"WMMSE (100 iters), per-$K$",
    "deepfp": r"DeepFP-CF (trained at $K=50$)",
    "ska": r"SKA-DU (trained at $K=50$)",
}
DIFF_CEILING_LABEL = r"SKA-DU (trained per $K$)"

SWEEP_SERIES = (
    ("G-R-WMMSE (100 iters)", "gr", "G_R_WMMSE"),
    ("WMMSE (5 iters)", "wmmse", "WMMSE"),
    ("DeepFP-CF", "deepfp", "DEEPFP_CF"),
    ("SKA-DU", "ska", "AS_DUGNN"),
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relpath(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _utc_mtime(path: Path) -> str:
    stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return stamp.isoformat(timespec="seconds")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"historical source missing: {path}")
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip().lstrip("\ufeff") for column in frame.columns]
    return frame


def _require_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing required columns {missing}")


def _as_float(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("non-finite values in historical source")
    return array


def _png_size(path: Path) -> tuple[int, int]:
    """Read PNG width/height from the IHDR chunk (no third-party dependency)."""
    with Path(path).open("rb") as handle:
        signature = handle.read(24)
    if signature[:8] != b"\x89PNG\r\n\x1a\n" or signature[12:16] != b"IHDR":
        raise ValueError(f"not a PNG file: {path}")
    width, height = struct.unpack(">II", signature[16:24])
    return int(width), int(height)


def _assert_canvas(fig, stem: str, tolerance: float = 0.02) -> None:
    """Fail if the fixed canvas would clip any artist (shared save uses bbox=None)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    if (
        tight.x0 < -tolerance
        or tight.y0 < -tolerance
        or tight.x1 > width + tolerance
        or tight.y1 > height + tolerance
    ):
        raise RuntimeError(
            f"{stem}: artists exceed the {width:.2f}x{height:.2f} in canvas "
            f"(tight bbox {tight.x0:.3f},{tight.y0:.3f}..{tight.x1:.3f},{tight.y1:.3f})"
        )


# ---------------------------------------------------------------------------
# Fig. 5 -- per-user rate CDF at K=10
# ---------------------------------------------------------------------------


def empirical_cdf(values) -> tuple[np.ndarray, np.ndarray]:
    """Unsmoothed right-continuous ECDF, including the explicit (0, 0) anchor.

    This reproduces ``plot_user_rate_load_comparison.draw``: every observation
    is retained (including exact zeros) and no clipping or smoothing is done.
    """
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("empty rate sample")
    unique, counts = np.unique(values, return_counts=True)
    cumulative = np.cumsum(counts) / values.size
    if not np.all(np.diff(unique) > 0):
        raise ValueError("ECDF support is not strictly increasing")
    if not np.all(np.diff(cumulative) > 0) or cumulative[-1] != 1.0:
        raise ValueError("invalid ECDF cumulative probabilities")
    return np.r_[0.0, unique], np.r_[0.0, cumulative]


def validate_k10(
    frame: pd.DataFrame,
    maps: int = 100,
    fades: int = 10,
    users: int = 10,
) -> dict[str, np.ndarray]:
    """Validate and reshape the K=10 per-user rate archive."""
    _require_columns(frame, {"sample_id", "user_idx", "algorithm", "rate_bps_hz"}, "K10 rates")
    frame = frame.copy()
    frame["algorithm"] = frame["algorithm"].astype(str).str.strip()
    frame["canonical"] = frame["algorithm"].map(K10_ALIASES)
    unknown = sorted(frame.loc[frame["canonical"].isna(), "algorithm"].unique())
    if unknown:
        raise ValueError(f"K10 rates: unknown algorithm labels {unknown}")
    # A label collision (two paper names mapping to one series) is an error.
    per_canonical = frame.groupby("canonical")["algorithm"].nunique()
    if (per_canonical > 1).any():
        raise ValueError(f"K10 rates: conflicting aliases {per_canonical[per_canonical > 1].to_dict()}")

    expected_samples = maps * fades
    rates: dict[str, np.ndarray] = {}
    alpha_reference: np.ndarray | None = None
    for label, key in CDF_SERIES:
        group = frame.loc[frame["canonical"].eq(key)].sort_values(["sample_id", "user_idx"])
        expected_rows = expected_samples * users
        if len(group) != expected_rows:
            raise ValueError(f"K10 rates: {label} has {len(group)} rows, expected {expected_rows}")
        sample_ids = group["sample_id"].to_numpy(dtype=int)
        user_ids = group["user_idx"].to_numpy(dtype=int)
        expected_sample_ids = np.repeat(np.arange(expected_samples), users)
        expected_user_ids = np.tile(np.arange(users), expected_samples)
        if not np.array_equal(sample_ids, expected_sample_ids):
            raise ValueError(f"K10 rates: {label} sample_id order is not the archived grid")
        if not np.array_equal(user_ids, expected_user_ids):
            raise ValueError(f"K10 rates: {label} user_idx order is not the archived grid")
        if "map_idx" in group and not np.array_equal(
            group["map_idx"].to_numpy(dtype=int), sample_ids // fades
        ):
            raise ValueError(f"K10 rates: {label} map_idx disagrees with sample_id")
        if "fade_idx" in group and not np.array_equal(
            group["fade_idx"].to_numpy(dtype=int), sample_ids % fades
        ):
            raise ValueError(f"K10 rates: {label} fade_idx disagrees with sample_id")
        rate_matrix = _as_float(group["rate_bps_hz"]).reshape(expected_samples, users)
        if (rate_matrix < 0).any():
            raise ValueError(f"K10 rates: {label} has negative rates")
        if "alpha" in group:
            alpha = _as_float(group["alpha"]).reshape(expected_samples, users)
            if (alpha <= 0).any():
                raise ValueError(f"K10 rates: {label} has non-positive priority weights")
            if alpha_reference is None:
                alpha_reference = alpha
            elif not np.array_equal(alpha_reference, alpha):
                raise ValueError(f"K10 rates: {label} priority weights differ from the archive")
        rates[key] = rate_matrix.ravel()

    if set(rates) != {key for _, key in CDF_SERIES}:
        raise ValueError(f"K10 rates: expected series {sorted(key for _, key in CDF_SERIES)}")
    return rates


def build_cdf_table(rates: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tidy table of exactly the points passed to ``ax.step``."""
    frames = []
    for label, key in CDF_SERIES:
        x, y = empirical_cdf(rates[key])
        frames.append(
            pd.DataFrame(
                {
                    "algorithm": label,
                    "style_key": key,
                    "x_bps_hz": x,
                    "cdf": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def draw_cdf(rates: dict[str, np.ndarray], output: Path) -> None:
    """Draw and save the K=10 empirical CDF figure."""
    fig, ax = plt.subplots(figsize=CANVAS_SINGLE)
    for label, key in CDF_SERIES:
        x, y = empirical_cdf(rates[key])
        kwargs = dict(style_for(key))
        for remove in ("marker", "ms", "mew", "mec", "mfc"):
            kwargs.pop(remove, None)
        kwargs["zorder"] = 10 if key == "ska" else 3
        ax.step(x, y, where="post", label=label, **kwargs)

    style_axes(ax)
    ax.set_xlabel("Per-user spectral efficiency (bps/Hz)")
    ax.set_ylabel("CDF")
    ax.set_xlim(0.0, float(np.ceil(max(values.max() for values in rates.values()))))
    ax.set_ylim(0.0, 1.02)
    style_legend(ax, loc="lower right")
    fig.tight_layout(pad=0.35)
    _assert_canvas(fig, FIG5_STEM)
    style_save(fig, output / FIG5_STEM)


# ---------------------------------------------------------------------------
# Fig. 6 -- convergence at K=30
# ---------------------------------------------------------------------------


def _pchip_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Shape-preserving monotone cubic Hermite interpolation (Fritsch-Carlson).

    Copied from ``scripts/plot/plot_v2_ablation_and_quintiles.py`` so the
    historical convergence curves are replayed with the same resampling rule.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if len(x) < 3:
        return np.interp(x_new, x, y)

    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros_like(y)

    same_sign = (delta[:-1] * delta[1:]) > 0.0
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    d_interior = np.zeros(len(y) - 2, dtype=float)
    d_interior[same_sign] = (w1[same_sign] + w2[same_sign]) / (
        w1[same_sign] / delta[:-1][same_sign] + w2[same_sign] / delta[1:][same_sign]
    )
    d[1:-1] = d_interior

    def _endpoint_slope(h0: float, h1: float, del0: float, del1: float) -> float:
        d_end = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1)
        if np.sign(d_end) != np.sign(del0):
            return 0.0
        if (np.sign(del0) != np.sign(del1)) and (abs(d_end) > abs(3.0 * del0)):
            return 3.0 * del0
        return float(d_end)

    d[0] = _endpoint_slope(h[0], h[1], delta[0], delta[1])
    d[-1] = _endpoint_slope(h[-1], h[-2], delta[-1], delta[-2])

    idx = np.clip(np.searchsorted(x, x_new, side="right") - 1, 0, len(x) - 2)
    t = (x_new - x[idx]) / h[idx]
    h00 = (1.0 + 2.0 * t) * (1.0 - t) ** 2
    h10 = t * (1.0 - t) ** 2
    h01 = t**2 * (3.0 - 2.0 * t)
    h11 = t**2 * (t - 1.0)
    return (
        h00 * y[idx]
        + h10 * h[idx] * d[idx]
        + h01 * y[idx + 1]
        + h11 * h[idx] * d[idx + 1]
    )


def smooth_train_log(
    frame: pd.DataFrame,
    max_step: float = MAX_STEP,
    ema_alpha: float = EMA_ALPHA,
    grid_step: float = GRID_STEP,
) -> dict[str, np.ndarray]:
    """Replay the historical EMA + 20-step PCHIP resampling of ``val_wsr``."""
    _require_columns(frame, {"step", "val_wsr"}, "training log")
    subset = (
        frame.loc[frame["step"] <= max_step, ["step", "val_wsr"]]
        .dropna()
        .drop_duplicates(subset=["step"], keep="last")
        .sort_values("step")
        .reset_index(drop=True)
    )
    if len(subset) < 2:
        raise ValueError("training log has fewer than two finite val_wsr rows")
    step = subset["step"].to_numpy(dtype=float)
    raw = subset["val_wsr"].to_numpy(dtype=float)
    if not np.all(np.diff(step) > 0):
        raise ValueError("training log steps are not strictly increasing after de-duplication")
    if not np.isfinite(raw).all():
        raise ValueError("training log contains non-finite val_wsr")

    smoothed = pd.Series(raw).ewm(alpha=ema_alpha, adjust=False).mean().to_numpy()
    last_step = float(step[-1])
    grid = np.concatenate(
        [[float(step[0])], np.arange(grid_step, last_step + 1e-6, grid_step, dtype=float)]
    )
    if len(grid) < 2:
        raise ValueError("training log is shorter than one interpolation grid step")
    if grid[0] < step[0] or grid[-1] > last_step:
        raise ValueError("interpolation grid falls outside the training log")
    plotted = _pchip_interpolate(step, smoothed, grid)
    return {
        "step": step,
        "raw": raw,
        "smoothed": smoothed,
        "grid": grid,
        "plotted": plotted,
    }


def build_convergence_table(
    curves: list[tuple[dict, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Tidy table of the resampled curves used by the convergence figure."""
    frames = []
    for series, curve in curves:
        raw_by_step = {
            int(round(step)): float(value)
            for step, value in zip(curve["step"], curve["raw"])
        }
        raw_at_grid = []
        for step in curve["grid"]:
            nearest = int(round(float(step)))
            if abs(float(step) - nearest) < 1e-9:
                raw_at_grid.append(raw_by_step.get(nearest, np.nan))
            else:
                raw_at_grid.append(np.nan)
        frame = pd.DataFrame(
            {
                "algorithm": series["label"],
                "style_key": series["key"],
                "step": curve["grid"],
                "val_wsr": curve["plotted"],
                "val_wsr_raw": raw_at_grid,
                "source": _relpath(PROJECT_ROOT / EXPECTED_SOURCES[series["source"]].path),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def draw_convergence(
    curves: list[tuple[dict, dict[str, np.ndarray]]],
    output: Path,
) -> None:
    """Draw and save the K=30 convergence figure."""
    fig, ax = plt.subplots(figsize=CANVAS_SINGLE)
    for series, curve in curves:
        if "custom" in series:
            kwargs = dict(series["custom"])
        else:
            kwargs = dict(style_for(series["key"]))
        ax.plot(
            curve["grid"],
            curve["plotted"],
            label=series["label"],
            markevery=MARKER_STRIDE,
            **kwargs,
        )

    style_axes(ax)
    ax.set_xlim(-180.0, 6180.0)  # keeps the first/last markers fully visible
    ax.set_xticks(np.arange(0.0, MAX_STEP + 1.0, 1000.0))
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Weighted Sum Rate (bps/Hz)")
    style_legend(ax, loc="lower right")
    fig.tight_layout(pad=0.35)
    _assert_canvas(fig, FIG6_STEM)
    style_save(fig, output / FIG6_STEM)


# ---------------------------------------------------------------------------
# Fig. 7 -- cross-K generalization
# ---------------------------------------------------------------------------


def validate_diff_sources(
    cross_frame: pd.DataFrame,
    metrics_frame: pd.DataFrame,
) -> dict[str, object]:
    """Validate the cross-K table and the per-K SKA-DU retraining ceiling."""
    _require_columns(
        cross_frame,
        {"train_K", "test_K", "WMMSE_100", "DEEPFP_CF", "AS_DUGNN"},
        "cross-K table",
    )
    cross = cross_frame.copy()
    for column in ("train_K", "test_K", "WMMSE_100", "DEEPFP_CF", "AS_DUGNN"):
        cross[column] = pd.to_numeric(cross[column], errors="raise")
    train_k_values = sorted({int(value) for value in cross["train_K"].unique()})
    if train_k_values != [50]:
        raise ValueError(f"cross-K table: expected a single train_K=50 row set, got {train_k_values}")
    cross = cross.sort_values("test_K").reset_index(drop=True)
    if cross["test_K"].duplicated().any():
        raise ValueError("cross-K table has duplicate test_K rows")
    if not cross["test_K"].isin([10, 20, 30, 40, 50]).all():
        raise ValueError("cross-K table has an unexpected test_K value")

    _require_columns(metrics_frame, {"K", "Algorithm", "Mean WSR"}, "comparison metrics")
    metrics = metrics_frame.copy()
    metrics["Algorithm"] = metrics["Algorithm"].astype(str).str.strip()
    metrics["K"] = pd.to_numeric(metrics["K"], errors="raise")
    metrics["Mean WSR"] = pd.to_numeric(metrics["Mean WSR"], errors="raise")

    def _rows(labels: set[str]) -> pd.Series:
        selected = metrics.loc[metrics["Algorithm"].isin(labels)]
        if selected.empty:
            raise ValueError(f"comparison metrics: no rows for {sorted(labels)}")
        if selected["K"].duplicated().any():
            raise ValueError(f"comparison metrics: conflicting rows for {sorted(labels)}")
        return selected.set_index("K")["Mean WSR"].sort_index()

    per_k_ska = _rows(
        {
            "TopK Association + AS-DUGNN",
            "Top-K Association + AS-DUGNN",
            "TopK Association + SKA-DU",
            "Top-K Association + SKA-DU",
            "SKA-DU",
        }
    )
    per_k_wmmse = _rows(
        {
            "TopK Association + WMMSE",
            "Top-K Association + WMMSE",
            "WMMSE",
        }
    )
    expected_k = sorted(int(value) for value in cross["test_K"])
    if sorted(int(value) for value in per_k_ska.index) != expected_k:
        raise ValueError("per-K SKA-DU ceiling K values do not match the cross-K table")
    if sorted(int(value) for value in per_k_wmmse.index) != expected_k:
        raise ValueError("per-K WMMSE K values do not match the cross-K table")

    per_k_ska_values = np.asarray([per_k_ska.loc[k] for k in expected_k], dtype=float)
    per_k_wmmse_values = np.asarray([per_k_wmmse.loc[k] for k in expected_k], dtype=float)
    wmmse_delta = np.abs(cross["WMMSE_100"].to_numpy(dtype=float) - per_k_wmmse_values)
    if float(wmmse_delta.max()) > 1e-3:
        raise ValueError(
            "cross-K WMMSE_100 disagrees with comparison_metrics WMMSE by "
            f"{float(wmmse_delta.max()):.3e} bps/Hz"
        )

    return {
        "train_k": train_k_values[0],
        "test_k": np.asarray(expected_k, dtype=int),
        "cross": {
            "wmmse": cross["WMMSE_100"].to_numpy(dtype=float),
            "deepfp": cross["DEEPFP_CF"].to_numpy(dtype=float),
            "ska": cross["AS_DUGNN"].to_numpy(dtype=float),
        },
        "ceiling": per_k_ska_values,
        "wmmse_delta_max": float(wmmse_delta.max()),
    }


def build_diff_table(diff: dict[str, object]) -> pd.DataFrame:
    """Tidy table of the four plotted curves (the ring marker reuses the ceiling rows)."""
    frames = []
    k_values = np.asarray(diff["test_k"], dtype=int)
    for key, label in DIFF_LABELS.items():
        frames.append(
            pd.DataFrame(
                {
                    "algorithm": label,
                    "style_key": key,
                    "K": k_values,
                    "wsr": np.asarray(diff["cross"][key], dtype=float),
                    "training_regime": "trained at K=50",
                }
            )
        )
    frames.append(
        pd.DataFrame(
            {
                "algorithm": DIFF_CEILING_LABEL,
                "style_key": "ska",
                "K": k_values,
                "wsr": np.asarray(diff["ceiling"], dtype=float),
                "training_regime": "retrained per K",
            }
        )
    )
    return pd.concat(frames, ignore_index=True)


def draw_diff(diff: dict[str, object], output: Path) -> None:
    """Draw and save the cross-K figure with the paper's ring/dot ceiling marker."""
    fig, ax = plt.subplots(figsize=CANVAS_SINGLE)
    k_values = np.asarray(diff["test_k"], dtype=int)
    for key, label in DIFF_LABELS.items():
        kwargs = dict(style_for(key))
        if key == "ska":
            kwargs["ms"] = 4.5  # matching inner dot size
        ax.plot(k_values, diff["cross"][key], label=label, **kwargs)

    # Per-K retrained SKA-DU: hollow ring with an inner solid dot.  Drawing the
    # ring with mfc="none" lets the coincident K=50 cross-K marker remain visible.
    ska = style_for("ska")
    ceiling = np.asarray(diff["ceiling"], dtype=float)
    ax.plot(
        k_values,
        ceiling,
        label=DIFF_CEILING_LABEL,
        color=ska["color"],
        ls=(0, (4, 2)),
        lw=1.25,
        marker="o",
        ms=7.5,
        mew=1.2,
        mfc="none",
        mec=ska["color"],
        zorder=9,
    )
    ax.plot(
        k_values,
        ceiling,
        ls="none",
        marker="o",
        ms=4.5,
        mfc=ska["color"],
        mec=ska["color"],
        mew=0.0,
        zorder=9.5,
        label="_nolegend_",
    )

    ax.axvline(
        float(diff["train_k"]),
        color="#777777",
        linestyle=":",
        linewidth=0.9,
        alpha=0.75,
        zorder=1,
    )
    style_axes(ax)
    ax.set_xlabel(r"Test Number of Users ($K_{\mathrm{test}}$)")
    ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
    ax.set_xticks(k_values)
    ax.set_xlim(float(k_values.min()) - 2.0, float(k_values.max()) + 2.0)

    # The ring and the centre dot are two artists, so a normal legend handle
    # would show only the dashed ring.  Overlay a compound proxy instead.
    handles, labels = ax.get_legend_handles_labels()
    ring_proxy = Line2D(
        [], [], color=ska["color"], ls=(0, (4, 2)), lw=1.25,
        marker="o", ms=7.5, mew=1.2, mfc="none", mec=ska["color"],
    )
    dot_proxy = Line2D(
        [], [], color=ska["color"], ls="none", marker="o",
        ms=4.5, mfc=ska["color"], mec=ska["color"], mew=0.0,
    )
    handles[labels.index(DIFF_CEILING_LABEL)] = (ring_proxy, dot_proxy)
    style_legend(
        ax,
        handles=handles,
        labels=labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower right",
    )
    fig.tight_layout(pad=0.35)
    _assert_canvas(fig, FIG7_STEM)
    style_save(fig, output / FIG7_STEM)


# ---------------------------------------------------------------------------
# Fig. 9 -- CSI-loss robustness
# ---------------------------------------------------------------------------


def _validate_sweep(frame: pd.DataFrame, x_column: str, source: str) -> np.ndarray:
    _require_columns(
        frame,
        {x_column, "DEEPFP_CF", "AS_DUGNN", "WMMSE", "G_R_WMMSE"},
        source,
    )
    sweep = frame.copy()
    sweep[x_column] = pd.to_numeric(sweep[x_column], errors="raise")
    sweep = sweep.sort_values(x_column).reset_index(drop=True)
    if sweep[x_column].duplicated().any():
        raise ValueError(f"{source}: duplicate {x_column} rows")
    if not np.allclose(sweep[x_column].to_numpy(dtype=float), np.arange(0.0, 1.0 + 1e-9, 0.1)):
        raise ValueError(f"{source}: expected drop ratios 0.0..1.0 in 0.1 steps")
    for column in ("DEEPFP_CF", "AS_DUGNN", "WMMSE", "G_R_WMMSE"):
        values = pd.to_numeric(sweep[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{source}: invalid {column} values")
    return sweep


def validate_sweeps(
    random_frame: pd.DataFrame,
    targeted_frame: pd.DataFrame,
    check_frame: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Validate the two absolute-WSR CSI-loss sweeps."""
    random = _validate_sweep(random_frame, "interference_drop_ratio", "random CSI sweep")
    targeted = _validate_sweep(
        targeted_frame, "weakest_complete_drop_ratio", "targeted CSI sweep"
    )
    for sweep, name in ((random, "random"), (targeted, "targeted")):
        for label, _, column in SWEEP_SERIES:
            if not np.isfinite(pd.to_numeric(sweep[column], errors="raise")).all():
                raise ValueError(f"{name} sweep: non-finite {label}")

    check_delta = None
    if check_frame is not None and not check_frame.empty:
        _require_columns(check_frame, {"drop0", "random", "targeted"}, "WMMSE baseline check")
        checks = (
            ("random", "interference_drop_ratio", 0.0, check_frame["drop0"].iloc[0]["WMMSE_mean"]),
            ("random", "interference_drop_ratio", 1.0, check_frame["random"].iloc[0]["1.0"]["WMMSE_mean"]),
            ("targeted", "weakest_complete_drop_ratio", 0.0, check_frame["drop0"].iloc[0]["WMMSE_mean"]),
            ("targeted", "weakest_complete_drop_ratio", 1.0, check_frame["targeted"].iloc[0]["1.0"]["WMMSE_mean"]),
        )
        rows = []
        for regime, x_column, ratio, archived_wsr in checks:
            sweep = random if regime == "random" else targeted
            source_wsr = float(
                sweep.loc[np.isclose(sweep[x_column], ratio), "WMMSE"].iloc[0]
            )
            rows.append(abs(source_wsr - float(archived_wsr)))
        check_delta = float(max(rows))
        if check_delta > 1e-5:
            raise ValueError(
                f"CSI sweep WMMSE disagrees with the archived baseline JSON by {check_delta:.3e}"
            )

    return {
        "panels": {
            "random": {
                "x": random["interference_drop_ratio"].to_numpy(dtype=float) * 100.0,
                "values": {
                    key: random[column].to_numpy(dtype=float)
                    for _, key, column in SWEEP_SERIES
                },
            },
            "targeted": {
                "x": targeted["weakest_complete_drop_ratio"].to_numpy(dtype=float) * 100.0,
                "values": {
                    key: targeted[column].to_numpy(dtype=float)
                    for _, key, column in SWEEP_SERIES
                },
            },
        },
        "check_delta_max": check_delta,
    }


def build_robustness_table(sweeps: dict[str, object]) -> pd.DataFrame:
    """Tidy table of both CSI-loss panels."""
    frames = []
    for panel_name, panel_title in (
        ("random", "(a) Random Interference CSI Drop"),
        ("targeted", "(b) Targeted Weak-Link CSI Drop"),
    ):
        panel = sweeps["panels"][panel_name]
        for label, key, _ in SWEEP_SERIES:
            frames.append(
                pd.DataFrame(
                    {
                        "panel": panel_name,
                        "panel_title": panel_title,
                        "algorithm": label,
                        "style_key": key,
                        "x_percent": panel["x"],
                        "wsr": panel["values"][key],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def draw_robustness(sweeps: dict[str, object], output: Path) -> None:
    """Draw and save the two-panel absolute-WSR robustness figure."""
    fig, axs = plt.subplots(1, 2, figsize=CANVAS_WIDE)
    panels = (
        ("random", r"$\rho_{\mathrm{rand}}$ (%)", "(a) Random Interference CSI Drop", "upper right"),
        ("targeted", r"$\rho_{\mathrm{targ}}$ (%)", "(b) Targeted Weak-Link CSI Drop", "lower left"),
    )
    for ax, (panel_name, xlabel, title, legend_loc) in zip(axs, panels):
        panel = sweeps["panels"][panel_name]
        for label, key, _ in SWEEP_SERIES:
            ax.plot(
                panel["x"],
                panel["values"][key],
                label=label,
                **dict(style_for(key)),
            )
        style_axes(ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Weighted Sum Rate (bps/Hz)")
        ax.set_title(title, loc="left", fontsize=9.5, pad=4.0)
        ax.set_xticks(np.arange(0.0, 100.0 + 1.0, 20.0))
        ax.set_xlim(-2.5, 102.5)  # keep endpoint markers fully visible
        style_legend(ax, loc=legend_loc)
    fig.tight_layout(pad=0.35, w_pad=1.2)
    _assert_canvas(fig, FIG9_STEM)
    style_save(fig, output / FIG9_STEM)


# ---------------------------------------------------------------------------
# Provenance records
# ---------------------------------------------------------------------------


def verify_historical_fingerprints() -> list[dict[str, object]]:
    """Return every expected file whose fingerprint does not match the archive."""
    problems: list[dict[str, object]] = []
    for key, spec in {**EXPECTED_SOURCES, **EXPECTED_PAPER_PDFS}.items():
        path = PROJECT_ROOT / spec.path
        if not path.exists():
            problems.append(
                {
                    "key": key,
                    "path": spec.path,
                    "expected_sha256": spec.sha256,
                    "actual_sha256": None,
                    "reason": "missing",
                }
            )
            continue
        actual = sha256_file(path)
        if actual != spec.sha256:
            problems.append(
                {
                    "key": key,
                    "path": spec.path,
                    "expected_sha256": spec.sha256,
                    "actual_sha256": actual,
                    "reason": "sha256 mismatch",
                }
            )
    return problems


def _source_record(key: str, spec: SourceSpec, rows: int | None = None) -> dict[str, object]:
    path = PROJECT_ROOT / spec.path
    record: dict[str, object] = {
        "key": key,
        "path": spec.path,
        "kind": spec.kind,
        "role": spec.role,
        "bytes": int(path.stat().st_size),
        "mtime_utc": _utc_mtime(path),
        "sha256": sha256_file(path),
        "expected_sha256": spec.sha256,
        "matches_expected": sha256_file(path) == spec.sha256,
    }
    if rows is not None:
        record["rows"] = int(rows)
    return record


def _output_record(path: Path) -> dict[str, object]:
    record: dict[str, object] = {
        "path": _relpath(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }
    if path.suffix.lower() == ".png":
        width, height = _png_size(path)
        record["pixel_size"] = [width, height]
    return record


def write_history_sources(
    output: Path,
    row_counts: dict[str, int | None],
    source_problems: list[dict[str, object]],
    outputs: dict[str, dict[str, Path]],
) -> Path:
    """Write the machine-readable provenance and transformation record."""
    now = datetime.now(tz=timezone.utc).isoformat(timespec="seconds")
    script_path = Path(__file__).resolve()
    style_path = PROJECT_ROOT / "src" / "cf_mimo" / "viz" / "tcom_r2.py"

    figures: dict[str, object] = {
        FIG5_STEM: {
            "paper_pdf": _source_record(
                f"paper_pdf_{FIG5_STEM}", EXPECTED_PAPER_PDFS[FIG5_STEM]
            ),
            "canvas_inches": list(CANVAS_SINGLE),
            "dpi": SAVE_DPI,
            "sources": [_source_record("k10_rates", EXPECTED_SOURCES["k10_rates"], row_counts["k10_rates"])],
            "series": [
                {"label": label, "style_key": key, "source_column": "rate_bps_hz"}
                for label, key in CDF_SERIES
            ],
            "transformations": [
                "Filter the four paper algorithms and validate 100 maps x 10 fades x 10 users = 10,000 rates each (40,000 rows total).",
                "Build an unsmoothed right-continuous empirical CDF at every unique rate, prepend (0, 0), and draw with ax.step(where='post').",
                "No smoothing, clipping, or user removal; exact zeros would be retained.",
                "Shared line widths (1.35 pt baselines, 1.8 pt SKA-DU) without discrete markers on the empirical CDF.",
                "xlim = [0, ceil(max rate) = 22], ylim = [0, 1.02].",
            ],
            "notes": [
                "The PDF hash matches output_sha256.per_user_rate_cdf_K10.pdf in the adjacent plot_metadata.json, and the K10 source hash matches input_sha256.K10.",
            ],
            "outputs": {key: _output_record(path) for key, path in outputs[FIG5_STEM].items()},
        },
        FIG6_STEM: {
            "paper_pdf": _source_record(
                f"paper_pdf_{FIG6_STEM}", EXPECTED_PAPER_PDFS[FIG6_STEM]
            ),
            "canvas_inches": list(CANVAS_SINGLE),
            "dpi": SAVE_DPI,
            "sources": [
                _source_record(series["source"], EXPECTED_SOURCES[series["source"]], row_counts[series["source"]])
                for series in CONVERGENCE_SERIES
            ],
            "series": [
                {
                    "label": series["label"],
                    "style_key": series["key"],
                    "source_column": "val_wsr",
                    "style": "paper (blue ladder for the two arms)" if "custom" in series else "shared tcom_r2 palette",
                }
                for series in CONVERGENCE_SERIES
            ],
            "transformations": [
                "Read val_wsr for step <= 6000, drop NaN, keep the last row per step, and sort by step (31 source points).",
                "Apply EMA smoothing alpha=0.45 with adjust=False, preserving the step=1 initial value.",
                "Resample at step 1 plus a 20-step grid through step 6000 and interpolate with the Fritsch-Carlson PCHIP routine from the original script.",
                "Draw markers every 30 grid points (~600 training steps) to avoid a dense marker band.",
                "xlim = [-180, 6180] so the first and last markers are not clipped; y limits remain autoscaled.",
            ],
            "notes": [
                "The PDF labels are the paper labels: proposed SKA-DU plus the two SKA-DU arms. The old script's 'Arm 1/Arm 2' legend text is not reused.",
                "No plot_metadata.json exists for this figure; provenance is the frozen convergence_k30 logs (mtime 22:59-23:03 on 2026-11-02) and the PDF creation time 23:04:18.",
            ],
            "outputs": {key: _output_record(path) for key, path in outputs[FIG6_STEM].items()},
        },
        FIG7_STEM: {
            "paper_pdf": _source_record(
                f"paper_pdf_{FIG7_STEM}", EXPECTED_PAPER_PDFS[FIG7_STEM]
            ),
            "canvas_inches": list(CANVAS_SINGLE),
            "dpi": SAVE_DPI,
            "sources": [
                _source_record("cross_k", EXPECTED_SOURCES["cross_k"], row_counts["cross_k"]),
                _source_record(
                    "comparison_metrics",
                    EXPECTED_SOURCES["comparison_metrics"],
                    row_counts["comparison_metrics"],
                ),
            ],
            "series": [
                {"label": label, "style_key": key, "source_column": column}
                for key, label, column in (
                    ("wmmse", DIFF_LABELS["wmmse"], "WMMSE_100"),
                    ("deepfp", DIFF_LABELS["deepfp"], "DEEPFP_CF"),
                    ("ska", DIFF_LABELS["ska"], "AS_DUGNN"),
                )
            ]
            + [
                {
                    "label": DIFF_CEILING_LABEL,
                    "style_key": "ska",
                    "source_column": "Mean WSR (TopK Association + AS-DUGNN rows)",
                }
            ],
            "transformations": [
                "Use train_K=50 rows from diff_user_compare_crossK.csv for the cross-K curves (test K = 10,20,30,40,50).",
                "Relabel the historical AS_DUGNN column as SKA-DU (trained at K=50); docs/experiments/as_dugnn_v2_paper_reference.md section 4.3 identifies it as the K=50-trained proposed model.",
                "Take the per-K retrained SKA-DU ceiling from comparison_metrics_all_K.csv rows 'TopK Association + AS-DUGNN' (legacy alias).",
                "Cross-check WMMSE_100 against 'TopK Association + WMMSE' in the same metrics file (max abs difference 3.47e-6 bps/Hz, below tolerance 1e-3).",
                "Draw the per-K ceiling as a hollow orange circle (ms=7.5, mew=1.2) plus an inner solid orange dot (ms=4.5); the cross-K SKA-DU marker also uses ms=4.5 so the K=50 points nest inside the ring.",
                "Keep the historical gray dotted vertical line at train_K=50; xlim = [8, 52].",
            ],
            "notes": [
                "The repository-wide alias table maps AS_DUGNN to ADAPTIVE_UNFOLDING. This historical figure deliberately overrides that mapping: the paper's legend and section 4.3 call the series SKA-DU.",
                "The current comparison_metrics_all_K.csv was promoted on 2026-11-07 with ~1e-6 changes versus the .preR3.bak file; the 2026-11-01 paper PDF is unaffected at plotted resolution.",
            ],
            "outputs": {key: _output_record(path) for key, path in outputs[FIG7_STEM].items()},
        },
        FIG9_STEM: {
            "paper_pdf": _source_record(
                f"paper_pdf_{FIG9_STEM}", EXPECTED_PAPER_PDFS[FIG9_STEM]
            ),
            "canvas_inches": list(CANVAS_WIDE),
            "dpi": SAVE_DPI,
            "sources": [
                _source_record("csi_random", EXPECTED_SOURCES["csi_random"], row_counts["csi_random"]),
                _source_record("csi_targeted", EXPECTED_SOURCES["csi_targeted"], row_counts["csi_targeted"]),
                _source_record(
                    "csi_wmmse_check",
                    EXPECTED_SOURCES["csi_wmmse_check"],
                    row_counts["csi_wmmse_check"],
                ),
            ],
            "series": [
                {
                    "label": label,
                    "style_key": key,
                    "source_column": column,
                    "iteration_budget": "100" if key == "gr" else ("5" if key == "wmmse" else None),
                }
                for label, key, column in SWEEP_SERIES
            ],
            "transformations": [
                "Convert each sweep's drop ratio to percent: random uses interference_drop_ratio*100, targeted uses weakest_complete_drop_ratio*100.",
                "Plot absolute WSR (no RZF normalization); the RZF/RZF_perfectCSI columns are intentionally outside the paper's comparison lineup and are not plotted.",
                "Relabel AS_DUGNN as SKA-DU; keep the WMMSE column as the 5-iteration baseline and G_R_WMMSE as the 100-iteration baseline.",
                "Cross-check the drop-0 and drop-1 WMMSE values against imperfect_csi_wmmse_baselines.json (max abs difference 2.23e-7 bps/Hz).",
                "Two panels share no y-axis; x limits [-2.5, 102.5] keep the endpoint markers visible; x labels are rho_rand (%) and rho_targ (%).",
            ],
            "notes": [
                "The targeted 100% sweep is retained exactly (WMMSE=0, G-R-WMMSE=0, DeepFP-CF=1.53, SKA-DU=0.43 bps/Hz); no rows are dropped.",
                "The baseline_v3 PDF is newer than the paper_final copy and reflects the R3 G-R-WMMSE sweep update.",
            ],
            "outputs": {key: _output_record(path) for key, path in outputs[FIG9_STEM].items()},
        },
    }

    payload = {
        "schema": 1,
        "generated_utc": now,
        "script": {
            "path": _relpath(script_path),
            "sha256": sha256_file(script_path),
        },
        "shared_style": {
            "path": _relpath(style_path),
            "sha256": sha256_file(style_path),
        },
        "policy": [
            "Read-only replay: no model training, inference, or evaluation is performed.",
            "Only the JSON/CSV/PDF/PNG files under the --output directory are written.",
            "Historical figures and archived sources under plots/ and compare/ are never modified.",
        ],
        "figures": figures,
        "version_resolution": VERSION_RESOLUTION,
        "doubts": [
            {
                "item": "Fig. 9 paper_final vs baseline_v3",
                "detail": "The paper_final copy predates the R3 G-R-WMMSE update; baseline_v3 is newer and is used here as instructed.",
            },
            {
                "item": "AS-DUGNN naming",
                "detail": "The archived column/label AS_DUGNN is treated as SKA-DU for figures 7 and 9, following docs/experiments/as_dugnn_v2_paper_reference.md; the shared ALIASES table would otherwise map it to sparse unfolding.",
            },
            {
                "item": "Fig. 7 per-K ceiling source promotion",
                "detail": "comparison_metrics_all_K.csv was re-promoted after the paper PDF was made; relevant rows differ by ~1e-6 bps/Hz, far below the plotted line width.",
            },
            {
                "item": "No plot metadata for Figs. 6/7/9",
                "detail": "Provenance there rests on frozen file mtimes, the reference document, and the PDF text labels extracted from the current paper PDFs.",
            },
        ],
        "verification": {
            "source_fingerprint_problems": source_problems,
            "all_expected_sources_match": not source_problems,
            "source_hashes_checked": len(EXPECTED_SOURCES) + len(EXPECTED_PAPER_PDFS),
            "cross_checks": {
                "fig7_wmmse_max_abs_delta_bps_hz": row_counts.get("fig7_wmmse_delta"),
                "fig9_wmmse_baseline_json_max_abs_delta_bps_hz": row_counts.get("fig9_check_delta"),
            },
        },
    }
    target = output / "history_sources.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _load_wmmse_check(path: Path) -> pd.DataFrame:
    """Load the archived WMMSE/GR-WMMSE check JSON as a one-row frame."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(
        [
            {
                "drop0": payload["drop0"],
                "random": payload["random"],
                "targeted": payload["targeted"],
            }
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="directory for the four figures, four CSV tables, and history_sources.json",
    )
    parser.add_argument(
        "--allow-drifted-sources",
        action="store_true",
        help="continue if an archived source hash differs from the recorded fingerprint",
    )
    args = parser.parse_args(argv)
    output = Path(args.output)
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    problems = verify_historical_fingerprints()
    if problems and not args.allow_drifted_sources:
        details = "\n".join(
            f"  - {item['path']}: {item['reason']} (expected {item['expected_sha256']})"
            for item in problems
        )
        raise SystemExit(
            "historical source fingerprints do not match the paper archive:\n"
            f"{details}\n"
            "Refusing to redraw a different dataset. Pass --allow-drifted-sources "
            "only if this is intentional."
        )
    if problems:
        for item in problems:
            print(f"[warn] drifted source: {item['path']} ({item['reason']})")

    setup_style()

    # ---- load archived inputs -------------------------------------------------
    k10_raw = _read_csv(PROJECT_ROOT / EXPECTED_SOURCES["k10_rates"].path)
    rates = validate_k10(k10_raw)

    conv_raw = {
        series["source"]: _read_csv(PROJECT_ROOT / EXPECTED_SOURCES[series["source"]].path)
        for series in CONVERGENCE_SERIES
    }
    conv_curves: list[tuple[dict, dict[str, np.ndarray]]] = []
    for series in CONVERGENCE_SERIES:
        curve = smooth_train_log(conv_raw[series["source"]])
        if abs(float(curve["step"][-1]) - MAX_STEP) > 1e-9:
            raise ValueError(
                f"{series['source']}: training log ends at step {curve['step'][-1]}, expected {MAX_STEP}"
            )
        conv_curves.append((series, curve))

    cross_raw = _read_csv(PROJECT_ROOT / EXPECTED_SOURCES["cross_k"].path)
    metrics_raw = _read_csv(PROJECT_ROOT / EXPECTED_SOURCES["comparison_metrics"].path)
    diff = validate_diff_sources(cross_raw, metrics_raw)

    random_raw = _read_csv(PROJECT_ROOT / EXPECTED_SOURCES["csi_random"].path)
    targeted_raw = _read_csv(PROJECT_ROOT / EXPECTED_SOURCES["csi_targeted"].path)
    check_raw = _load_wmmse_check(PROJECT_ROOT / EXPECTED_SOURCES["csi_wmmse_check"].path)
    sweeps = validate_sweeps(random_raw, targeted_raw, check_raw)

    # ---- build plot tables ----------------------------------------------------
    cdf_table = build_cdf_table(rates)
    convergence_table = build_convergence_table(conv_curves)
    diff_table = build_diff_table(diff)
    robustness_table = build_robustness_table(sweeps)

    # ---- draw and save figures ------------------------------------------------
    draw_cdf(rates, output)
    draw_convergence(conv_curves, output)
    draw_diff(diff, output)
    draw_robustness(sweeps, output)

    # ---- write the four plot tables ------------------------------------------
    tables = {
        FIG5_STEM: cdf_table,
        FIG6_STEM: convergence_table,
        FIG7_STEM: diff_table,
        FIG9_STEM: robustness_table,
    }
    for stem, table in tables.items():
        table.to_csv(output / f"{stem}.csv", index=False)

    # ---- collect outputs and provenance --------------------------------------
    outputs: dict[str, dict[str, Path]] = {}
    for stem in tables:
        outputs[stem] = {
            "pdf": output / f"{stem}.pdf",
            "png": output / f"{stem}.png",
            "csv": output / f"{stem}.csv",
        }
        for path in outputs[stem].values():
            if not path.exists() or path.stat().st_size == 0:
                raise RuntimeError(f"expected output was not written: {path}")

    expected_pixels = {
        FIG5_STEM: (int(CANVAS_SINGLE[0] * SAVE_DPI), int(CANVAS_SINGLE[1] * SAVE_DPI)),
        FIG6_STEM: (int(CANVAS_SINGLE[0] * SAVE_DPI), int(CANVAS_SINGLE[1] * SAVE_DPI)),
        FIG7_STEM: (int(CANVAS_SINGLE[0] * SAVE_DPI), int(CANVAS_SINGLE[1] * SAVE_DPI)),
        FIG9_STEM: (int(CANVAS_WIDE[0] * SAVE_DPI), int(CANVAS_WIDE[1] * SAVE_DPI)),
    }
    for stem, expected in expected_pixels.items():
        actual = _png_size(outputs[stem]["png"])
        if actual != expected:
            raise RuntimeError(f"{stem}.png is {actual}, expected fixed canvas {expected}")

    row_counts: dict[str, int | None] = {
        "k10_rates": len(k10_raw),
        "conv_ska_du": len(conv_raw["conv_ska_du"]),
        "conv_deepfp_cf": len(conv_raw["conv_deepfp_cf"]),
        "conv_arm2": len(conv_raw["conv_arm2"]),
        "conv_arm1": len(conv_raw["conv_arm1"]),
        "cross_k": len(cross_raw),
        "comparison_metrics": len(metrics_raw),
        "csi_random": len(random_raw),
        "csi_targeted": len(targeted_raw),
        "csi_wmmse_check": None,
        "fig7_wmmse_delta": diff["wmmse_delta_max"],
        "fig9_check_delta": sweeps["check_delta_max"],
    }
    history_path = write_history_sources(output, row_counts, problems, outputs)

    print(f"[history] sources checked: {len(EXPECTED_SOURCES) + len(EXPECTED_PAPER_PDFS)}")
    print(f"[history] figures: 4 pdf + 4 png; tables: 4 csv")
    print(f"[history] provenance: {history_path}")
    for stem in tables:
        print(f"[plot] {outputs[stem]['pdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
