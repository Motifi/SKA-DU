# -*- coding: utf-8 -*-
"""Channel-distribution transforms used by the generalization experiments."""
from __future__ import annotations

import math

import pandas as pd
import torch


def get_steering_vector_los(H_shape, N_antennas, device):
    if len(H_shape) != 4:
        raise ValueError(f"Unsupported H_shape: {H_shape}")
    B, M, N, K = H_shape
    # Fixed AoA seed: when an experiment sweeps k_factor / strength along its
    # x-axis the same base channels must keep the same physical LoS arrival
    # directions.  Drawing angles from the global RNG here would resample them
    # at every x point, so the curve would carry a random-angle sawtooth
    # unrelated to the sweep.  A private CPU generator makes the angles a
    # deterministic function of (B, M, K) only.
    g = torch.Generator(device="cpu").manual_seed(12345)
    aoa = (2 * torch.pi * torch.rand((B, M, 1, K), generator=g)).to(device)
    n_idx = torch.arange(N, device=device).view(1, 1, N, 1)
    phases = torch.pi * torch.sin(aoa) * n_idx
    return torch.exp(-1j * phases).reshape(H_shape)


def apply_rayleigh_variance(H_base, variance_scale):
    # 保持论文口径：测试分布改成不同 Rayleigh 方差
    return H_base * math.sqrt(float(variance_scale))


def apply_rician_transition(H_base, k_factor, N=4):
    # 用同一批 nominal H_base，逐步引入结构化 LOS，形成 Rayleigh -> Rician 过渡
    # RMS (not mean-amplitude) path gain: |H_los_unit| == 1 per entry, so scaling
    # by sqrt(mean |h|^2) makes the LOS term carry exactly the base channel's
    # average power.  A mean-amplitude gain loses 21.5% of the power at large
    # k_factor, which would make the sweep partly a power sweep.
    path_gain = H_base.abs().pow(2).mean(dim=2, keepdim=True).sqrt()
    H_los_unit = get_steering_vector_los(H_base.shape, N, H_base.device)
    H_los_scaled = H_los_unit * path_gain
    alpha = math.sqrt(float(k_factor) / (float(k_factor) + 1.0))
    beta = math.sqrt(1.0 / (float(k_factor) + 1.0))
    return alpha * H_los_scaled + beta * H_base


def apply_los_adjustment(H_base, los_strength, N=4):
    """Add a scaled LOS component to ``H_base`` using the same path-gain model."""
    # RMS path gain, matching apply_rician_transition (see the note there).
    path_gain = H_base.abs().pow(2).mean(dim=2, keepdim=True).sqrt()
    H_los_unit = get_steering_vector_los(H_base.shape, N, H_base.device)
    H_los_scaled = H_los_unit * path_gain
    return H_base + float(los_strength) * H_los_scaled


def convert_to_percent(df: pd.DataFrame, x_col: str, ref_x: float | None = None) -> pd.DataFrame:
    """Express every algorithm column at each ``x`` as a percentage of G-R-WMMSE at the same ``x``.

    Row-wise normalization ``df[col] / df[ref_col] * 100`` guarantees that the
    100 % horizontal line in the generalization plot represents G-R-WMMSE at each
    evaluated channel condition rather than conflating channel-capacity changes
    with model degradation. Both ``G_R_WMMSE`` and legacy ``GR_WMMSE`` are accepted.
    """
    df = df.copy()
    ref_col = "G_R_WMMSE" if "G_R_WMMSE" in df.columns else (
        "GR_WMMSE" if "GR_WMMSE" in df.columns else None
    )
    if ref_col is None:
        raise ValueError(
            f"no G-R-WMMSE reference column in {df.columns.tolist()} "
            "(expected 'G_R_WMMSE' or legacy 'GR_WMMSE')"
        )
    denom = pd.to_numeric(df[ref_col], errors="coerce")
    if (denom <= 0).any() or denom.isna().any():
        raise ValueError(f"Invalid G-R-WMMSE denominator values in column {ref_col}")

    algo_cols = [c for c in df.columns if c != x_col and pd.api.types.is_numeric_dtype(df[c])]
    algo_cols = [ref_col] + [c for c in algo_cols if c != ref_col]

    out = df[[x_col]].copy()
    for col in algo_cols:
        out[col] = df[col] / denom * 100.0
    return out


__all__ = [
    "get_steering_vector_los",
    "apply_rayleigh_variance",
    "apply_rician_transition",
    "apply_los_adjustment",
    "convert_to_percent",
]
