# -*- coding: utf-8 -*-
"""Seeding, thread limits, noise/weight preparation and batch association."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from cf_mimo.physics import (
    NetWorkConfig,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    cal_weighted_sum_rate,
    device_select,
    gen_channel,
    gen_model,
)
from cf_mimo.solvers import (
    grwmmse_solver_fixedS,
    select_topk_association,
    wmmse_solver_fixedS_jt,
)

# =========================================================
# Utilities
# =========================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def setup_thread_limits(num_torch_threads: int = 1):
    num_torch_threads = max(1, int(num_torch_threads))
    try:
        torch.set_num_threads(num_torch_threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _get_noise_power(cf) -> float:
    n = getattr(cf, "noise_power", None)
    if n is None and hasattr(cf, "config"):
        n = getattr(cf.config, "noise_power", None)
    if n is None:
        raise AttributeError("Cannot find noise_power in cf or cf.config. Please set NetWorkConfig.noise_power.")
    return float(n)


def _prepare_weights(H_scaled: torch.Tensor) -> torch.Tensor:
    """
    H_scaled: [B,M,N,K] complex
    returns: [B,K] float32, normalized to mean=1 per sample
    """
    user_energy = (H_scaled.abs() ** 2).sum(dim=(1, 2))
    w_raw = 1.0 / (torch.sqrt(user_energy) + 1e-6)
    w_mean = w_raw.mean(dim=1, keepdim=True)
    return (w_raw / w_mean.clamp_min(1e-9)).to(torch.float32)


@torch.inference_mode()
def build_topk_association_batch(H_unscaled: torch.Tensor, cf) -> torch.Tensor:
    """
    H_unscaled: [B,M,N,K] complex on CPU or GPU
    returns:    [B,M,K] float32
    """
    return select_topk_association(
        H_unscaled,
        ap_limit=int(cf.AP_limit),
        ue_limit=int(cf.UE_limit),
    ).to(torch.float32)
