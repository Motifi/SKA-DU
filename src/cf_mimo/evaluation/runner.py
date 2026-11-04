# -*- coding: utf-8 -*-
"""The metric-parameterized evaluation loop shared by compare_wsr / compare_sinr."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict

import torch

from cf_mimo.physics import cal_weighted_sum_rate

from .config import ALGO_REGISTRY, PAPER_ALGO_REGISTRY, EvalConfig
from .heads import (
    ASSOC_BUILDERS,
    GPU_HEADS,
    sinr_metric,
    wsr_metric,
)
from .pools import run_grwmmse_pool_returnV, run_wmmse_pool_returnV
from .util import _get_noise_power, _prepare_weights, _sync_if_cuda

# =========================================================
# Evaluate all algorithms on one map's fading batch
# =========================================================
@torch.inference_mode()
def eval_all_metrics(cf, H_set_cpu: torch.Tensor, models: dict, cfg: EvalConfig,
                     device: torch.device, pool, metric_fn: Callable):
    """
    H_set_cpu: [B,M,N,K] complex on CPU (unscaled)
    metric_fn(cf, H, V, S, wB, noise) -> per-sample metric tensor ([B] for WSR,
                                                                    [B,K] for SINR)

    Returns:
      detailed: dict[algo_label] = metric tensor (detached, on CPU)
      time_info: dict[algo_label] = avg time per sample (seconds)
    """
    Btot = H_set_cpu.size(0)
    detailed: Dict[str, torch.Tensor] = {}
    time_info: Dict[str, float] = {}

    real_noise = _get_noise_power(cf)
    scale_factor = 1.0 / math.sqrt(real_noise)

    H_scaled_cpu = H_set_cpu * scale_factor
    wB_cpu = _prepare_weights(H_scaled_cpu)
    wB_gpu = wB_cpu.to(device=device, dtype=torch.float32)
    wB_metric = wB_cpu.to(torch.float64)

    need_gpu = any(
        cfg.should_run(algo_key)
        and (algo_key not in PAPER_ALGO_REGISTRY or algo_key in cfg.algorithms)
        and all(models.get(name) is not None for name in spec["needs"])
        and spec["head"] not in {"wmmse", "grwmmse"}
        for algo_key, spec in {**ALGO_REGISTRY, **PAPER_ALGO_REGISTRY}.items()
    )

    H_gpu = H_set_cpu.to(device) if need_gpu else None
    H_scaled = (H_gpu * scale_factor).to(torch.complex64) if H_gpu is not None else None

    H_list = [H_set_cpu[j].contiguous() for j in range(Btot)]
    weights_list = [wB_cpu[j].contiguous() for j in range(Btot)]

    ctx = {
        "cf": cf,
        "cfg": cfg,
        "device": device,
        "models": models,
        "H_set_cpu": H_set_cpu,
        "H_gpu": H_gpu,
        "H_scaled": H_scaled,
        "wB_cpu": wB_cpu,
        "wB_gpu": wB_gpu,
        "H_list": H_list,
        "weights_list": weights_list,
        "real_noise": real_noise,
        "cache": {},
    }

    for algo_key in dict.fromkeys(cfg.algorithms):
        if algo_key == "all":
            continue
        spec = ALGO_REGISTRY.get(algo_key) or PAPER_ALGO_REGISTRY.get(algo_key)
        if spec is None:
            print(f"[Warn] Unknown algorithm key skipped: {algo_key}")
            continue
        if any(models.get(name) is None for name in spec["needs"]):
            continue

        S_cpu, S_gpu, topo_dt = ASSOC_BUILDERS[spec["assoc"]](ctx)

        if spec["head"] in ("wmmse", "grwmmse"):
            t0 = time.perf_counter()
            S_list = [S_cpu[j].contiguous() for j in range(Btot)]
            if spec["head"] == "wmmse":
                V_list = run_wmmse_pool_returnV(
                    pool, cf, H_list, S_list, weights_list, real_noise, int(cfg.wmmse_it_fixedS))
            else:
                V_list = run_grwmmse_pool_returnV(
                    pool, cf, H_list, S_list, weights_list, real_noise, int(cfg.wmmse_it_fixedS))

            if spec["head"] == "wmmse":
                V0 = torch.zeros((cf.M, cf.N, cf.K), dtype=torch.complex128)
                V_list = [v if v is not None else V0 for v in V_list]
            elif any(v is None for v in V_list):
                raise RuntimeError("G-R-WMMSE worker returned None for at least one sample.")

            H_B = torch.stack(H_list, dim=0).to(torch.complex128)
            S_B = torch.stack(S_list, dim=0).to(torch.float32)
            V_B = torch.stack(V_list, dim=0).to(torch.complex128)
            metric = metric_fn(cf, H_B, V_B, S_B, wB_metric, real_noise).detach().cpu()
            dt = time.perf_counter() - t0

        else:
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            V = GPU_HEADS[spec["head"]](ctx, S_gpu)
            metric = metric_fn(cf, H_gpu, V, S_gpu, wB_metric, real_noise).detach().cpu()
            _sync_if_cuda(device)
            dt = time.perf_counter() - t0

        detailed[spec["label"]] = metric
        time_info[spec["label"]] = (topo_dt + dt) / Btot

    return detailed, time_info
