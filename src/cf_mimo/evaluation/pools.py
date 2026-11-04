# -*- coding: utf-8 -*-
"""Persistent WMMSE / G-R-WMMSE worker pools."""

from __future__ import annotations

import time
from multiprocessing import cpu_count, get_context
from typing import Any, Callable, List, Optional

import torch

from cf_mimo.physics import NetWorkConfig, cal_weighted_sum_rate, gen_model
from cf_mimo.solvers import grwmmse_solver_fixedS, wmmse_solver_fixedS_jt

# =========================================================
# Persistent pool for WMMSE (returns V)
# =========================================================
def _init_worker(num_threads: int):
    import os
    import torch as _torch
    t = max(1, int(num_threads))
    _torch.set_num_threads(t)
    os.environ["OMP_NUM_THREADS"] = str(t)
    os.environ["MKL_NUM_THREADS"] = str(t)
    os.environ["NUMEXPR_NUM_THREADS"] = str(t)


def make_persistent_pool(workers: int, threads_per_worker: int, maxtasksperchild: int):
    n_workers = max(1, min(int(workers), cpu_count()))
    ctx = get_context("spawn")
    pool = ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(int(threads_per_worker),),
        maxtasksperchild=int(maxtasksperchild),
    )
    return ctx, pool


def _wmmse_worker_returnV(args):
    """
    args = (H_np, S_np, weights_np, cf_dict, noise_power, iters)
    return: V_np complex128 [M,N,K] or None
    """
    H_np, S_np, weights_np, cf_dict, noise_power, iters = args
    H = torch.from_numpy(H_np).to(torch.complex128)
    S = torch.from_numpy(S_np).to(torch.float32)
    w = torch.from_numpy(weights_np).to(torch.float64)

    cf = NetWorkConfig(**cf_dict)
    cf_net = gen_model(cf)

    try:
        V = wmmse_solver_fixedS_jt(
            H=H,
            S=S,
            P_max=float(cf_net.P_max),
            noise=float(noise_power),
            max_iter=int(iters),
            user_weights=w,
            V_init=None,
            delta=1e-6,
            return_trace=False,
        )
        return V.detach().cpu().numpy()
    except Exception:
        return None


def _grwmmse_worker_returnV(args):
    H_np, S_np, weights_np, cf_dict, noise_power, iters = args
    H = torch.from_numpy(H_np).to(torch.complex128)
    S = torch.from_numpy(S_np).to(torch.float32)
    w = torch.from_numpy(weights_np).to(torch.float64)

    try:
        V = grwmmse_solver_fixedS(
            H=H,
            S=S,
            P_max=float(cf_dict["P_max"]),
            noise=float(noise_power),
            max_iter=int(iters),
            user_weights=w,
            V_init=None,
            delta=1e-6,
            rho_tilde=None,
            mode="parallel",
            return_trace=False,
        )
        return V.detach().cpu().numpy()
    except Exception:
        return None


def _run_solver_pool_returnV(pool, worker, cf, H_list, S_list, weights_list, noise_power, iters):
    cfg_obj = getattr(cf, "config", None)

    def _cfg_get(name: str, default):
        if cfg_obj is None:
            return default
        return getattr(cfg_obj, name, default)

    cf_dict = {
        "M": int(getattr(cf, "M")),
        "N": int(getattr(cf, "N")),
        "K": int(getattr(cf, "K")),
        "P_max": float(getattr(cf, "P_max")),
        "AP_limit": int(getattr(cf, "AP_limit")),
        "UE_limit": int(getattr(cf, "UE_limit")),
        "area_size": float(_cfg_get("area_size", 650.0)),
        "min_ap_distance": float(_cfg_get("min_ap_distance", 20.0)),
        "seed": int(_cfg_get("seed", 0)),
        "use_hotspot": bool(_cfg_get("use_hotspot", True)),
        "num_hotspots": int(_cfg_get("num_hotspots", 3)),
        "hotspot_radius": float(_cfg_get("hotspot_radius", 50.0)),
        "hotspot_ratio": float(_cfg_get("hotspot_ratio", 0.8)),
    }

    tasks = []
    for i in range(len(H_list)):
        tasks.append((
            H_list[i].detach().cpu().numpy(),
            S_list[i].detach().cpu().numpy(),
            weights_list[i].detach().cpu().numpy(),
            cf_dict,
            float(noise_power),
            int(iters),
        ))

    results = pool.map(worker, tasks)
    V_list = []
    for r in results:
        if r is None:
            V_list.append(None)
        else:
            V_list.append(torch.from_numpy(r).to(torch.complex128))
    return V_list


def run_wmmse_pool_returnV(pool, cf, H_list, S_list, weights_list, noise_power, iters):
    return _run_solver_pool_returnV(pool, _wmmse_worker_returnV, cf, H_list, S_list,
                                    weights_list, noise_power, iters)


def run_grwmmse_pool_returnV(pool, cf, H_list, S_list, weights_list, noise_power, iters):
    return _run_solver_pool_returnV(pool, _grwmmse_worker_returnV, cf, H_list, S_list,
                                    weights_list, noise_power, iters)
