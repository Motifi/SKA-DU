# -*- coding: utf-8 -*-
"""Deterministic test-set generation (aligned with the training protocol)."""

from __future__ import annotations

from typing import Optional

import torch

from cf_mimo.physics import NetWorkConfig, gen_channel, gen_model

from .config import EvalConfig
from .util import build_topk_association_batch, set_seed

# =========================================================
# Deterministic test-set generation (aligned with training)
# =========================================================
def generate_test_set(cfg: EvalConfig, K: int, map_idx: int):
    """
    One map of fading samples, following the training/test protocol:
      topo_seed = cfg.seed + map_idx
      set_seed(topo_seed + 10_000); then <test_size> gen_channel draws.
    Returns (cf_net, H_set_cpu [B,M,N,K] complex64 on CPU).
    """
    topo_seed = int(cfg.seed) + int(map_idx)

    net_cfg = NetWorkConfig(
        M=cfg.M, N=cfg.N, K=K, P_max=cfg.P_max,
        AP_limit=cfg.AP_limit, UE_limit=cfg.UE_limit,
        area_size=cfg.area_size, min_ap_distance=cfg.min_ap_distance,
        seed=topo_seed,
        use_hotspot=cfg.use_hotspot,
        num_hotspots=cfg.num_hotspots,
        hotspot_radius=cfg.hotspot_radius,
        hotspot_ratio=cfg.hotspot_ratio,
    )
    cf_net = gen_model(net_cfg)

    set_seed(topo_seed + 10_000)
    H_fades = [gen_channel(cf_net) for _ in range(int(cfg.test_size))]
    return cf_net, torch.stack(H_fades, dim=0)


def build_multi_map_test_set(cfg: EvalConfig, K: int, num_maps: Optional[int] = None):
    """
    Multi-map, multi-fade test set (aligned with compare_wsr.py protocol):
      - topology seed = cfg.seed + map_idx
      - fading seed reset to topo_seed + 10_000
      - per-map Top-K association built from each map's unscaled H

    Returns (cf_reference, H_unscaled [B,M,N,K] complex64 CPU, S [B,M,K] float32 CPU).
    """
    maps = int(cfg.num_maps if num_maps is None else num_maps)
    H_list, S_list, cf_ref = [], [], None
    for map_idx in range(maps):
        cf_net, H_map = generate_test_set(cfg, K, map_idx)
        cf_ref = cf_net
        H_list.append(H_map)
        S_list.append(build_topk_association_batch(H_map, cf_net))
    return cf_ref, torch.cat(H_list, dim=0), torch.cat(S_list, dim=0)


def make_base_cfg(cfg: EvalConfig, K: int) -> NetWorkConfig:
    """Network config for model-loading (topology only, seeds irrelevant)."""
    return NetWorkConfig(
        M=cfg.M, N=cfg.N, K=K, P_max=cfg.P_max,
        AP_limit=cfg.AP_limit, UE_limit=cfg.UE_limit,
        area_size=cfg.area_size, min_ap_distance=cfg.min_ap_distance,
        seed=cfg.seed,
        use_hotspot=cfg.use_hotspot,
        num_hotspots=cfg.num_hotspots,
        hotspot_radius=cfg.hotspot_radius,
        hotspot_ratio=cfg.hotspot_ratio,
    )
