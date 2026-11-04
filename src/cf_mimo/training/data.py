# -*- coding: utf-8 -*-
"""
cf_mimo/training/data.py

Channel/map generation, the multi-map training buffer, scenario construction
and the fixed validation set.  Moved from ``common/training.py``.

IMPORTANT (reproducibility contract):
  - The RNG call order inside generate_map_with_fades / MultiMapBuffer /
    build_fixed_val_set must NOT change: existing runs and validation sets
    are keyed to it.
  - The validation-set fade seed stride differs per script family
    (10_000 for serving-only/sparse-unfolding/dense, 1_000 for dudnn/mlp) and is
    preserved via the fade_seed_stride parameter.
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.multiprocessing as mp

from cf_mimo.physics import NetWorkConfig, gen_channel, gen_model
from cf_mimo.solvers import select_topk_association

from .infra import ensure_dir, set_seed


# =========================================================
# Channel generation (RNG-sensitive: keep verbatim)
# =========================================================
def generate_map_with_fades(
    topo_seed: int,
    base_cfg,
    fades_per_map: int,
    fade_seed_base: int,
):
    cfg = copy.deepcopy(base_cfg)
    cfg.seed = int(topo_seed)
    cf_net = gen_model(cfg)

    H_list = []
    for i in range(int(fades_per_map)):
        fade_seed = int(fade_seed_base) + i
        set_seed(fade_seed)
        H = gen_channel(cf_net)
        H_list.append(H)

    H_blk = torch.stack(H_list, dim=0)
    return H_blk


class MultiMapBuffer:
    """
    Multiprocessing buffer for H only:
      H_buf: [maps_per_buffer*fades_per_map, M, N, K]
    """
    def __init__(
        self,
        cfg,
        maps_per_buffer: int,
        fades_per_map: int,
        num_workers: int = 8,
        fixed_topo_seeds: Optional[List[int]] = None,
        fixed_fade_seed_bases: Optional[List[int]] = None,
    ):
        self.cfg = cfg
        self.maps_per_buffer = int(maps_per_buffer)
        self.fades_per_map = int(fades_per_map)
        self.num_workers = int(num_workers)
        self.fixed_topo_seeds = fixed_topo_seeds
        self.fixed_fade_seed_bases = fixed_fade_seed_bases
        # num_workers=0 is the documented smoke-test mode: generate serially.
        self.pool = (
            None if self.num_workers == 0
            else mp.get_context("spawn").Pool(processes=self.num_workers)
        )

    def refill(self) -> torch.Tensor:
        t0 = time.time()

        if self.fixed_topo_seeds is None:
            topo_seeds = [random.randint(0, 10**9) for _ in range(self.maps_per_buffer)]
        else:
            topo_seeds = self.fixed_topo_seeds
            if len(topo_seeds) != self.maps_per_buffer:
                raise ValueError("fixed_topo_seeds length must equal maps_per_buffer")

        if self.fixed_fade_seed_bases is None:
            fade_seed_bases = [random.randint(0, 10**9) for _ in range(self.maps_per_buffer)]
        else:
            fade_seed_bases = self.fixed_fade_seed_bases
            if len(fade_seed_bases) != self.maps_per_buffer:
                raise ValueError("fixed_fade_seed_bases length must equal maps_per_buffer")

        args = [
            (topo_seeds[i], self.cfg, self.fades_per_map, fade_seed_bases[i])
            for i in range(self.maps_per_buffer)
        ]
        results = (
            [generate_map_with_fades(*a) for a in args]
            if self.pool is None else self.pool.starmap(generate_map_with_fades, args)
        )
        H_buf = torch.cat(results, dim=0)

        print(
            f"[Buffer] Refilled {H_buf.size(0)} samples "
            f"({self.maps_per_buffer} maps × {self.fades_per_map} fades, H-only) "
            f"in {time.time() - t0:.2f}s."
        )
        return H_buf

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# =========================================================
# Network config factory
# =========================================================
def make_network_config(args, K_users: int) -> NetWorkConfig:
    """
    Build the NetWorkConfig used by all training scripts. Hotspot settings
    follow the common convention (True/3/50.0/0.8); M / area_size /
    min_ap_distance fall back to the classic defaults when the script's
    argparse does not expose them.
    """
    return NetWorkConfig(
        M=int(getattr(args, "M", 50)),
        N=int(args.N),
        K=K_users,
        P_max=float(args.P_max),
        AP_limit=int(args.AP_limit),
        UE_limit=int(args.UE_limit),
        area_size=float(getattr(args, "area_size", 650.0)),
        min_ap_distance=float(getattr(args, "min_ap_distance", 20.0)),
        seed=args.seed,
        use_hotspot=True,
        num_hotspots=3,
        hotspot_radius=50.0,
        hotspot_ratio=0.8,
    )


# =========================================================
# Matching / weights
# =========================================================
@torch.no_grad()
def build_user_weights_from_scaled_H(H_scaled: torch.Tensor) -> torch.Tensor:
    """
    H_scaled: [B,M,N,K]
    return:   [B,K], alpha = 1 / sqrt(per-user energy), mean-normalized to 1
    """
    user_energy = (H_scaled.abs() ** 2).sum(dim=(1, 2))  # [B,K]
    w_raw = 1.0 / (torch.sqrt(user_energy) + 1e-6)
    w_mean = w_raw.mean(dim=1, keepdim=True)
    return w_raw / w_mean.clamp_min(1e-9)


@torch.no_grad()
def build_topk_batch(
    H_unscaled_cpu: torch.Tensor,
    cfg,
) -> torch.Tensor:
    return select_topk_association(
        H_unscaled_cpu,
        ap_limit=int(cfg.AP_limit),
        ue_limit=int(cfg.UE_limit),
    ).to(torch.float32)


# =========================================================
# Fixed validation set (RNG-sensitive)
# =========================================================
def build_fixed_val_set(
    cfg,
    *,
    num_workers: int,
    val_maps: int,
    val_fades_per_map: int,
    val_topo_seed_start: int,
    val_fade_seed_start: int,
    fade_seed_stride: int,
    scale_factor: float,
    scenario_dir: Path,
    file_mode: str = "pair",
    reuse_cache: bool = False,
):
    """
    Build (or reload from cache) the deterministic validation set.

    file_mode:
      "pair"     -> H_val_scaled.pt + H_val_unscaled.pt
      "unscaled" -> H_val.pt (unscaled only; scaled copy returned in-memory)

    Returns (H_val_scaled_cpu, H_val_unscaled_cpu), both complex64 on CPU.
    """
    if file_mode == "pair":
        val_scaled_path = scenario_dir / "H_val_scaled.pt"
        val_unscaled_path = scenario_dir / "H_val_unscaled.pt"
        cached = reuse_cache and val_scaled_path.exists() and val_unscaled_path.exists()
        if cached:
            H_val_scaled_cpu = torch.load(val_scaled_path, map_location="cpu")
            H_val_unscaled_cpu = torch.load(val_unscaled_path, map_location="cpu")
            print(f"[Val] Loaded validation set from {val_scaled_path} / {val_unscaled_path}")
            return H_val_scaled_cpu, H_val_unscaled_cpu
    elif file_mode == "unscaled":
        val_path = scenario_dir / "H_val.pt"
        if reuse_cache and val_path.exists():
            H_val_unscaled_cpu = torch.load(val_path, map_location="cpu")
            H_val_scaled_cpu = (H_val_unscaled_cpu * scale_factor).to(torch.complex64)
            print(f"[Val] Loaded validation set from {val_path}, shape={tuple(H_val_unscaled_cpu.shape)}")
            return H_val_scaled_cpu, H_val_unscaled_cpu
    else:
        raise ValueError(f"unknown file_mode: {file_mode}")

    val_topo_seeds = list(range(int(val_topo_seed_start), int(val_topo_seed_start) + int(val_maps)))
    val_fade_bases = [
        int(val_fade_seed_start) + i * int(fade_seed_stride)
        for i in range(int(val_maps))
    ]

    val_cfg = copy.deepcopy(cfg)
    val_buffer = MultiMapBuffer(
        val_cfg,
        maps_per_buffer=val_maps,
        fades_per_map=val_fades_per_map,
        num_workers=num_workers,
        fixed_topo_seeds=val_topo_seeds,
        fixed_fade_seed_bases=val_fade_bases,
    )
    H_val_unscaled_cpu = val_buffer.refill().to(torch.complex64).cpu()
    val_buffer.close()

    H_val_scaled_cpu = (H_val_unscaled_cpu * scale_factor).to(torch.complex64)

    if file_mode == "pair":
        torch.save(H_val_scaled_cpu, val_scaled_path)
        torch.save(H_val_unscaled_cpu, val_unscaled_path)
        print(f"[Val] Fixed validation set saved to: {val_scaled_path} (N={H_val_scaled_cpu.size(0)})")
        print(f"[Val] Unscaled validation set saved to: {val_unscaled_path}")
    else:
        torch.save(H_val_unscaled_cpu, val_path)
        print(f"[Val] Saved validation set to {val_path}, shape={tuple(H_val_unscaled_cpu.shape)}")

    return H_val_scaled_cpu, H_val_unscaled_cpu