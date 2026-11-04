# -*- coding: utf-8 -*-
"""
Initialization-sensitivity test for Fixed-Association WMMSE under fixed Top-K association.

Compare 3 initializations:
  1) MRT
  2) RZF
  3) sparse unfolding output V


For each test sample:
  - build ONE fixed AP-UE topology S
  - run G-R-WMMSE for max_iter iterations
  - record WSR at iteration 0,1,...,max_iter
Then average over all samples and plot convergence curves.

Recommended placement:
  compare/grwmmse_init_sensitivity.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# =========================
# project path
# =========================
from cf_mimo.paths import PROJECT_ROOT

# =========================
# project imports
# =========================
from cf_mimo.physics import gen_model, NetWorkConfig
from cf_mimo.physics import gen_channel, device_select, _per_ap_leq_norm_B, _mask_by_S_B
from cf_mimo.solvers import (
    select_topk_association,
    init_v_zf_rzf_per_ap,
    wmmse_solver_fixedS_jt_trace,
)

from cf_mimo.evaluation import (
    set_seed,
    _sync_if_cuda,
    _get_noise_power,
    _prepare_weights,
    resolve_run_dir,
    load_sparse_unfolding,
)


def compute_wsr_from_v(
    H: torch.Tensor,           # [M,N,K], complex128
    V: torch.Tensor,           # [M,N,K], complex128
    user_weights: torch.Tensor,# [K], float64
    noise: float,
) -> float:
    """
    Consistent cheap WSR computation from HV.
    """
    H = H.to(torch.complex128)
    V = V.to(torch.complex128)
    w = user_weights.to(torch.float64)

    H_flat = H.reshape(-1, H.shape[-1])     # [M*N, K]
    V_flat = V.reshape(-1, V.shape[-1])     # [M*N, K]
    HV = H_flat.conj().T @ V_flat           # [K,K]

    sig = HV.diagonal().abs().pow(2)
    inter = HV.abs().pow(2).sum(dim=1) - sig
    sinr = sig / (inter + float(noise))
    rate = torch.log2(1.0 + sinr)
    return float((rate * w).sum().item())


def normalize_per_ap(V: torch.Tensor, P_max: float) -> torch.Tensor:
    """
    Numeric safeguard: scale each AP independently if needed.
    """
    V = V.to(torch.complex128)
    ap_power = (V.abs().pow(2)).sum(dim=(1, 2))
    scale = torch.sqrt(torch.tensor(P_max, dtype=torch.float64, device=V.device) / (ap_power + 1e-12))
    scale = torch.where(ap_power > P_max, scale, torch.ones_like(scale))
    return V * scale.view(-1, 1, 1).to(torch.complex128)


# =========================================================
# Initializers
# =========================================================

def init_v_zero(H: torch.Tensor, S: torch.Tensor, P_max: float) -> torch.Tensor:
    M, N, K = H.shape
    return torch.zeros((M, N, K), dtype=torch.complex128, device=H.device)


def init_v_mrt_per_ap(H: torch.Tensor, S: torch.Tensor, P_max: float) -> torch.Tensor:
    """
    Per-AP MRT warm start:
      V[m,:,k] = H[m,:,k] on allowed links, then per-AP normalize to P_max.
    """
    H = H.to(torch.complex128)
    S = S.to(H.device, dtype=torch.float64)
    mask = S.view(H.shape[0], 1, H.shape[2]).to(torch.complex128)
    V = H.clone() * mask
    V = normalize_per_ap(V, P_max)
    return V


# =========================================================
# Sparse unfolding loader / inference
# =========================================================

def load_sparse_strict(run_dir: Path, cf_net, device: torch.device, name: str = "sparse unfolding"):
    model = load_sparse_unfolding(run_dir, cf_net, device)
    if model is None:
        raise FileNotFoundError(f"{name} ckpt not found in {run_dir}")
    return model


@torch.inference_mode()
def infer_sparse_v(
    model,
    H_unscaled_cpu: torch.Tensor,   # [B,M,N,K] complex
    S_cpu: torch.Tensor,            # [B,M,K]
    user_w_cpu: torch.Tensor,       # [B,K]
    P_max: float,
    noise_power: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Return V on CPU: [B,M,N,K] complex128
    """
    H_gpu = H_unscaled_cpu.to(device)
    S_gpu = S_cpu.to(device=device, dtype=torch.float32)
    w_gpu = user_w_cpu.to(device=device, dtype=torch.float32)

    scale_factor = 1.0 / math.sqrt(noise_power)
    H_scaled = (H_gpu * scale_factor).to(torch.complex64)

    V = model(H_scaled, S=S_gpu, user_weights=w_gpu, return_aux=False)
    V = _per_ap_leq_norm_B(_mask_by_S_B(V, S_gpu), P_max)
    _sync_if_cuda(device)
    return V.detach().cpu().to(torch.complex128)


# =========================================================
# Config
# =========================================================

@dataclass
class ExpConfig:
    M: int = 50
    N: int = 4
    K: int = 30
    AP_limit: int = 8
    UE_limit: int = 4
    P_max: float = 0.2

    area_size: float = 650.0
    min_ap_distance: float = 20.0
    seed: int = 42

    use_hotspot: bool = True
    num_hotspots: int = 3
    hotspot_radius: float = 50.0
    hotspot_ratio: float = 0.8

    num_maps: int = 100
    test_size: int = 10
    max_iter: int = 100

    run_sparse_unfolding: int = 1
    run_sparse_unfolding_name: str = ""
    root_sparse_unfolding: str = "runs/as_dugnn_v2"

    save_dir: str = "compare/results/init_sensitivity"

    def resolve_paths(self, proj_root: Path):
        root = Path(self.root_sparse_unfolding)
        if not root.is_absolute():
            if root.parts and root.parts[0].startswith("runs_"):
                root = proj_root / "runs" / root.parts[0][len("runs_"):] / Path(*root.parts[1:])
            else:
                root = proj_root / root
        self.root_sparse_unfolding = str(root)
        self.save_dir = str(proj_root / self.save_dir)
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)


# =========================================================
# Main
# =========================================================

def build_base_cf(cfg: ExpConfig, topo_seed: int):
    net_cfg = NetWorkConfig(
        M=cfg.M, N=cfg.N, K=cfg.K, P_max=cfg.P_max,
        AP_limit=cfg.AP_limit, UE_limit=cfg.UE_limit,
        area_size=cfg.area_size, min_ap_distance=cfg.min_ap_distance,
        seed=topo_seed,
        use_hotspot=cfg.use_hotspot,
        num_hotspots=cfg.num_hotspots,
        hotspot_radius=cfg.hotspot_radius,
        hotspot_ratio=cfg.hotspot_ratio,
    )
    return gen_model(net_cfg)


def run_experiment(cfg: ExpConfig):
    cfg.resolve_paths(PROJECT_ROOT)
    device = device_select()
    print(f"[System] Device: {device}")

    # load sparse model once using scenario naming aligned with compare_wsr.py
    scenario = f"M{cfg.M}_K{cfg.K}"
    root = Path(cfg.root_sparse_unfolding)
    run_dir = resolve_run_dir(root, cfg.run_sparse_unfolding, cfg.run_sparse_unfolding_name, "run")
    if run_dir is not None:
        cand = run_dir / scenario
        if cand.exists():
            run_dir = cand
    if run_dir is None or (not run_dir.exists()):
        raise FileNotFoundError(f"Sparse unfolding run dir not found for scenario={scenario} under {root}")

    cf0 = build_base_cf(cfg, cfg.seed)
    sparse_model = load_sparse_strict(run_dir, cf0, device)

    all_rows = []
    curve_bank = {
        "MRT init": [],
        "RZF init": [],
        "Adaptive unfolding init": [],
    }

    total_samples = 0

    for map_idx in range(cfg.num_maps):
        topo_seed = cfg.seed + map_idx
        cf = build_base_cf(cfg, topo_seed)
        noise_power = _get_noise_power(cf)

        set_seed(topo_seed + 10_000)
        H_list = [gen_channel(cf) for _ in range(cfg.test_size)]
        H_set_cpu = torch.stack(H_list, dim=0).to(torch.complex128)   # [B,M,N,K]

        # one fixed association per sample
        S_cpu = select_topk_association(
            H_set_cpu,
            ap_limit=int(cfg.AP_limit),
            ue_limit=int(cfg.UE_limit),
        ).to(torch.float32)

        # weights aligned with compare_wsr.py
        scale_factor = 1.0 / math.sqrt(noise_power)
        H_scaled_cpu = H_set_cpu * scale_factor
        user_w_cpu = _prepare_weights(H_scaled_cpu).to(torch.float64)

        # Sparse unfolding warm start
        V_sparse_cpu = infer_sparse_v(
            model=sparse_model,
            H_unscaled_cpu=H_set_cpu,
            S_cpu=S_cpu,
            user_w_cpu=user_w_cpu.to(torch.float32),
            P_max=cf.P_max,
            noise_power=noise_power,
            device=device,
        )

        B = H_set_cpu.shape[0]
        for b in range(B):
            H = H_set_cpu[b].clone().to(torch.complex128)
            S = S_cpu[b].clone().to(torch.float32)
            w = user_w_cpu[b].clone().to(torch.float64)

            v_zero = init_v_zero(H, S, cf.P_max)
            v_mrt  = init_v_mrt_per_ap(H, S, cf.P_max)
            v_rzf  = init_v_zf_rzf_per_ap(H, S, cf.P_max, noise_power, mode="rzf", rzf_factor=1.0, min_beta_scale=1e-8)
            v_as   = V_sparse_cpu[b].clone().to(torch.complex128)

            init_dict = {
                "MRT init": v_mrt,
                "RZF init": v_rzf,
                "Adaptive unfolding init": v_as,
            }

            for name, v0 in init_dict.items():
                _, best_wsr, trace = wmmse_solver_fixedS_jt_trace(
                    H=H,
                    S=S,
                    P_max=cf.P_max,
                    noise=noise_power,
                    max_iter=cfg.max_iter,
                    user_weights=w,
                    V_init=v0,
                    delta=1e-6,
                )
                curve_bank[name].append(trace)

                for it, wsr in enumerate(trace):
                    all_rows.append({
                        "map_idx": map_idx,
                        "fade_idx": b,
                        "sample_id": total_samples,
                        "init": name,
                        "iter": it,
                        "wsr": float(wsr),
                    })

            total_samples += 1

        print(f"[Map {map_idx+1:03d}/{cfg.num_maps}] done.")

    # average curves
    mean_rows = []
    for name, traces in curve_bank.items():
        if len(traces) == 0:
            print(f"[Warn] No traces collected for: {name}")
            continue

        arr = np.asarray(traces, dtype=np.float64)
        if arr.ndim != 2:
            print(f"[Warn] Unexpected trace shape for {name}: {arr.shape}")
            continue

        mean_curve = arr.mean(axis=0)
        std_curve = arr.std(axis=0)

        for it in range(arr.shape[1]):
            mean_rows.append({
                "init": name,
                "iter": it,
                "mean_wsr": float(mean_curve[it]),
                "std_wsr": float(std_curve[it]),
            })

    df_detail = pd.DataFrame(all_rows)
    df_mean = pd.DataFrame(mean_rows)

    out_dir = Path(cfg.save_dir)
    detail_csv = out_dir / f"fixedS_wmmse_init_trace_detail_M{cfg.M}_K{cfg.K}.csv"
    mean_csv = out_dir / f"fixedS_wmmse_init_trace_mean_M{cfg.M}_K{cfg.K}.csv"
    png_path = out_dir / f"fixedS_wmmse_init_trace_M{cfg.M}_K{cfg.K}.png"
    pdf_path = out_dir / f"fixedS_wmmse_init_trace_M{cfg.M}_K{cfg.K}.pdf"

    df_detail.to_csv(detail_csv, index=False)
    df_mean.to_csv(mean_csv, index=False)

    # plot
    plt.figure(figsize=(8.2, 5.8))

    style_map = {
        "MRT init": {"linestyle": "-."},
        "RZF init": {"linestyle": "--"},
        "Adaptive unfolding init": {"linestyle": "-"},
    }

    for name in ["MRT init", "RZF init", "Adaptive unfolding init"]:
        sub = df_mean[df_mean["init"] == name].sort_values("iter")
        st = style_map[name]
        plt.plot(
            sub["iter"].to_numpy(),
            sub["mean_wsr"].to_numpy(),
            label=name,
            linewidth=2.2,
            linestyle=st["linestyle"],
        )

    plt.xlabel("Iteration")
    plt.ylabel("Average WSR")
    plt.title(f"Fixed-Association WMMSE convergence under different initializations (M={cfg.M}, K={cfg.K})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    # summary print
    print("\n=== Final summary ===")
    for name in ["MRT init", "RZF init", "Adaptive unfolding init"]:
        sub = df_mean[df_mean["init"] == name].sort_values("iter")
        print(
            f"{name:<22} | iter0={sub.iloc[0]['mean_wsr']:.4f} "
            f"| iter10={sub.iloc[min(10, len(sub) - 1)]['mean_wsr']:.4f} "
            f"| iter50={sub.iloc[min(50, len(sub) - 1)]['mean_wsr']:.4f} "
            f"| iter100={sub.iloc[min(100, len(sub) - 1)]['mean_wsr']:.4f}"
        )

    print(f"\n[Saved] detail csv : {detail_csv}")
    print(f"[Saved] mean csv   : {mean_csv}")
    print(f"[Saved] figure png : {png_path}")
    print(f"[Saved] figure pdf : {pdf_path}")


# =========================================================
# CLI
# =========================================================

def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--K", type=int, default=30)

    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)

    p.add_argument("--area_size", type=float, default=650.0)
    p.add_argument("--min_ap_distance", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--use_hotspot", action="store_true")
    p.add_argument("--num_hotspots", type=int, default=3)
    p.add_argument("--hotspot_radius", type=float, default=50.0)
    p.add_argument("--hotspot_ratio", type=float, default=0.8)

    p.add_argument("--num_maps", type=int, default=1)
    p.add_argument("--test_size", type=int, default=1)
    p.add_argument("--max_iter", type=int, default=100)

    p.add_argument("--run_sparse_unfolding", "--run_dugnn", dest="run_sparse_unfolding", type=int, default=1)
    p.add_argument("--run_sparse_unfolding_name", "--run_dugnn_name", dest="run_sparse_unfolding_name", type=str, default="")
    p.add_argument("--root_sparse_unfolding", "--root_dugnn", dest="root_sparse_unfolding", type=str, default="runs/as_dugnn_v2")

    p.add_argument("--save_dir", type=str, default="compare/results/init_sensitivity")

    return p


def main():
    args = build_parser().parse_args()

    cfg = ExpConfig(
        M=args.M,
        N=args.N,
        K=args.K,
        AP_limit=args.AP_limit,
        UE_limit=args.UE_limit,
        P_max=args.P_max,
        area_size=args.area_size,
        min_ap_distance=args.min_ap_distance,
        seed=args.seed,
        use_hotspot=args.use_hotspot,
        num_hotspots=args.num_hotspots,
        hotspot_radius=args.hotspot_radius,
        hotspot_ratio=args.hotspot_ratio,
        num_maps=args.num_maps,
        test_size=args.test_size,
        max_iter=args.max_iter,
        run_sparse_unfolding=args.run_sparse_unfolding,
        run_sparse_unfolding_name=args.run_sparse_unfolding_name,
        root_sparse_unfolding=args.root_sparse_unfolding,
        save_dir=args.save_dir,
    )

    run_experiment(cfg)


if __name__ == "__main__":
    main()