# -*- coding: utf-8 -*-
"""Beamforming heads, the association builder, and the WSR/SINR metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

import torch

from cf_mimo.baselines import (
    fixed_local_mmse_beamforming,
    mrt_beamforming_fixedS,
    rzf_beamforming_fixedS,
)
from cf_mimo.physics import (
    _hk_vk_smatrix_B,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    _sinr_from_smatrix_B,
    cal_weighted_sum_rate,
)

from .checkpoints import (
    load_deepfp_cf,
    load_sparse_unfolding,
    load_ska_du,
    resolve_run_dir,
)
from .config import EvalConfig
from .util import build_topk_association_batch

# =========================================================
# Model loading for one scenario (M,K)
# =========================================================
def load_all_models(cfg: EvalConfig, scenario: str, cf_net, device: torch.device):
    models: Dict[str, Any] = {"sparse_unfolding": None, "deepfp_cf": None}

    def _resolve_and_load(root_str, run, run_name, kind_loader, *, required=False):
        root = Path(root_str)
        if required and run_name and not (root / run_name).exists():
            raise FileNotFoundError(f"SKA-DU named run not found: {root / run_name}")
        run_dir = resolve_run_dir(root, run, run_name, "run")
        if run_dir is not None:
            cand = run_dir / scenario
            if cand.exists():
                run_dir = cand
        if run_dir is None or not run_dir.exists():
            if required:
                raise FileNotFoundError(f"SKA-DU run dir not found for {scenario} under {root}")
            print(f"[Warn] {kind_loader.__name__} run dir not found for {scenario} under {root}")
            return None
        return kind_loader(run_dir, cf_net, device)

    if cfg.should_run("topk_sparse_unfolding"):
        models["sparse_unfolding"] = _resolve_and_load(
            cfg.root_sparse_unfolding, cfg.run_sparse_unfolding,
            cfg.run_sparse_unfolding_name, load_sparse_unfolding)
    if "topk_ska_du" in cfg.algorithms:
        models["ska_du"] = _resolve_and_load(
            cfg.root_sparse_unfolding, cfg.run_sparse_unfolding,
            cfg.run_sparse_unfolding_name, load_ska_du, required=True)
    if cfg.should_run("topk_deepfp_cf"):
        models["deepfp_cf"] = _resolve_and_load(
            cfg.root_deepfp_cf, cfg.run_deepfp_cf,
            cfg.run_deepfp_cf_name, load_deepfp_cf)

    return models


# =========================================================
# Assoc builders + beamforming heads
# =========================================================
def assoc_topk(ctx: Dict[str, Any]):
    if ctx["cache"].get("S_topk_cpu") is None:
        ctx["cache"]["S_topk_cpu"] = build_topk_association_batch(ctx["H_set_cpu"], ctx["cf"])
    if ctx["cache"].get("S_topk_gpu") is None:
        ctx["cache"]["S_topk_gpu"] = ctx["cache"]["S_topk_cpu"].to(ctx["device"], dtype=torch.float32)
    return ctx["cache"]["S_topk_cpu"], ctx["cache"]["S_topk_gpu"], 0.0


def head_sparse_unfolding(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    V = ctx["models"]["sparse_unfolding"](
        ctx["H_scaled"],
        S=S_gpu,
        user_weights=ctx["wB_gpu"],
        return_aux=False,
    )
    return _per_ap_leq_norm_B(_mask_by_S_B(V, S_gpu), ctx["cf"].P_max)


def head_ska_du(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    V = ctx["models"]["ska_du"](ctx["H_scaled"], S=S_gpu,
                                 user_weights=ctx["wB_gpu"], return_aux=False)
    return _per_ap_leq_norm_B(_mask_by_S_B(V, S_gpu), ctx["cf"].P_max)


def head_deepfp_cf(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    V = ctx["models"]["deepfp_cf"](
        ctx["H_scaled"], S_gpu, P_max=ctx["cf"].P_max,
        user_weights=ctx["wB_gpu"],
    )
    return _per_ap_leq_norm_B(_mask_by_S_B(V, S_gpu), float(ctx["cf"].P_max))


def head_mrt(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    H_gpu = ctx["H_gpu"].to(torch.complex128)
    V_list = []
    for b in range(H_gpu.shape[0]):
        Vb = mrt_beamforming_fixedS(H=H_gpu[b], S=S_gpu[b], P_max=ctx["cf"].P_max)
        V_list.append(Vb)
    return torch.stack(V_list, dim=0).to(torch.complex128)


def head_rzf(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    H_gpu = ctx["H_gpu"].to(torch.complex128)
    # Loading rule.  The original call passed min_beta_scale=1e-8, which with
    # Ebar_m < 1 pins beta at exactly 1e-8 -- comparable to, and for most APs
    # larger than, the AP's own Gram-matrix scale.  That is a heavily loaded ZF
    # whose WSR sits only ~17% above MRT (72.25 vs 61.61 at K=30), so the
    # baseline was being handicapped by its regularisation rather than by the
    # method.  The default below loads each AP by a fixed fraction of its own
    # Gram diagonal instead: beta_m = c * mean(diag(H_m^H H_m)).
    # Set cfg.rzf_beta_mode = "legacy" to restore the previous behaviour exactly.
    beta_mode = str(getattr(ctx.get("cfg"), "rzf_beta_mode", "gram"))
    gram_scale = float(getattr(ctx.get("cfg"), "rzf_gram_scale", 0.1))
    V_list = []
    for b in range(H_gpu.shape[0]):
        Vb = rzf_beamforming_fixedS(
            H=H_gpu[b], S=S_gpu[b], P_max=ctx["cf"].P_max,
            noise=ctx["real_noise"], rzf_factor=1.0, min_beta_scale=1e-8,
            beta_mode=beta_mode, gram_scale_factor=gram_scale,
        )
        V_list.append(Vb)
    return torch.stack(V_list, dim=0).to(torch.complex128)


def head_local_mmse(ctx: Dict[str, Any], S_gpu: torch.Tensor) -> torch.Tensor:
    H_gpu = ctx["H_gpu"].to(torch.complex128)
    wB = ctx["wB_cpu"].to(torch.float64)
    V_list = []
    for b in range(H_gpu.shape[0]):
        Vb = fixed_local_mmse_beamforming(
            H=H_gpu[b], S=S_gpu[b], P_max=ctx["cf"].P_max,
            noise=ctx["real_noise"], user_weights=wB[b], reg_factor=1.0,
        )
        V_list.append(Vb)
    return torch.stack(V_list, dim=0).to(torch.complex128)


ASSOC_BUILDERS = {"topk": assoc_topk}

GPU_HEADS = {
    "mrt": head_mrt,
    "rzf": head_rzf,
    "local_mmse": head_local_mmse,
    "sparse_unfolding": head_sparse_unfolding,
    "ska_du": head_ska_du,
    "deepfp_cf": head_deepfp_cf,
}


# =========================================================
# Metric functions (chosen by the wrapping script)
# =========================================================
def wsr_metric(cf, H, V, S, wB, noise, eps: float = 1e-20) -> torch.Tensor:
    """H: [B,M,N,K] unscaled, V: [B,M,N,K] -> [B] WSR per sample."""
    return cal_weighted_sum_rate(cf, H, V, S, alpha=wB, noise_power=noise, eps=eps).sum(dim=1)


def sinr_metric(cf, H, V, S, wB, noise, eps: float = 1e-20) -> torch.Tensor:
    """H: [B,M,N,K] unscaled, V: [B,M,N,K] -> [B,K] linear SINR per (sample,user)."""
    Hc = H.to(V.dtype).conj().permute(0, 3, 1, 2)      # [B,K,M,N]
    Vp = V.permute(0, 3, 1, 2)                         # [B,K,M,N]
    G = torch.einsum("bkmn,bjmn->bkj", Hc, Vp)
    power_all = G.abs().pow(2)
    desired = torch.diagonal(power_all, dim1=1, dim2=2)
    interf = power_all.sum(dim=2) - desired
    return (desired / (interf + float(noise) + eps)).real.clamp_min(0.0)
