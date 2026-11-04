# -*- coding: utf-8 -*-
"""Paper-faithful DeepFP-CF baseline (cell-free downlink adaptation).

Implements the deep-unfolded fractional-programming beamformer of J. Zhu,
T.-H. Chang, L. Xiang, K. Shen, "DeepFP: Deep-Unfolded Fractional Programming
for Massive MIMO Beamforming," IEEE SPAWC 2025 (arXiv:2601.02822), official
repo ``zhujhz/DeepFP`` (``FP_unfolding/FastFP_net.py``), adapted to cell-free
massive MIMO under a **fixed association** ``S`` and per-AP power constraints
``P_max``.

What is kept from the paper / official code
-------------------------------------------
* the fractional-programming auxiliary variables ``Y_k`` and ``1 + Gamma_k``
  (paper Eq. 9-10), the per-AP quadratic matrix ``L_m`` (Eq. 12) and its
  largest eigenvalue ``lambda_max(L_m)``;
* a complex ReLU (paper Eq. 25, ``ReLU(Re) + j ReLU(Im)``) and a complex
  ``2N -> hidden -> hidden -> hidden -> 1`` step-size network that predicts a
  scalar correction to the FP step (``ComplexLinearStepBlock``);
* the classical step is anchored at ``1 / lambda_max(L_m)``; the network only
  learns a positive multiplicative correction through ``softplus``;
* per-AP Frobenius-norm power projection after every layer
  (``FastFP_net.py`` lines 163-171).

What changes for the cell-free scenario
---------------------------------------
One transmitter with one beam per user becomes ``M`` APs with up to
``UE_limit`` beams each, but the association ``S`` is fixed externally, so
every layer masks ``V`` by ``S`` before / after the update.  The exact FP
gradient of the joint-transmission objective with respect to ``V_{m,k}`` is

    Z2_{m,k} = h_{m,k} c_k - sum_i h_{m,i} a_i G_{i,k},
    G_{i,k}  = sum_m h_{m,i}^H v_{m,k},

which replaces ``Lambda - L_m V_m`` from ``FastFP_alg.py``.  When ``M = 1``,
``sum_i h_{i} a_i G_{i,k}`` collapses to ``L_m V_{m,k}`` because
``h_i^H v_k = G_{i,k}``, so the official single-AP update is recovered
algebraically.

Everything is vectorised over ``B``, ``M`` and ``K`` (no Python loops over
batch or APs); the only loop is the ``n_layers`` unfolding depth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cf_mimo.physics import (
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    init_v_mrt_B,
    init_v_rzf_B_fast,
)


# =========================================================
# Building blocks
# =========================================================
class ComplexReLU(nn.Module):
    """Complex ReLU: ``ReLU(Re{x}) + j ReLU(Im{x})`` (DeepFP paper Eq. 25).

    Matches ``FastFP_net.py``: ``torch.complex(F.relu(x.real), F.relu(x.imag))``.
    Real inputs fall back to a plain ``F.relu`` so the block also accepts the
    concatenated real view used by some diagnostics.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            return F.relu(x)
        return torch.complex(F.relu(x.real), F.relu(x.imag))

    def extra_repr(self) -> str:
        return ""


class ComplexLinearStepBlock(nn.Module):
    """Step-size network of ``FastFP_net.py`` (``init_block``).

    Four complex ``nn.Linear`` layers

        ``2*N -> hidden_size -> hidden_size -> hidden_size -> 1``

    with a :class:`ComplexReLU` after each of the first three.  The input is
    ``[V_{m,k}; Z2_{m,k} / lambda_max]`` of width ``2*N``; the output is a
    complex scalar whose real part is the raw step correction.

    The final layer is initialised to ``1e-2`` (weights and bias) so the
    predicted correction starts small and the effective step stays close to
    the classical anchor ``1 / lambda_max(L_m)``.
    """

    def __init__(self, N: int, hidden_size: int = 64):
        super().__init__()
        self.N = int(N)
        self.hidden_size = int(hidden_size)
        self.net = nn.Sequential(
            nn.Linear(2 * self.N, self.hidden_size, dtype=torch.cfloat),
            ComplexReLU(),
            nn.Linear(self.hidden_size, self.hidden_size, dtype=torch.cfloat),
            ComplexReLU(),
            nn.Linear(self.hidden_size, self.hidden_size, dtype=torch.cfloat),
            ComplexReLU(),
            nn.Linear(self.hidden_size, 1, dtype=torch.cfloat),
        )
        # Small final projection: keeps the initial multiplier near the
        # classical 1 / lambda_max anchor (see class docstring).
        last = self.net[-1]
        nn.init.constant_(last.weight, 1e-2)
        if last.bias is not None:
            nn.init.constant_(last.bias, 1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def extra_repr(self) -> str:
        return f"N={self.N}, hidden_size={self.hidden_size}"


# =========================================================
# Configuration
# =========================================================
@dataclass(frozen=True)
class DeepFPCFConfig:
    """Validated hyper-parameters of :class:`DeepFP_CF`.

    ``n_layers = 8`` and ``hidden_size = 64`` are the DeepFP paper defaults
    (``T = 8`` unfolded layers, 64 hidden units).
    """

    N: int = 4
    n_layers: int = 8
    hidden_size: int = 64
    init_mode: str = "mrt"
    noise_power: float = 1.0

    def __post_init__(self) -> None:
        if int(self.N) < 1:
            raise ValueError(f"N must be >= 1, got {self.N}")
        if int(self.n_layers) < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if int(self.hidden_size) < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        mode = str(self.init_mode).lower()
        if mode not in ("mrt", "rzf"):
            raise ValueError(
                f"init_mode must be 'mrt' or 'rzf', got {self.init_mode!r}"
            )
        if float(self.noise_power) < 0.0:
            raise ValueError(
                f"noise_power must be >= 0, got {self.noise_power}"
            )
        object.__setattr__(self, "N", int(self.N))
        object.__setattr__(self, "n_layers", int(self.n_layers))
        object.__setattr__(self, "hidden_size", int(self.hidden_size))
        object.__setattr__(self, "init_mode", mode)
        object.__setattr__(self, "noise_power", float(self.noise_power))

    def to_kwargs(self) -> dict:
        return {
            "N": self.N,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "init_mode": self.init_mode,
            "noise_power": self.noise_power,
        }


# =========================================================
# Model
# =========================================================
class DeepFP_CF(nn.Module):
    """Deep-unfolded FP beamformer for the fixed-association cell-free downlink.

    Parameters
    ----------
    N : int
        Antennas per AP (the paper's transmit-antenna count).
    n_layers : int
        Number of unfolded layers ``T`` (paper default 8).  Each layer owns
        its own :class:`ComplexLinearStepBlock` (tied in structure, not in
        weights).
    hidden_size : int
        Hidden width of each step-size block (paper default 64).
    init_mode : {"mrt", "rzf"}
        Initial beamformer ``V^(0)``: ``"mrt"`` uses the batched per-AP
        constant-modulus MRT initialiser, ``"rzf"`` the GPU-batched 4x4
        push-through RZF initialiser.
    noise_power : float
        Noise-normalised scenario noise (training/eval use ``1.0``), used in
        the FP denominator ``U_k``.
    """

    def __init__(
        self,
        N: int = 4,
        n_layers: int = 8,
        hidden_size: int = 64,
        init_mode: str = "mrt",
        noise_power: float = 1.0,
    ):
        super().__init__()
        cfg = DeepFPCFConfig(
            N=N,
            n_layers=n_layers,
            hidden_size=hidden_size,
            init_mode=init_mode,
            noise_power=noise_power,
        )
        self.cfg = cfg
        self.N = cfg.N
        self.n_layers = cfg.n_layers
        self.hidden_size = cfg.hidden_size
        self.init_mode = cfg.init_mode
        self.noise_power = cfg.noise_power

        self.blocks = nn.ModuleList(
            [
                ComplexLinearStepBlock(self.N, self.hidden_size)
                for _ in range(self.n_layers)
            ]
        )

        # Observability (overwritten every forward; detached, not in the
        # state_dict).  Mirrors the repo's ``last_*`` diagnostic convention.
        self.last_step: Optional[torch.Tensor] = None
        self.last_lam_max: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: DeepFPCFConfig) -> "DeepFP_CF":
        return cls(**cfg.to_kwargs())

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        P_max: float,
        user_weights: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Run ``n_layers`` unfolded FP layers.

        H : [B, M, N, K] complex channel (noise-normalised), S : [B, M, K]
        binary/float association, ``alpha = user_weights`` of shape ``[K]`` or
        ``[B, K]`` (``None`` means all ones).  Returns V [B, M, N, K], or the
        list of per-layer V outputs when ``return_all_layers`` is true
        (index 0 = first layer).
        """
        if H.dim() != 4:
            raise ValueError(f"H must be [B,M,N,K], got {tuple(H.shape)}")
        B, M, N, K = H.shape
        if N != self.N:
            raise ValueError(f"N mismatch: model N={self.N}, input N={N}")
        rdtype = H.real.dtype
        P_max = float(P_max)
        alpha = self._user_weights(user_weights, B, K, H.device, rdtype)

        V = self._init_v(H, S, P_max)

        outputs: List[torch.Tensor] = []
        lam_max = None
        step = None
        for tau in range(self.n_layers):
            # 1) keep the fixed association: only serving AP-UE links are live
            V = _mask_by_S_B(V, S)

            # 2) global equivalent channel G[k,j] = sum_m h_{m,k}^H v_{m,j}
            G = torch.einsum("bmnk,bmnj->bkj", H.conj(), V)

            # 3) FP auxiliary variables (paper Eq. 9-10)
            G_diag = torch.diagonal(G, dim1=-2, dim2=-1)          # [B,K]
            U_k = G.abs().square().sum(dim=-1) + self.noise_power  # [B,K]
            Y_k = G_diag / U_k.to(H.dtype)                         # [B,K]
            F_k = (U_k - G_diag.abs().square()).clamp_min(1e-6)    # interference
            one_plus_gamma = U_k / F_k                             # [B,K]

            # 4) weighted FP coefficients
            a_fp = alpha * one_plus_gamma * Y_k.abs().square()     # [B,K] real
            c_fp = (alpha * one_plus_gamma).to(H.dtype) * Y_k      # [B,K] cplx

            # 5) per-AP quadratic matrix L_m (paper Eq. 12) and its largest
            #    eigenvalue, the classical FP step anchor.
            L_m = torch.einsum("bk,bmnk,bmjk->bmnj", a_fp, H, H.conj())
            lam_max = (
                torch.linalg.eigvalsh(L_m).max(dim=-1)[0].clamp_min(1e-6)
            )                                                      # [B,M]

            # 6) cell-free joint-transmission FP residual (negative-gradient
            #    direction).  For M=1 this is exactly Lambda - L_m V_m.
            Z2 = H * c_fp.unsqueeze(1).unsqueeze(2) - torch.einsum(
                "bmni,bi,bik->bmnk", H, a_fp, G
            )
            Z2 = _mask_by_S_B(Z2, S)

            # 7) normalise by the Lipschitz anchor and predict the correction
            Z2_norm = Z2 / lam_max.unsqueeze(-1).unsqueeze(-1).to(H.dtype)
            Z1 = V.permute(0, 1, 3, 2)                             # [B,M,K,N]
            Z2_in = Z2_norm.permute(0, 1, 3, 2)                    # [B,M,K,N]
            dnn_in = torch.cat([Z1, Z2_in], dim=-1)                # [B,M,K,2N]
            # The step-size block is complex-valued; honour its parameter dtype
            # instead of forcing complex64, so a float64-cast model can be
            # verified end-to-end (with the default cfloat blocks this is a
            # no-op and checkpoints/forward results are unchanged).
            step_dtype = self.blocks[tau].net[0].weight.dtype
            raw_step = (
                self.blocks[tau](dnn_in.to(step_dtype))
                .real.squeeze(-1)
                .to(rdtype)
            )                                                      # [B,M,K]

            # 8) positive step anchored at the classical 1 / lambda_max.
            # softplus(log(e - 1)) == 1 exactly, so raw_step == 0 (the
            # small-init correction) yields the classical 1 / lam_max step.
            step = (
                F.softplus(math.log(math.e - 1.0) + raw_step)
                / lam_max.unsqueeze(-1)
            )

            # 9) masked update + per-AP Frobenius projection
            V = V + step.unsqueeze(2).to(H.dtype) * Z2
            V = _per_ap_leq_norm_B(_mask_by_S_B(V, S), P_max)

            if return_all_layers:
                outputs.append(V)

        self.last_step = None if step is None else step.detach()
        self.last_lam_max = None if lam_max is None else lam_max.detach()
        return outputs if return_all_layers else V

    # ------------------------------------------------------------------
    # building blocks
    # ------------------------------------------------------------------
    @staticmethod
    def _user_weights(user_weights, B, K, device, dtype):
        if user_weights is None:
            return torch.ones(B, K, device=device, dtype=dtype)
        alpha = user_weights.to(device=device, dtype=dtype)
        if alpha.ndim == 1:
            if alpha.shape[0] != K:
                raise ValueError(
                    f"user_weights has length {alpha.shape[0]}, expected {K}"
                )
            return alpha.view(1, K).expand(B, K)
        if alpha.ndim != 2 or tuple(alpha.shape) != (B, K):
            raise ValueError(
                f"user_weights must be [K] or [B,K]={(B, K)}, "
                f"got {tuple(alpha.shape)}"
            )
        return alpha

    def _init_v(
        self, H: torch.Tensor, S: torch.Tensor, P_max: float
    ) -> torch.Tensor:
        """Initial beamformer ``V^(0)`` (masked and per-AP power feasible)."""
        if self.init_mode == "rzf":
            return init_v_rzf_B_fast(
                H.detach(),
                float(P_max),
                S.detach() if torch.is_tensor(S) else S,
                noise_power=self.noise_power,
            )
        return init_v_mrt_B(H, float(P_max), S)

    def extra_repr(self) -> str:
        return (
            f"N={self.N}, n_layers={self.n_layers}, "
            f"hidden_size={self.hidden_size}, init_mode={self.init_mode!r}, "
            f"noise_power={self.noise_power}"
        )


__all__ = [
    "ComplexReLU",
    "ComplexLinearStepBlock",
    "DeepFPCFConfig",
    "DeepFP_CF",
]
