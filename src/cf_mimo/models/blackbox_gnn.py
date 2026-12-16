# -*- coding: utf-8 -*-
"""Fair physics-free GNN baselines: GNN-Direct and RZF + GNN-Res.

Both variants are the parameter-matched, physics-free control group for
SKA-DU.  They deliberately contain **no** MMSE receiver, no KKT/subproblem
solve, no WMMSE gradient feature, and mount **no** module of
``SparseUnfoldingBeamformer``.  Only two things are reused from SKA-DU:

* :func:`cf_mimo.models.ska_du.model.init_v_rzf_B_fast` -- the exact RZF seed
  used by the paper configuration (``init_mode="rzf_fast"``, gram-scaled
  regulariser); and
* the paper's static candidate-graph rule -- ``TopC(|h_mk|^2)`` unioned with
  ``TopC(sum_{i!=k} |h_mk^H v_mi|^2)`` for ``C = 3 * AP_limit`` per UE, unioned
  with the serving edges ``S > 0.01``, built from the RZF seed and **once** per
  forward pass (see :func:`build_physics_edge_mask`).

The two variants share one backbone and therefore one parameter count:

``residual=False`` -- **GNN-Direct**
    A pure data-driven complex-vector head.  Each layer decodes an *absolute*
    complex beam per candidate edge; the only use of the RZF seed is the
    interference proxy of the candidate graph.  The seed is never fed to the
    network and never skipped into the output (a zeroed output head yields an
    all-zero, hence useless, beamformer -- see the tests).

``residual=True`` -- **RZF + GNN-Res**
    The same backbone, but the iterative state starts at the RZF seed
    ``V0`` and every layer decodes a *complex residual* that is added to the
    running iterate.  The output head is initialised close to zero so the
    initial iterate is almost exactly ``V0``.

Outputs of both variants -- and of every intermediate layer collected in
``last_layer_vs`` for deep supervision -- use the same S-mask and the same
``_per_ap_leq_norm_B`` projection, so they are directly comparable to SKA-DU.

Learning aid (allowed by design): the decoder emits its complex vector in an
*invertible, channel-phase-aligned coordinate frame*.  If ``v_mk`` is the
physical beamformer, the head predicts ``z_mk`` with
``v_mk = exp(j * angle(h_mk)) * z_mk`` (element-wise).  Because the phase
rotation is unitary, the map ``z -> v`` is invertible and information
preserving; it merely aligns the output coordinates with the channel phase so
the MLP does not have to learn a per-antenna phase rotation from scratch.  It
is a fixed coordinate change, not a data-dependent skip: no channel magnitude,
RZF beam, or MRT direction is ever added to the decoded vector.

Parameter budget
----------------
The paper configuration of SKA-DU has 568632 active forward-path parameters.
This module is sized to stay inside the same +-10% fairness band without any
padding or dead parameter: 4 untied layers x (edge encoder 128, AP update 128,
UE update 128, beam head 64) = 573984 parameters for ``N=4``, which is
independent of ``M`` and ``K`` (both are data-dependent).  Layer 0 deliberately
has no beam-state columns in its edge encoder (no previous beam prediction
exists for either variant; Res starts from V0 as the iterate, not as a
layer-0 feature), so every parameter receives a non-zero gradient in both
variants.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict reuse of the SKA-DU internal initialiser (not a re-implementation).
from cf_mimo.models.ska_du.model import init_v_rzf_B_fast
from cf_mimo.physics import (
    _hk_vk_smatrix_B,
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    _sinr_from_smatrix_B,
    aggregate,
)

__all__ = ["BlackBoxGNN", "build_physics_edge_mask"]

# SKA-DU paper graph constants (see SparseUnfoldingBeamformer._dynamic_edge_mask
# with graph_C_h_mul = graph_C_eff_mul = 3, graph_s_thr = 0.01):
GRAPH_BRANCH_MULT = 3
GRAPH_S_THRESHOLD = 0.01

# SKA-DU paper initialiser constants (init_mode="rzf_fast").
RZF_BETA_MODE = "gram"
RZF_GRAM_SCALE = 0.01
NOISE_POWER = 1.0

N_LAYERS = 4

# Fixed output step sizes.  They are architecture constants, not parameters:
# a learnable per-layer output scale would be unidentifiable (the per-AP power
# projection is scale-invariant whenever it clips) and could therefore receive
# an exactly-zero gradient in GNN-Direct.
DIRECT_STEP = 1.0
RESIDUAL_STEP = 0.1


def build_physics_edge_mask(
    H: torch.Tensor,
    V_graph: torch.Tensor,
    S_use: torch.Tensor,
    AP_limit: int,
    s_thr: float = GRAPH_S_THRESHOLD,
) -> torch.Tensor:
    """Static candidate graph of the SKA-DU physics rule.

    Exact equivalent of ``SparseUnfoldingBeamformer._dynamic_edge_mask`` for
    the paper configuration, i.e. the union of

    1. the ``C = min(M, 3 * AP_limit)`` strongest APs by ``|h_mk|^2``;
    2. the ``C`` APs with the strongest cross-user interference proxy
       ``sum_{i != k} |h_mk^H v_mi|^2`` (``V_graph`` is the RZF seed); and
    3. every serving edge ``S > s_thr``.

    It is meant to be called once per forward pass, under ``torch.no_grad()``:
    the mask is discrete and carries no gradient.
    """
    B, M, N, K = H.shape
    device = H.device
    C = min(M, max(1, int(round(float(GRAPH_BRANCH_MULT) * int(AP_limit)))))

    with torch.no_grad():
        # 1) Top-C APs by channel power |h_mk|^2.
        power_bmk = (H.real ** 2 + H.imag ** 2).sum(dim=2)          # [B,M,K]
        _, idx_h = torch.topk(power_bmk.transpose(1, 2), k=C, dim=2)  # [B,K,C]

        mask = torch.zeros(B, M, K, device=device, dtype=torch.bool)
        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C)
        mask[b_idx, idx_h, k_idx] = True

        # 2) Top-C APs by cross-user effective interference
        #    sum_{i != k} |h_mk^H v_mi|^2.  The diagonal is excluded because
        #    V_graph is S-masked, so it is zero on non-serving edges anyway.
        A = torch.einsum("bmnk,bmni->bmki", H.conj(), V_graph)      # [B,M,K,K]
        eff_all = A.abs().pow(2)
        diag = torch.diagonal(eff_all, dim1=2, dim2=3)              # [B,M,K]
        eff_bmk = eff_all.sum(dim=3) - diag                          # [B,M,K]
        _, idx_e = torch.topk(eff_bmk.transpose(1, 2), k=C, dim=2)   # [B,K,C]

        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, C)
        k_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, C)
        mask[b_idx, idx_e, k_idx] = True

        # 3) Serving edges are sacred.
        mask |= (S_use > float(s_thr))

    return mask


class _EdgeEncoder(nn.Module):
    """Per-edge MLP of one GNN layer: Linear -> GELU -> Linear -> LayerNorm."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.lin_out(F.gelu(self.lin_in(x))))


class _NodeUpdate(nn.Module):
    """Per-node update of one GNN layer: [pooled msg, hidden state] -> hidden."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.lin_out(F.gelu(self.lin_in(x))))


class _BeamHead(nn.Module):
    """Per-edge complex-vector head: [z_e, ap_hidden, ue_hidden] -> 2N reals."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.lin_out = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin_out(F.gelu(self.lin_in(x)))


class BlackBoxGNN(nn.Module):
    """Parameter-matched physics-free baseline: GNN-Direct / RZF + GNN-Res.

    Args:
        N: number of antennas per AP (paper: 4).
        P_max: per-AP power budget (paper: 0.2, noise-normalised channel).
        AP_limit: serving-AP limit per UE; the candidate-graph budget is
            ``C = min(M, 3 * AP_limit)`` per branch, exactly as SKA-DU.
        residual: ``False`` -> GNN-Direct (absolute beam head, no seed in the
            forward path); ``True`` -> RZF + GNN-Res (seed ``V0`` + learned
            complex residual).
        deep_supervision: mirrors SKA-DU's flag; when true, every layer's
            projected beamformer is appended to :attr:`last_layer_vs`.
        deep_supervision_weight: mirrors SKA-DU's auxiliary-loss weight
            (default 0.3); consumed by the external training entry.
        hidden_edge / hidden_node / hidden_readout: widths of the shared
            backbone.  The defaults give the intended ~574k parameters for
            ``N=4``; they are not meant to be tuned for the paper comparison.

    Forward:
        ``forward(H, S, user_weights=None, return_aux=False)`` with
        ``H`` complex ``[B, M, N, K]``, ``S`` association ``[B, M, K]`` and
        ``user_weights`` optionally ``[K]`` or ``[B, K]``.  Returns the
        projected beamformer ``[B, M, N, K]`` (or ``(V, aux)`` when
        ``return_aux=True``).  When ``user_weights`` is omitted, the SKA-DU
        energy-based weight ``1 / sqrt(per-UE channel energy)`` is used,
        normalised to mean one.
    """

    def __init__(
        self,
        N: int = 4,
        P_max: float = 0.2,
        AP_limit: int = 8,
        residual: bool = False,
        deep_supervision: bool = True,
        deep_supervision_weight: float = 0.3,
        hidden_edge: int = 128,
        hidden_node: int = 128,
        hidden_readout: int = 64,
    ):
        super().__init__()
        if int(N) < 1:
            raise ValueError(f"N must be >= 1, got {N!r}")
        if float(P_max) <= 0.0:
            raise ValueError(f"P_max must be > 0, got {P_max!r}")
        if int(AP_limit) < 1:
            raise ValueError(f"AP_limit must be >= 1, got {AP_limit!r}")
        if int(hidden_edge) < 1 or int(hidden_node) < 1 or int(hidden_readout) < 1:
            raise ValueError("hidden widths must be >= 1")

        self.N = int(N)
        self.P_max = float(P_max)
        self.AP_limit = int(AP_limit)
        self.residual = bool(residual)
        # Deep-supervision interface: same attribute names/values/defaults as
        # SKA-DU, so the paper training entry can consume last_layer_vs as-is.
        self.deep_supervision = bool(deep_supervision)
        self.deep_supervision_weight = float(deep_supervision_weight)
        self.n_layers = N_LAYERS

        h_e = int(hidden_edge)
        h_n = int(hidden_node)
        h_r = int(hidden_readout)
        self.hidden_edge = h_e
        self.hidden_node = h_n
        self.hidden_readout = h_r

        # Per-edge features.  Layer 0 has no beam state yet (there is no
        # previous iterate), so its encoder sees [Re/Im(H), S, alpha] = 2N + 2.
        # Layers 1..3 additionally see the running complex beam
        # [Re/Im(V_state)] = 4N + 2.  Keeping the first layer narrower than the
        # rest avoids structurally dead input columns in GNN-Direct.
        d_edge_first = 2 * self.N + 2
        d_edge = 4 * self.N + 2

        # Four layers with untied weights (paper convention).
        self.edge_encs = nn.ModuleList(
            [_EdgeEncoder(d_edge_first, h_e)]
            + [_EdgeEncoder(d_edge, h_e) for _ in range(self.n_layers - 1)]
        )
        self.ap_upds = nn.ModuleList(
            [_NodeUpdate(h_e + h_n, h_n) for _ in range(self.n_layers)]
        )
        self.ue_upds = nn.ModuleList(
            [_NodeUpdate(h_e + h_n, h_n) for _ in range(self.n_layers)]
        )
        self.v_heads = nn.ModuleList(
            [_BeamHead(h_e + 2 * h_n, h_r, 2 * self.N) for _ in range(self.n_layers)]
        )

        # Cross-layer node hidden states are initialised from one learned
        # embedding per node type (shared across layers; the state itself is
        # carried and updated by every layer).
        self.ap_emb = nn.Parameter(torch.randn(1, h_n) * 0.01)
        self.ue_emb = nn.Parameter(torch.randn(1, h_n) * 0.01)

        # Residual head initialisation: small random output layer (std 1e-3).
        # Compared to an exact zero-init this keeps every upstream parameter on
        # a non-zero gradient path at step 0 (no isolated/dead gradient), while
        # the initial iterate is within a fraction of a percent of the RZF seed
        # V0 (and exactly V0 if the head is zeroed, as the tests show).
        if self.residual:
            for head in self.v_heads:
                nn.init.normal_(head.lin_out.weight, std=1e-3)
                nn.init.zeros_(head.lin_out.bias)

        # Observability for evaluation/testing.  None until the first forward.
        self.last_layer_vs: Optional[List[torch.Tensor]] = None
        self.last_edge_mask: Optional[torch.Tensor] = None
        self.last_v0: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve_alpha(self, H: torch.Tensor, user_weights) -> torch.Tensor:
        """Per-UE weight ``alpha_k``: SKA-DU's convention, ``[B, K]`` real."""
        B, K = H.shape[0], H.shape[3]
        dtype_r = H.real.dtype
        if user_weights is None:
            energy = (H.abs() ** 2).sum(dim=(1, 2))              # [B,K]
            w_raw = 1.0 / (torch.sqrt(energy) + 1e-6)
            return (w_raw / w_raw.mean(dim=1, keepdim=True).clamp_min(1e-9)).to(dtype_r)
        w = torch.as_tensor(user_weights, device=H.device, dtype=dtype_r)
        if w.dim() == 1:
            if w.numel() != K:
                raise ValueError(
                    f"user_weights must have K={K} entries, got {w.numel()}"
                )
            w = w.view(1, K).expand(B, K)
        elif w.dim() == 2:
            if tuple(w.shape) != (B, K):
                raise ValueError(
                    f"user_weights must be [K] or [B, K]; expected {(B, K)}, "
                    f"got {tuple(w.shape)}"
                )
        else:
            raise ValueError(
                f"user_weights must be 1-D or 2-D, got {w.dim()}-D"
            )
        return w

    def _init_beamformer(self, H: torch.Tensor, S_use: torch.Tensor) -> torch.Tensor:
        """Detached RZF seed ``V0`` (strictly the SKA-DU ``rzf_fast`` seed)."""
        with torch.no_grad():
            return init_v_rzf_B_fast(
                H.detach(),
                self.P_max,
                S_use.detach(),
                beta_mode=RZF_BETA_MODE,
                gram_scale_factor=RZF_GRAM_SCALE,
                noise_power=NOISE_POWER,
            ).to(device=H.device, dtype=H.dtype)

    @staticmethod
    def _aligned_phase(h_vec: torch.Tensor) -> torch.Tensor:
        """Unit-modulus phase frame ``exp(j * angle(h))`` of a complex vector.

        The map ``z -> phase * z`` is unitary (invertible) for every channel
        vector, including all-zero channels where the phase is one.
        """
        with torch.no_grad():
            return torch.polar(torch.ones_like(h_vec.real), torch.angle(h_vec))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        H: torch.Tensor,
        S: torch.Tensor,
        user_weights=None,
        return_aux: bool = False,
    ):
        """Predict ``V`` with the selected variant.

        Args:
            H: complex channel ``[B, M, N, K]`` (noise-normalised, as SKA-DU).
            S: association / topology ``[B, M, K]`` (0/1 or soft).
            user_weights: optional per-UE weights ``[K]`` or ``[B, K]``; when
                omitted, the energy-based SKA-DU weight is used.
            return_aux: when true, return ``(V, aux)`` with the same aux keys
                as ``SparseUnfoldingBeamformer`` (``S``/``layers``/``config``).

        Returns:
            ``V`` complex ``[B, M, N, K]``, or ``(V, aux)``.
        """
        if not torch.is_complex(H):
            raise TypeError(f"H must be a complex tensor, got dtype {H.dtype}")
        if H.dim() != 4:
            raise ValueError(f"H must be [B, M, N, K], got shape {tuple(H.shape)}")
        B, M, N, K = H.shape
        if N != self.N:
            raise ValueError(f"model was built for N={self.N}, but H has N={N}")
        if S is None:
            raise ValueError("S (association [B, M, K]) is required")
        if tuple(S.shape) != (B, M, K):
            raise ValueError(
                f"S must be [B, M, K] = {(B, M, K)}, got {tuple(S.shape)}"
            )

        # Compute in the parameter precision; cast the result back to H.dtype.
        p_dtype = next(self.parameters()).dtype
        c_dtype = torch.complex128 if p_dtype == torch.float64 else torch.complex64
        Hw = H.to(dtype=c_dtype)

        S_use = S.to(device=H.device, dtype=Hw.real.dtype).clamp(0.0, 1.0)
        alpha = self._resolve_alpha(Hw, user_weights)              # [B,K]

        # ---- seed: RZF V0 is used by the graph in BOTH variants -------------
        V0 = self._init_beamformer(Hw, S_use)                       # [B,M,N,K]
        self.last_v0 = V0.detach()

        # ---- static candidate graph, built exactly once ---------------------
        edge_mask = build_physics_edge_mask(
            Hw, V0, S_use, self.AP_limit, s_thr=GRAPH_S_THRESHOLD
        )
        self.last_edge_mask = edge_mask.detach()
        edge_bmk = torch.nonzero(edge_mask, as_tuple=False)         # [E,3]
        b_idx = edge_bmk[:, 0]
        m_idx = edge_bmk[:, 1]
        k_idx = edge_bmk[:, 2]
        E = b_idx.numel()

        # ---- per-edge features (H RMS, alpha, S; V_state added per layer) ---
        h_rms = Hw.abs().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        H_norm = Hw / h_rms
        h_flat = torch.view_as_real(
            H_norm[b_idx, m_idx, :, k_idx]
        ).reshape(E, 2 * self.N).to(p_dtype)                        # [E,2N]
        s_flat = S_use[b_idx, m_idx, k_idx].unsqueeze(-1).to(p_dtype)
        a_flat = alpha[b_idx, k_idx].unsqueeze(-1).to(p_dtype)

        # Phase frame of the edge channel vectors (fixed, non-learned).
        h_edges = Hw[b_idx, m_idx, :, k_idx]                        # [E,N]
        phase = self._aligned_phase(h_edges).to(c_dtype)            # [E,N]

        # ---- initial cross-layer hidden states ------------------------------
        ap_hidden = self.ap_emb.to(p_dtype).expand(B, M, self.hidden_node)
        ue_hidden = self.ue_emb.to(p_dtype).expand(B, K, self.hidden_node)

        # Direct starts from zero and predicts absolute beams.  Res starts at
        # the RZF seed and predicts residual vectors.
        if self.residual:
            V_state = V0
        else:
            # Direct never consumes V0: its state starts from zero and is
            # built solely from the learned heads.
            V_state = torch.zeros_like(Hw)

        collect_layers = bool(self.deep_supervision)
        self.last_layer_vs = [] if collect_layers else None
        layer_aux: List[Dict[str, torch.Tensor]] = []

        edge_ap_index = (b_idx * M + m_idx).to(torch.long)
        edge_ue_index = (b_idx * K + k_idx).to(torch.long)
        step = RESIDUAL_STEP if self.residual else DIRECT_STEP

        for layer in range(self.n_layers):
            # 1) Edge encoder.  Layer 0 has no previous beam state to consume,
            #    so its feature vector intentionally omits the V columns.
            if layer == 0:
                edge_feat = torch.cat([h_flat, s_flat, a_flat], dim=-1)
            else:
                v_flat = torch.view_as_real(
                    V_state[b_idx, m_idx, :, k_idx]
                ).reshape(E, 2 * self.N).to(p_dtype)                # [E,2N]
                edge_feat = torch.cat(
                    [h_flat, v_flat, s_flat, a_flat], dim=-1
                )
            z_e = self.edge_encs[layer](edge_feat)                  # [E,h_e]

            # 2) Bidirectional max-pooling: UE -> AP and AP -> UE.
            ap_msg = aggregate(
                z_e, edge_ap_index, B * M, mode="max"
            ).view(B, M, self.hidden_edge)
            ue_msg = aggregate(
                z_e, edge_ue_index, B * K, mode="max"
            ).view(B, K, self.hidden_edge)

            # 3) Node-state updates (cross-layer hidden state carried along).
            ap_hidden = self.ap_upds[layer](
                torch.cat([ap_msg, ap_hidden], dim=-1)
            )                                                       # [B,M,h_n]
            ue_hidden = self.ue_upds[layer](
                torch.cat([ue_msg, ue_hidden], dim=-1)
            )                                                       # [B,K,h_n]

            # 4) Direct complex-vector head in phase-aligned coordinates.
            dec_in = torch.cat(
                [z_e, ap_hidden[b_idx, m_idx], ue_hidden[b_idx, k_idx]], dim=-1
            )
            dec = self.v_heads[layer](dec_in)                       # [E,2N]
            dec_vec = torch.view_as_complex(
                dec.reshape(E, self.N, 2).contiguous()
            )                                                       # [E,N]
            # Invertible channel-phase-aligned frame: no magnitude, no seed,
            # no MRT direction is added to the learned vector.
            delta = (phase * dec_vec) * step                        # [E,N]

            # 5) Scatter to [B,M,N,K]; Res keeps the running iterate.
            V_delta = torch.zeros_like(Hw)
            V_delta[b_idx, m_idx, :, k_idx] = delta
            V_new = (V_delta + V_state) if self.residual else V_delta

            # 6) Identical S-mask + per-AP power projection in both variants.
            V_new = _per_ap_leq_norm_B(
                _mask_by_S_B(V_new, S_use), self.P_max
            )
            V_state = V_new

            if collect_layers:
                self.last_layer_vs.append(V_new)

            if return_aux:
                with torch.no_grad():
                    sm = _hk_vk_smatrix_B(Hw, V_new)
                    sinr = _sinr_from_smatrix_B(sm, NOISE_POWER)
                    sr = torch.log2(1.0 + sinr).sum(1)
                layer_aux.append({"layer": layer, "sum_rate_B": sr.cpu()})

        V_out = V_state.to(dtype=H.dtype)
        if not return_aux:
            return V_out

        aux = {
            "S": {"S_soft": S_use, "S_hard": S_use},
            "layers": layer_aux,
            "config": {"S_from": "external_matching"},
        }
        return V_out, aux
