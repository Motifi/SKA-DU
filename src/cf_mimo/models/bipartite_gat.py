"""Four untied edge-attention layers for the TCOM R2 data-driven baseline.

AP and user attention is normalized separately on the same sparse graph. A
signed dot-product attention path additionally mixes users without discarding
the complex phase of their interactions. No receiver, MSE, KKT update, or
analytical gradient is used. The only linear solve is the shared Fast RZF seed.
"""
from __future__ import annotations

import torch
from torch import nn

from cf_mimo.models.blackbox_gnn import build_physics_edge_mask
from cf_mimo.models.ska_du.model import init_v_rzf_B_fast
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B


def _cartesian(z):
    return torch.view_as_real(z).flatten(-2)


def _pool(x, logit, index, count):
    """Separate neighbor softmax per head followed by a weighted sum.

    The detached maximum only stabilizes the softmax, it is never a message.
    A missing neighborhood contributes zero.
    """
    n_heads = logit.shape[1]
    idx = index[:, None].expand_as(logit)
    offset = logit.new_full((count, n_heads), -torch.inf)
    offset.scatter_reduce_(0, idx, logit.detach(), reduce="amax")
    weight = (logit - offset[index]).exp()
    denom = weight.new_zeros(count, n_heads).index_add_(0, index, weight)
    weight = weight / denom[index].clamp_min(1e-12)
    value = (x.unflatten(1, (n_heads, -1)) * weight[..., None]).flatten(1)
    return x.new_zeros(count, x.shape[1]).index_add_(0, index, value)


def _mlp(d_in, width, d_out):
    return nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, d_out),
                         nn.LayerNorm(d_out))


class EdgeAttention(nn.Module):
    def __init__(self, antennas, width=112, heads=4):
        super().__init__()
        self.width = width
        # Real/imaginary H_rms and V, S, alpha, global and link scales,
        # local beam norm, own complex score and in/out cross-score norms.
        self.edge = _mlp(4 * antennas + 9, width, width)
        self.attention = nn.Linear(width, 2 * heads, bias=False)
        self.ap = _mlp(2 * width, width, width)
        self.ue = _mlp(2 * width, width, width)
        self.combine = _mlp(3 * width, width, width)
        # Edge-dependent value gating and unrestricted Cartesian residual.
        self.value = nn.Linear(width, 2)
        self.decode = nn.Linear(width, 2 * antennas + 6)
        nn.init.normal_(self.decode.weight, std=.002)
        nn.init.zeros_(self.decode.bias)

    def forward(self, fixed, v, user_query, direction, index, nodes, lookup):
        b, m, k = index
        ap_id, ue_id = lookup
        B, M, N, K = v.shape
        # Queries/keys are G-masked channel columns and current user beams.
        scores = user_query.mH @ v.reshape(B, M*N, K)
        own = scores.diagonal(dim1=-2, dim2=-1)
        cross = scores - torch.diag_embed(own)
        power = cross.abs().square()
        stats = torch.stack((own.real, own.imag, torch.log1p(1e4 * power.sum(-1)) * .2,
                             torch.log1p(1e4 * power.sum(-2)) * .2), -1)
        ve = v[b, m, :, k]
        z = self.edge(torch.cat((fixed, _cartesian(ve) * 5.,
                                 ve.norm(dim=-1, keepdim=True) * 3., stats[b, k]), -1))
        l_ap, l_ue = self.attention(z).chunk(2, -1)
        ap = self.ap(torch.cat((_pool(z, l_ap, ap_id, B*M), nodes[0]), -1))
        ue = self.ue(torch.cat((_pool(z, l_ue, ue_id, B*K), nodes[1]), -1))
        hidden = self.combine(torch.cat((z, ap[ap_id], ue[ue_id]), -1))
        # Signed complex attention: learned edge values summed over other
        # users. The operation uses only the candidate edges in G.
        val = torch.view_as_complex(self.value(hidden).contiguous())
        values = torch.zeros_like(v)
        values[b, m, :, k] = direction * val[:, None]
        context = (values.reshape(B, M*N, K) @ cross).view_as(v)[b, m, :, k]
        coeff = torch.view_as_complex(self.decode(hidden).reshape(len(b), N+3, 2))
        dv = (.05 * coeff[:, :N] + coeff[:, N:N+1] * ve
              + .25 * coeff[:, N+1:N+2] * direction + coeff[:, N+2:] * context)
        delta = torch.zeros_like(v)
        delta[b, m, :, k] = dv
        return delta, (ap, ue)


class BipartiteGAT(nn.Module):
    """Parameter-matched Cartesian edge predictor with bidirectional attention."""
    def __init__(self, N=4, P_max=.2, AP_limit=8):
        super().__init__()
        self.N, self.P_max, self.AP_limit = N, P_max, AP_limit
        self.n_layers = 4
        self.deep_supervision, self.deep_supervision_weight = True, .3
        self.layers = nn.ModuleList(EdgeAttention(N) for _ in range(self.n_layers))
        self.ap_init = nn.Parameter(torch.randn(1, self.layers[0].width) * .01)
        self.ue_init = nn.Parameter(torch.randn(1, self.layers[0].width) * .01)

    def forward(self, H, S, user_weights=None, return_aux=False):
        B, M, N, K = H.shape
        if N != self.N or S.shape != (B, M, K):
            raise ValueError("Invalid channel/association shape")
        if user_weights is None:
            a = 1 / (H.abs().square().sum((1, 2)).sqrt() + 1e-6)
            user_weights = a / a.mean(-1, keepdim=True).clamp_min(1e-9)
        alpha = user_weights.to(H.real).expand(B, K)
        s = S.to(H.real)
        with torch.no_grad():
            v = init_v_rzf_B_fast(H, self.P_max, s, beta_mode="gram", gram_scale_factor=.01)
            graph = build_physics_edge_mask(H, v, s, self.AP_limit)
        self.last_edge_mask = graph
        self.last_v0 = v
        b, m, k = graph.nonzero(as_tuple=True)
        lookup = (b*M + m, b*K + k)
        rms = H.abs().square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-9)
        h = H / rms
        he = h[b, m, :, k]
        length = he.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        direction = he / length
        q = (h * graph.unsqueeze(2)).reshape(B, M*N, K)
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-9)
        fixed = torch.cat((_cartesian(he), s[b, m, k, None], alpha[b, k, None],
                           .25 * length.log(), .25 * rms.reshape(B, 1)[b].log()), -1)
        nodes = (self.ap_init.expand(B*M, -1), self.ue_init.expand(B*K, -1))
        self.last_layer_vs = []
        for layer in self.layers:
            delta, nodes = layer(fixed, v, q, direction, (b, m, k), nodes, lookup)
            v = _per_ap_leq_norm_B(_mask_by_S_B(v + delta, s), self.P_max)
            self.last_layer_vs.append(v)
        return (v, {"S": {"S_hard": s}, "layers": self.last_layer_vs}) if return_aux else v
