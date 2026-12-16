"""DeepFP (Zhu et al., TCOM 2026), single-stream joint-transmission adaptation.

DNN predicts the multiplier of the *raw* QT direction as in FastFP_net.py.
There is no eigensolver in inference. The optional teacher uses the spectrum
of the full coherent transmit block, not a per-AP simultaneous step.
"""
import torch
from torch import nn

from cf_mimo.models.deepfp_cf import ComplexLinearStepBlock
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B


def gaussian_start(h, s, power, rng):
    v = _mask_by_S_B(torch.randn(h.shape, dtype=h.dtype, device=h.device, generator=rng), s)
    norm2 = v.abs().square().sum((2, 3), keepdim=True)
    return v * (power / norm2.clamp_min(1e-16)).sqrt()


def direction(h, v, alpha):
    """Scaled noise is one. Avoid subtracting nearly equal signal powers."""
    flat = h.flatten(1, 2)
    g = flat.mH @ v.flatten(1, 2)
    diag = g.diagonal(dim1=-2, dim2=-1)
    f = 1 + (g - torch.diag_embed(diag)).abs().square().sum(-1)
    u = f + diag.abs().square()
    a = alpha * diag.abs().square() / (u * f)
    c = alpha * diag / f
    z = flat * c[:, None] - (flat * a[:, None]) @ g
    return z.reshape_as(h), a


@torch.no_grad()
def fastfp_teacher(h, s, alpha, v0, power, iterations=40):
    """NHB step using nonzero eigenvalues of H diag(a) H^H in user space."""
    h = h.to(torch.complex128)
    gram = h.flatten(1, 2).mH @ h.flatten(1, 2)
    v = v0.to(h.dtype)
    for _ in range(iterations):
        z, a = direction(h, v, alpha.double())
        root = a.sqrt()
        bound = torch.linalg.eigvalsh(gram * root[:, None] * root[:, :, None])[:, -1]
        step = 1 / bound.clamp_min(1e-12)
        v = _per_ap_leq_norm_B(_mask_by_S_B(v + z * step[:, None, None, None], s), power)
    return v.to(v0.dtype)


class JournalDeepFP(nn.Module):
    def __init__(self, n=4, layers=8, width=64):
        super().__init__()
        self.blocks = nn.ModuleList(ComplexLinearStepBlock(n, width) for _ in range(layers))
        self.n_layers = layers

    def forward(self, h, s, p_max, alpha, v0):
        v = v0
        active = s.bool().nonzero(as_tuple=True)
        for block in self.blocks:
            z, _ = direction(h, v, alpha)
            u = v.transpose(2, 3)[active]
            d = z.transpose(2, 3)[active]
            step = block(torch.cat((u, d), dim=-1)).real
            updated = torch.zeros_like(v.transpose(2, 3))
            updated[active] = u + step * d
            v = _per_ap_leq_norm_B(updated.transpose(2, 3), p_max)
        return v
