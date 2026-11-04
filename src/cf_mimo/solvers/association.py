"""AP-UE association (Top-K greedy).

Moved verbatim from ``Communication_System/WMMSE.py``.
"""

from __future__ import annotations

import torch


def select_topk_association(H, ap_limit, ue_limit=None):
    """
    Greedy / Top-L Association Strategy.
    """
    if H.dim() == 3:
        # Single sample: [M, N, K]
        gain = (H.abs() ** 2).sum(dim=1)
        M, K = gain.shape
        device = gain.device

        S = torch.zeros(M, K, device=device)
        topk_val, topk_idx = torch.topk(gain, k=ap_limit, dim=0)

        for k in range(K):
            S[topk_idx[:, k], k] = 1.0

        if ue_limit is not None and ue_limit > 0:
            for m in range(M):
                connected_ues = S[m, :].nonzero().squeeze(-1)
                if connected_ues.numel() > ue_limit:
                    m_gains = gain[m, connected_ues]
                    _, keep_idx = torch.topk(m_gains, k=ue_limit)
                    S[m, :] = 0.0
                    S[m, connected_ues[keep_idx]] = 1.0
        return S

    elif H.dim() == 4:
        B = H.shape[0]
        return torch.stack([select_topk_association(H[b], ap_limit, ue_limit) for b in range(B)])
