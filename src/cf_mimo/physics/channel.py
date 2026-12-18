"""Channel generation (large-scale fading + log-normal shadowing + Rayleigh).

Moved verbatim from ``Communication_System/attachment.py``.  The RNG call order
inside ``gen_channel`` is part of the reproducibility contract — do not reorder.
"""

from __future__ import annotations

import math

import torch

# =========================================================
# Large-scale fading model constants
# (3GPP-UMi-style variant tuned so that cell-edge SNR ~ 5-10 dB
#  in a 500 m area; shared by gen_channel and gen_channel_batch)
# =========================================================
PL0_DB = 38.0            # pathloss intercept [dB]
PL_EXP = 35.0            # pathloss exponent: PL_dB = PL0_DB + PL_EXP * log10(d)
SHADOWING_STD_DB = 8.0   # log-normal shadowing std [dB]
MIN_DISTANCE_M = 1.0     # distance clamp to avoid log(0) [m]


def gen_channel(cf_network, *, return_beta=False):
    """
    生成符合物理规律的信道 H [M, N, K]
    包含:
    1. Large-scale Pathloss (3GPP UMi model variant)
    2. Log-normal Shadowing (阴影衰落)
    3. Small-scale Rayleigh Fading (瑞利衰落)

    NOTE: the exact RNG call order (randn_like for shadowing, then two
    randn(M,N,K) draws) is part of the reproducibility contract of the
    training/validation pipeline — do not reorder.
    """
    M, N, K = cf_network.M, cf_network.N, cf_network.K

    # 1. 计算距离
    ap_positions = torch.tensor([(ap.x, ap.y) for ap in cf_network.APs], dtype=torch.float32)
    ue_positions = torch.tensor([(ue.x, ue.y) for ue in cf_network.UEs], dtype=torch.float32)

    # [M, 1, 2] - [1, K, 2] -> [M, K, 2] -> norm -> [M, K]
    dists = torch.cdist(ap_positions, ue_positions, p=2)

    # 2. 大尺度衰落: PL_dB = PL0_DB + PL_EXP * log10(d)，距离下限 MIN_DISTANCE_M
    dists = dists.clamp_min(MIN_DISTANCE_M)
    PL_dB = PL0_DB + PL_EXP * torch.log10(dists)

    # 3. 阴影衰落 (Log-normal, std = SHADOWING_STD_DB)
    shadowing = torch.randn_like(PL_dB) * SHADOWING_STD_DB

    total_loss_dB = PL_dB + shadowing

    # 转换回线性尺度: Gain = 10^(-PL_dB / 10)
    large_scale_gain = torch.pow(10.0, -total_loss_dB / 10.0)  # [M, K]

    # 4. 小尺度衰落: H_small ~ CN(0, 1) -> 功率均值为 1
    H_small = (1.0 / math.sqrt(2.0)) * torch.complex(
        torch.randn(M, N, K, dtype=torch.float32),
        torch.randn(M, N, K, dtype=torch.float32)
    )

    # 5. 组合: H = sqrt(LargeScale) * SmallScale，广播 [M, K] -> [M, 1, K]
    H = H_small * torch.sqrt(large_scale_gain.unsqueeze(1))

    return (H, large_scale_gain) if return_beta else H


def gen_channel_batch(ap_pos, ue_pos, N, device=None):
    """
    高性能 batch 信道生成器（可在 GPU 上并行）。
    物理模型与 gen_channel 完全一致（共用同一组常数）。
    输入:
        ap_pos: [B, M, 2] AP 坐标
        ue_pos: [B, K, 2] UE 坐标
        N: AP 天线数
        device: 指定设备 (通常是 cuda)
    输出:
        H: [B, M, N, K] 复数信道
    """
    if device is None: device = ap_pos.device

    B, M, _ = ap_pos.shape
    _, K, _ = ue_pos.shape

    # 1. 距离矩阵 [B, M, K]
    dists = torch.cdist(ap_pos, ue_pos, p=2)

    # 2. 大尺度衰落 (与 gen_channel 同一模型)
    dists = dists.clamp_min(MIN_DISTANCE_M)
    PL_dB = PL0_DB + PL_EXP * torch.log10(dists)

    # 阴影衰落
    shadowing = torch.randn(B, M, K, device=device) * SHADOWING_STD_DB

    total_loss_dB = PL_dB + shadowing
    large_scale_gain = torch.pow(10.0, -total_loss_dB / 10.0)  # [B, M, K]

    # 3. 小尺度衰落: H_small ~ CN(0, 1)
    std_complex = 1.0 / math.sqrt(2.0)
    H_real = torch.randn(B, M, N, K, device=device) * std_complex
    H_imag = torch.randn(B, M, N, K, device=device) * std_complex
    H_small = torch.complex(H_real, H_imag)

    # 4. 组合，广播 [B, M, K] -> [B, M, 1, K]
    H = H_small * torch.sqrt(large_scale_gain.unsqueeze(2))

    return H
