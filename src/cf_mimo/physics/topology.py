"""Network topology: ``NetWorkConfig`` and ``gen_model``.

Moved verbatim from ``Communication_System/gen_model.py``. The only change is
that matplotlib is no longer imported at module scope — ``CellFreeNetwork.plot``
imports it lazily, so training/eval no longer pay for a plotting backend.
"""

from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class NetWorkConfig:
    # 拓扑参数
    M: int = 30
    N: int = 4
    K: int = 45  # 或其他 K 值

    # [物理参数修改 - 真实值]
    # P_max: 23 dBm = 0.2 Watts (Small Cell) 或 30 dBm = 1.0 Watt
    P_max: float = 0.2

    # AP_limit / UE_limit: 保持之前的博弈设置
    AP_limit: int = 8
    UE_limit: int = 4

    # 区域大小: 500x500 m 对于小基站是合适的
    area_size: float = 500.0
    min_ap_distance: float = 15.0

    # [物理参数修改 - 真实噪声]
    # Noise: -102 dBm = 6.3e-14 Watts (20MHz Bandwidth, 9dB Noise Figure)
    # 这是一个非常小的数，但也是真实的物理噪声
    noise_power: float = 6.3e-14

    # 其他参数保持不变...
    # alpha: 用户权重，期望为长度 K 的序列或 None
    alpha: Optional[list] = None
    seed: int = 2024
    use_hotspot: bool = True
    num_hotspots: int = 3
    hotspot_radius: float = 40.0
    hotspot_ratio: float = 0.8
    strict_spacing: bool = False  # opt in without changing archived draws

    def __post_init__(self):
        # 参数一致性检查（本类是 stdlib dataclass，pydantic validator 不适用）。
        # 只告警不报错：AP_limit > M 时 Top-K 关联会自动截断，属无害配置。
        if self.AP_limit > self.M:
            warnings.warn(f"AP_limit {self.AP_limit} is larger than AP amount {self.M}; "
                          f"association will be capped at M.")
        if self.alpha is not None and len(self.alpha) != self.K:
            warnings.warn(f"the length of alpha {len(self.alpha)} != UE amount {self.K}.")


class NetworkEntity:
    """网络实体"""

    def __init__(self, entity_id: int, x: float, y: float):
        self.id = entity_id
        self.position = np.array([x, y], dtype=np.float32)

    @property
    def x(self):
        return self.position[0]

    @property
    def y(self):
        return self.position[1]


class AP(NetworkEntity):
    """接入点信息"""

    def __init__(self, entity_id: int, x: float, y: float, N: int, P_max: float):
        super().__init__(entity_id, x, y)
        self.N = N
        self.P_max = P_max

    def __repr__(self):
        return f"AP(id={self.id}, pos=({self.position[0]:.1f}, {self.position[1]:.1f}), N={self.N})"


class UE(NetworkEntity):
    """用户设备(UE)"""

    def __init__(self, entity_id: int, x: float, y: float):
        super().__init__(entity_id, x, y)
        self.connected_aps: List[AP] = []  # 连接的AP列表

    def __repr__(self):
        return f"UE(id={self.id}, pos=({self.position[0]:.1f}, {self.position[1]:.1f}))"


class CellFreeNetwork:
    """Cell-Free 网络"""

    def __init__(self, config: NetWorkConfig):
        self.config = config
        self.M = config.M
        self.N = config.N
        self.K = config.K
        self.P_max = config.P_max
        self.AP_limit = config.AP_limit
        self.UE_limit = config.UE_limit
        self.noise_power = float(config.noise_power)
        self.alpha = config.alpha
        self.APs: List[AP] = []
        self.UEs: List[UE] = []
        self._rng = random.Random(config.seed)

    def reset(self):
        """重置网络状态"""
        self.APs = []
        self.UEs = []

    def poisson_disk_sampling(self, radius: float, width: float, height: float, k: int = 30) -> List[
        Tuple[float, float]]:
        """Poisson Disk Sampling算法"""
        cell_size = radius / np.sqrt(2)
        reach = 2 if getattr(self.config, "strict_spacing", False) else 1
        grid_width = int(math.ceil(width / cell_size))
        grid_height = int(math.ceil(height / cell_size))
        grid = [-1] * (grid_width * grid_height)

        # 初始点
        x0 = self._rng.uniform(0, width)
        y0 = self._rng.uniform(0, height)
        initial_index_x = int(x0 // cell_size)
        initial_index_y = int(y0 // cell_size)
        grid[initial_index_y * grid_width + initial_index_x] = 0

        points = [(x0, y0)]
        active_list = [0]

        while active_list:
            idx = self._rng.choice(active_list)
            ox, oy = points[idx]
            found = False

            for _ in range(k):
                r = self._rng.uniform(radius, 2 * radius)
                theta = self._rng.uniform(0, 2 * math.pi)
                nx = ox + r * math.cos(theta)
                ny = oy + r * math.sin(theta)

                if not (0 <= nx < width and 0 <= ny < height):
                    continue

                col = int(nx // cell_size)
                row = int(ny // cell_size)
                too_close = False

                for gc in range(max(col - reach, 0), min(col + reach + 1, grid_width)):
                    for gr in range(max(row - reach, 0), min(row + reach + 1, grid_height)):
                        grid_idx = gr * grid_width + gc
                        point_idx = grid[grid_idx]
                        if point_idx != -1:
                            px, py = points[point_idx]
                            if math.hypot(nx - px, ny - py) < radius:
                                too_close = True
                                break
                    if too_close:
                        break

                if not too_close:
                    points.append((nx, ny))
                    active_list.append(len(points) - 1)
                    grid[row * grid_width + col] = len(points) - 1
                    found = True
                    break

            if not found:
                active_list.remove(idx)

        return points

    def generate_positions(self):
        """生成AP和UE的位置"""
        # -------------------------------------------------
        # 1. 生成 AP 位置 (保持 Poisson Disk Sampling 不变)
        #    AP 均匀分布更能体现出 UE 聚集分布时的负载不均衡
        # -------------------------------------------------
        candidate_points = self.poisson_disk_sampling(
            radius=self.config.min_ap_distance,
            width=self.config.area_size,
            height=self.config.area_size,
            k=30
        )

        num_candidates = len(candidate_points)
        if num_candidates < self.config.M:
            print(f"[Warning] Only generated {num_candidates} AP positions (< {self.config.M})")
            # 如果点不够，允许重复采样补齐，或者直接截断
            chosen_points = candidate_points + self._rng.choices(candidate_points, k=self.config.M - num_candidates)
        else:
            chosen_points = self._rng.sample(candidate_points, self.config.M)

        self.APs = [
            AP(i, x, y, self.config.N, self.config.P_max)
            for i, (x, y) in enumerate(chosen_points)
        ]

        # -------------------------------------------------
        # 2. 生成 UE 位置 (引入 Hotspot 逻辑)
        # -------------------------------------------------
        self.UEs = []

        # 预先生成热点中心 (随机选几个点)
        if self.config.use_hotspot:
            centers = []
            for _ in range(self.config.num_hotspots):
                # 稍微避开边界，防止热点大部分在地图外
                margin = self.config.hotspot_radius
                cx = self._rng.uniform(margin, self.config.area_size - margin)
                cy = self._rng.uniform(margin, self.config.area_size - margin)
                centers.append((cx, cy))

        for i in range(self.config.K):
            # 决定这个用户是 "热点用户" 还是 "背景用户"
            is_hotspot_user = False
            if self.config.use_hotspot:
                if self._rng.random() < self.config.hotspot_ratio:
                    is_hotspot_user = True

            if is_hotspot_user:
                # --- 热点生成模式 (高斯分布) ---
                # 随机选一个热点中心
                cx, cy = self._rng.choice(centers)
                # 添加高斯噪声
                sigma = self.config.hotspot_radius
                ux = self._rng.gauss(cx, sigma)
                uy = self._rng.gauss(cy, sigma)
            else:
                # --- 均匀分布模式 (Uniform) ---
                ux = self._rng.uniform(0, self.config.area_size)
                uy = self._rng.uniform(0, self.config.area_size)

            # 边界限制 (Clamp)，防止跑出地图
            ux = max(0.0, min(self.config.area_size, ux))
            uy = max(0.0, min(self.config.area_size, uy))

            self.UEs.append(UE(i, ux, uy))

    def plot(self, show_connections=True):
        """可视化网络（matplotlib 懒加载，避免拖累训练/评测的 import 时间）"""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 10))

        # 绘制AP
        ap_x = [ap.position[0] for ap in self.APs]
        ap_y = [ap.position[1] for ap in self.APs]
        plt.scatter(ap_x, ap_y, c='red', s=100, label='APs')

        # 绘制UE
        ue_x = [ue.position[0] for ue in self.UEs]
        ue_y = [ue.position[1] for ue in self.UEs]
        plt.scatter(ue_x, ue_y, c='blue', s=50, label='UEs')

        # 绘制连接关系
        if show_connections and hasattr(self.UEs[0], 'connected_aps'):
            for ue in self.UEs:
                for ap in ue.connected_aps:
                    plt.plot(
                        [ue.position[0], ap.position[0]],
                        [ue.position[1], ap.position[1]],
                        'gray', alpha=0.3, linewidth=0.5
                    )

        plt.title(f"Cell-Free Network (M={self.config.M}, K={self.config.K})")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.grid(True)
        plt.legend()
        plt.show()


def gen_model(config: NetWorkConfig) -> CellFreeNetwork:
    """生成网络模型"""
    cf_network = CellFreeNetwork(config)
    cf_network.generate_positions()
    return cf_network
