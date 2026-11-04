"""Physics layer: topology, channel, rate objective, feasibility, graph ops.

This package is the only source of truth for the physical model.  All names
that used to live in ``Communication_System/attachment.py`` and
``Communication_System/gen_model.py`` are re-exported here, so existing
``from cf_mimo.physics import X`` imports keep working regardless of which
submodule actually defines ``X``.
"""

from .channel import (
    MIN_DISTANCE_M,
    PL0_DB,
    PL_EXP,
    SHADOWING_STD_DB,
    gen_channel,
    gen_channel_batch,
)
from .device import device_select
from .feasibility import (
    _mask_by_S_B,
    _normalize_per_ap_single,
    _per_ap_leq_norm_B,
    _to_bool_mask,
    init_v_mrt_B,
    init_v_rzf_B_fast,
)
from .graph import (
    _check_agg_mode,
    aggregate,
    aggregate_weighted,
    build_graph_batched,
    scatter_softmax,
)
from .rate import (
    _hk_vk_smatrix_B,
    _sinr_from_smatrix_B,
    cal_weighted_sum_rate,
    safe_nan_to_num,
)
from .topology import AP, CellFreeNetwork, NetWorkConfig, NetworkEntity, UE, gen_model

__all__ = [
    # topology
    "NetWorkConfig", "NetworkEntity", "AP", "UE", "CellFreeNetwork", "gen_model",
    # channel
    "gen_channel", "gen_channel_batch",
    "PL0_DB", "PL_EXP", "SHADOWING_STD_DB", "MIN_DISTANCE_M",
    # objective / diagnostics
    "cal_weighted_sum_rate", "safe_nan_to_num", "_hk_vk_smatrix_B", "_sinr_from_smatrix_B",
    # feasibility
    "_mask_by_S_B", "_per_ap_leq_norm_B", "init_v_mrt_B", "init_v_rzf_B_fast",
    "_to_bool_mask", "_normalize_per_ap_single",
    # graph
    "build_graph_batched", "aggregate", "scatter_softmax", "aggregate_weighted", "_check_agg_mode",
    # device
    "device_select",
]
