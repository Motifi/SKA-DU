"""Evaluation infrastructure for the compare/plot scripts.

Split from the former ``compare/eval_common.py`` into a small dependency DAG::

    util      -> (nothing but cf_mimo.physics)
    checkpoints -> models
    pools      -> solvers
    config     -> paths
    heads      -> checkpoints, config, baselines, physics
    datasets   -> util
    runner     -> config, heads

Everything is re-exported here so callers can keep using a single import:

    from cf_mimo.evaluation import EvalConfig, ALGO_REGISTRY, eval_all_metrics
"""

from .checkpoints import (
    CKPT_NAME_ORDER,
    _auto_pick_ckpt,
    _load_json_if_exists,
    _select_state_dict,
    build_sparse_unfolding,
    build_deepfp_cf,
    build_dense_graph,
    build_serving_only,
    extract_args,
    load_checkpoint,
    load_deepfp_cf,
    load_dense_graph,
    load_sparse_unfolding,
    load_ska_du,
    load_serving_only,
    resolve_run_dir,
)
from .config import ALGO_REGISTRY, PAPER_ALGO_REGISTRY, EvalConfig
from .paper import reserve_paper_outputs, validate_paper_selection
from cf_mimo.physics import device_select
from .channel_transforms import (
    apply_los_adjustment,
    apply_rayleigh_variance,
    apply_rician_transition,
    convert_to_percent,
    get_steering_vector_los,
)
from .datasets import build_multi_map_test_set, generate_test_set, make_base_cfg
from .heads import (
    ASSOC_BUILDERS,
    GPU_HEADS,
    assoc_topk,
    load_all_models,
    head_sparse_unfolding,
    head_deepfp_cf,
    head_local_mmse,
    head_mrt,
    head_rzf,
    sinr_metric,
    wsr_metric,
)
from .pools import (
    _grwmmse_worker_returnV,
    _init_worker,
    _run_solver_pool_returnV,
    _wmmse_worker_returnV,
    make_persistent_pool,
    run_grwmmse_pool_returnV,
    run_wmmse_pool_returnV,
)
from .runner import eval_all_metrics
from .util import (
    _get_noise_power,
    _prepare_weights,
    _sync_if_cuda,
    build_topk_association_batch,
    set_seed,
    setup_thread_limits,
)

__all__ = [
    # util
    "set_seed", "setup_thread_limits", "_sync_if_cuda", "_get_noise_power", "device_select",
    "_prepare_weights", "build_topk_association_batch",
    # checkpoints
    "CKPT_NAME_ORDER", "load_checkpoint", "resolve_run_dir", "extract_args",
    "build_sparse_unfolding", "build_serving_only", "build_dense_graph", "build_deepfp_cf",
    "load_sparse_unfolding", "load_serving_only", "load_dense_graph", "load_deepfp_cf",
    "load_all_models",
    "_auto_pick_ckpt", "_select_state_dict", "_load_json_if_exists",
    # pools
    "make_persistent_pool", "run_wmmse_pool_returnV", "run_grwmmse_pool_returnV",
    "_init_worker", "_wmmse_worker_returnV", "_grwmmse_worker_returnV",
    "_run_solver_pool_returnV",
    # config
    "EvalConfig", "ALGO_REGISTRY", "PAPER_ALGO_REGISTRY",
    "load_ska_du", "reserve_paper_outputs", "validate_paper_selection",
    # heads / metrics
    "ASSOC_BUILDERS", "GPU_HEADS", "assoc_topk", "wsr_metric", "sinr_metric",
    "head_sparse_unfolding", "head_deepfp_cf", "head_mrt", "head_rzf", "head_local_mmse",
    # runner
    "eval_all_metrics",
    # datasets
    "generate_test_set", "build_multi_map_test_set", "make_base_cfg",
    # channel transforms
    "get_steering_vector_los", "apply_rayleigh_variance",
    "apply_rician_transition", "apply_los_adjustment", "convert_to_percent",
]
