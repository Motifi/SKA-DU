"""Training infrastructure: run directories, checkpoints, data buffers, loop.

Split into three modules for readability — ``infra`` (IO/schedules/logging),
``data`` (channel buffer, scenario, validation set) and ``engine`` (the shared
``-WSR`` training loop).  Everything is re-exported here, so callers can always
use ``from cf_mimo.training import X`` without knowing which module holds it.
"""

from .data import (
    MultiMapBuffer,
    build_fixed_val_set,
    build_topk_batch,
    build_user_weights_from_scaled_H,
    generate_map_with_fades,
    make_network_config,
)
from .engine import (
    _resolve_resume_path,
    _try_load_resume_state,
    _unpack_forward,
    evaluate_wsr,
    run_wsr_training,
)
from .infra import (
    TIMING_LOG_HEADER,
    TRAIN_LOG_HEADER,
    CSVLogger,
    apply_lr_schedule,
    apply_lr_schedule_absolute,
    code_version,
    ensure_dir,
    get_next_run_dir,
    resolve_run_root,
    save_checkpoint,
    set_seed,
    setup_cuda_flags,
)

__all__ = [
    # infra
    "set_seed", "ensure_dir", "get_next_run_dir", "resolve_run_root",
    "setup_cuda_flags", "apply_lr_schedule", "apply_lr_schedule_absolute",
    "code_version", "save_checkpoint", "CSVLogger",
    "TRAIN_LOG_HEADER", "TIMING_LOG_HEADER",
    # data
    "generate_map_with_fades", "MultiMapBuffer", "make_network_config",
    "build_user_weights_from_scaled_H", "build_topk_batch", "build_fixed_val_set",
    # engine
    "evaluate_wsr", "run_wsr_training",
    "_resolve_resume_path", "_try_load_resume_state", "_unpack_forward",
]
