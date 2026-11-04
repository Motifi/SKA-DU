"""Classical solvers: association and WMMSE-family.

Re-exports everything that used to live in ``Communication_System/WMMSE.py``.
"""

from .association import select_topk_association
from .wmmse import (
    _mask_and_normalize_init,
    _numeric_safeguard_inplace,
    _waterfill_lambda,
    grwmmse_solver_fixedS,
    init_v_zf_rzf_per_ap,
    wmmse_solver_fixedS_jt,
    wmmse_solver_fixedS_jt_trace,
)

__all__ = [
    "select_topk_association",
    "init_v_zf_rzf_per_ap",
    "wmmse_solver_fixedS_jt",
    "wmmse_solver_fixedS_jt_trace",
    "grwmmse_solver_fixedS",
    "_waterfill_lambda",
    "_mask_and_normalize_init",
    "_numeric_safeguard_inplace",
]
