# -*- coding: utf-8 -*-
"""``EvalConfig`` and the algorithm registry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from cf_mimo.paths import PROJECT_ROOT, RUNS_ROOT

# =========================================================
# Config + algorithm registry
# =========================================================
@dataclass
class EvalConfig:
    # scenario
    M: int = 50
    N: int = 4
    K_list: list[int] = field(default_factory=lambda: [30])
    AP_limit: int = 8
    UE_limit: int = 4

    # physics/topology
    P_max: float = 0.2
    area_size: float = 650.0
    min_ap_distance: float = 20.0
    seed: int = 42

    # hotspot
    use_hotspot: bool = True
    num_hotspots: int = 3
    hotspot_radius: float = 50.0
    hotspot_ratio: float = 0.8

    # evaluation
    num_maps: int = 100
    test_size: int = 10

    # WMMSE
    wmmse_it_fixedS: int = 100
    workers: int = 8
    threads_per_worker: int = 1
    maxtasksperchild: int = 50

    # algorithm selection (registry keys)
    algorithms: list[str] = field(default_factory=lambda: ["all"])

    # run ids / names
    run_sparse_unfolding: int = 1
    run_sparse_unfolding_name: str = ""
    run_deepfp_cf: int = 1
    run_deepfp_cf_name: Optional[str] = None

    # roots (new layout: runs/<name>; the legacy runs_<name> spelling still resolves)
    root_sparse_unfolding: str = os.path.join(RUNS_ROOT, "as_dugnn_v2")
    root_deepfp_cf: str = os.path.join(RUNS_ROOT, "deepfp_cf")

    # resolved run directories (set by resolve_paths)
    deepfp_cf_dir: Optional[str] = None

    # saving
    save_dir: str = "compare/results"
    save_csv: str = "comparison_metrics_all_K.csv"

    def should_run(self, algo: str) -> bool:
        return ("all" in self.algorithms) or (algo in self.algorithms)

    def resolve_paths(self, proj_root: Path):
        def _resolve(root: str) -> str:
            p = Path(root)
            if p.is_absolute():
                return str(p)
            parts = p.parts
            # accept the legacy ``runs_<name>`` spelling
            if parts and parts[0].startswith("runs_"):
                return str(proj_root / "runs" / parts[0][len("runs_"):] / Path(*parts[1:]))
            return str(proj_root / p)

        self.root_sparse_unfolding = _resolve(self.root_sparse_unfolding)
        self.root_deepfp_cf = _resolve(self.root_deepfp_cf)

        # Resolved run directory: an explicit *_dir wins over the root.
        self.deepfp_cf_dir = _resolve(self.deepfp_cf_dir or self.root_deepfp_cf)

        out_dir = proj_root / self.save_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.save_csv = str(out_dir / self.save_csv)


# Keep the explicit paper entry outside the legacy "all" lineup.
PAPER_ALGO_REGISTRY: Dict[str, Dict[str, Any]] = {
    "topk_ska_du": {"label": "TopK Association + SKA-DU", "assoc": "topk",
                    "head": "ska_du", "needs": ["ska_du"]},
}

ALGO_REGISTRY: Dict[str, Dict[str, Any]] = {
    "topk_mrt": {"label": "TopK Association + MRT", "assoc": "topk", "head": "mrt", "needs": []},
    "topk_rzf": {"label": "TopK Association + RZF", "assoc": "topk", "head": "rzf", "needs": []},
    "topk_local_mmse": {"label": "TopK Association + local MMSE", "assoc": "topk", "head": "local_mmse", "needs": []},
    "topk_sparse_unfolding": {"label": "TopK Association + Sparse Unfolding", "assoc": "topk", "head": "sparse_unfolding", "needs": ["sparse_unfolding"]},
    "topk_deepfp_cf": {"label": "TopK Association + DeepFP-CF", "assoc": "topk", "head": "deepfp_cf", "needs": ["deepfp_cf"]},
    "topk_wmmse": {"label": "TopK Association + WMMSE", "assoc": "topk", "head": "wmmse", "needs": []},
    "topk_grwmmse": {"label": "TopK Association + G-R-WMMSE", "assoc": "topk", "head": "grwmmse", "needs": []},
}
