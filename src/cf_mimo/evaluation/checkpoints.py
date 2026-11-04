# -*- coding: utf-8 -*-
"""Checkpoint loading, model factories and run-directory resolution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch

from cf_mimo.models import (
    SparseUnfoldingBeamformer,
    SKA_DU,
    DUDNN,
    DeepFP_CF,
    DenseGraphUnfolding,
    ServingOnlyUnfolding,
)

# =========================================================
# Checkpoint & run-dir resolution
# =========================================================
CKPT_NAME_ORDER = ["best.pt", "latest.pt", "final.pt", "best.pth", "latest.pth", "final.pth"]


def _load_json_if_exists(path: Path) -> dict:
    if path is None or (not path.exists()):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _select_state_dict(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise TypeError("Checkpoint is not a dict-like payload.")

    for key in ("model_state_dict", "state_dict", "model"):
        if key in obj and isinstance(obj[key], dict):
            sd = obj[key]
            if any(k.startswith("module.") for k in sd.keys()):
                sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            return sd

    sd = obj
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd


def _auto_pick_ckpt(run_dir: Path, names: Optional[list[str]] = None) -> Optional[str]:
    if run_dir is None or not run_dir.exists():
        return None
    for n in (names or CKPT_NAME_ORDER):
        p = run_dir / n
        if p.exists():
            return str(p)
    return None


def extract_args(raw: Any, run_dir: Optional[Path]) -> dict:
    """Checkpoint args with an args.json fallback."""
    if isinstance(raw, dict) and raw.get("args"):
        return raw["args"]
    return _load_json_if_exists(run_dir / "args.json" if run_dir is not None else None)


def resolve_run_dir(root: Path, run: Optional[int], run_name: str = "", prefix: str = "run") -> Optional[Path]:
    """
    Unified run-dir resolution:
      - run_name non-empty -> root/<run_name>
      - else run > 0       -> root/<prefix>_<run>
      - else run in (None, 0) -> latest indexed run (largest suffix)
    """
    if root is None or not root.exists():
        return None
    if run_name:
        cand = root / run_name
        if cand.exists():
            return cand
    if run is not None and int(run) > 0:
        cand = root / f"{prefix}_{int(run)}"
        return cand if cand.exists() else None
    # latest indexed run
    best, best_idx = None, -1
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith(prefix + "_"):
            suffix = p.name[len(prefix) + 1:]
            if suffix.isdigit() and int(suffix) > best_idx:
                best, best_idx = p, int(suffix)
    return best


def load_checkpoint(run_dir: Path, names: Optional[list[str]] = None):
    """
    Returns (raw_payload, state_dict) or (None, None) if no checkpoint found.
    Handles both the dict checkpoints and the bare-state_dict .pth/.pt files.
    """
    ckpt = _auto_pick_ckpt(run_dir, names)
    if ckpt is None:
        return None, None
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    return raw, _select_state_dict(raw)


# =========================================================
# Model factories (rebuilt from checkpoint args)
# =========================================================
def build_sparse_unfolding(cf_net, args: dict, device: torch.device, *, model_cls=SparseUnfoldingBeamformer) -> SparseUnfoldingBeamformer:
    s_cfg = {
        "u_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "u_hidden_user": int(args.get("gnn_hidden_node", 128)),
        "u_agg": str(args.get("u_agg", "max")),
        "w_hidden": int(args.get("w_hidden", 64)),
        "v_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "v_hidden_node": int(args.get("gnn_hidden_node", 128)),
        "v_agg": str(args.get("agg_mode", "max")),
        "enable_nan_guard": False,
        "enable_layer_aux": False,
        "prune_mode": str(args.get("prune_mode", "heuristic")),
        "prune_C": int(args.get("prune_C", 16)),
        "prune_scorer_hidden": int(args.get("prune_scorer_hidden", 64)),
        "prune_warmup_steps": int(args.get("prune_warmup_steps", 0)),
        "prune_entropy_weight": float(args.get("prune_entropy_weight", 0.0)),
        "gate_hidden": int(args.get("gate_hidden", 64)),
        "gate_threshold": float(args.get("gate_threshold", 0.5)),
        "gate_cand_h_mul": int(args.get("gate_cand_h_mul", 3)),
        "gate_cand_eff_mul": int(args.get("gate_cand_eff_mul", 3)),
        "gate_count_weight": float(args.get("gate_count_weight", 0.1)),
        "gate_entropy_weight": float(args.get("gate_entropy_weight", 0.0)),
        "gate_budget_frac": float(args.get("gate_budget_frac", 0.8)),
        # Preserve gated-family and freeze-schedule training settings.
        "gate_topk_C": int(args.get("gate_topk_C", 24)),
        "gate_global_B": int(args.get("gate_global_B", 720)),
        "prune_freeze_step": int(args.get("prune_freeze_step", 0)),
        "graph_refresh_every": int(args.get("graph_refresh_every", 1)),
        "graph_C_schedule": args.get("graph_C_schedule", None),
        # init_mode/graph_init: absent in legacy checkpoints -> "mrt" == historical
        "init_mode": str(args.get("init_mode") or "mrt"),
        "graph_init": (str(args["graph_init"]) if args.get("graph_init") is not None else None),
        # P1 edge-selection mode: absent in legacy checkpoints -> "physics" == historical
        "graph_edge_mode": str(args.get("graph_edge_mode") or "physics"),
        "graph_random_seed": args.get("graph_random_seed", None),
        # Preserve the trained graph configuration, including single-score
        # and non-default budget settings.
        "graph_C_h_mul": int(args.get("graph_C_h_mul", 3)),
        "graph_C_eff_mul": int(args.get("graph_C_eff_mul", 3)),
        "graph_s_thr": float(args.get("graph_s_thr", 0.01)),
        "graph_single_score": args.get("graph_single_score", None),
        # R8: absent in every legacy checkpoint -> False == historical model.
        "use_user_weights": bool(args.get("use_user_weights", False)),
        # Upgrade (Idea 1 / Idea 2 / Idea 3): absent in every legacy
        # checkpoint -> all OFF / legacy values == historical model.
        "phys_uw": bool(args.get("phys_uw", False)),
        "phys_grad_feat": bool(args.get("phys_grad_feat", False)),
        "untie_layers": bool(args.get("untie_layers", False)),
        "zero_init_residual": bool(args.get("zero_init_residual", False)),
        "deep_supervision": bool(args.get("deep_supervision", False)),
        "deep_supervision_weight": float(args.get("deep_supervision_weight", 0.3)),
        "v_head_mode": str(args.get("v_head_mode") or "mlp"),
    }
    # The model derives its default budget from AP_limit; forward a recorded
    # value only when present.
    if args.get("graph_single_budget") is not None:
        s_cfg["graph_single_budget"] = int(args["graph_single_budget"])

    return model_cls(
        cf_network=cf_net,
        n_layers=int(args.get("n_layers", 4)),
        s_cfg=s_cfg,
        noise_power=1.0,
    ).to(device)


def build_deepfp_cf(cf_net, args: dict, device: torch.device) -> DeepFP_CF:
    """Deep-unfolded FP beamformer (shortlist baseline)."""
    return DeepFP_CF(
        N=int(getattr(cf_net, "N")),
        n_layers=int(args.get("cf_layers", 8)),
        hidden_size=int(args.get("cf_hidden", 64)),
        init_mode=str(args.get("cf_init_mode", "mrt")),
        noise_power=float(args.get("cf_noise_power", 1.0)),
    ).to(device)


def build_serving_only(cf_net, args: dict, device: torch.device):
    """Build the distinct serving-only architecture.

    Its state_dict keys can match the sparse model despite different graph
    behavior, so select the factory explicitly. Historical serving-only runs
    include ``runs/dusgnn/run_2/M50_K30``; the paper sparse checkpoint is
    under ``runs/as_dugnn_v2/run_1``.
    """
    s_cfg = {
        "u_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "u_hidden_user": int(args.get("gnn_hidden_node", 128)),
        "u_agg": str(args.get("u_agg", "max")),
        "w_hidden": int(args.get("w_hidden", 64)),
        "v_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "v_hidden_node": int(args.get("gnn_hidden_node", 128)),
        "v_agg": str(args.get("agg_mode", "max")),
        "enable_nan_guard": False,
        "enable_layer_aux": False,
    }
    return ServingOnlyUnfolding(
        cf_network=cf_net,
        n_layers=int(args.get("n_layers", 4)),
        s_cfg=s_cfg,
        noise_power=1.0,
    ).to(device)


def load_serving_only(run_dir: Path, cf_net, device: torch.device):
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        print(f"[Warn] ServingOnlyUnfolding (serving-only) ckpt not found in {run_dir}")
        return None
    args = extract_args(raw, run_dir)
    model = build_serving_only(cf_net, args, device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[Info] ServingOnlyUnfolding (serving-only) <- {_auto_pick_ckpt(run_dir)} "
          f"(missing={len(miss)}, unexpected={len(unexp)})")
    model.eval()
    return model


def build_dense_graph(cf_net, args: dict, device: torch.device) -> DenseGraphUnfolding:
    """The dense unfolding endpoint (P1's arm 4).

    DenseGraphUnfolding uses the complete AP--UE graph, so its s_cfg carries ONLY the
    module widths -- there is no graph-config key to lose here. Kept
    deliberately explicit rather than reusing build_sparse_unfolding so that a future
    edit to one factory cannot silently change the other.
    """
    s_cfg = {
        "u_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "u_hidden_user": int(args.get("gnn_hidden_node", 128)),
        "u_agg": str(args.get("u_agg", "max")),
        "w_hidden": int(args.get("w_hidden", 64)),
        "v_hidden_edge": int(args.get("gnn_hidden_edge", 128)),
        "v_hidden_node": int(args.get("gnn_hidden_node", 128)),
        "v_agg": str(args.get("agg_mode", "max")),
        "enable_nan_guard": False,
        "enable_layer_aux": False,
    }
    return DenseGraphUnfolding(
        cf_network=cf_net,
        n_layers=int(args.get("n_layers", 4)),
        s_cfg=s_cfg,
        noise_power=1.0,
    ).to(device)


def load_dense_graph(run_dir: Path, cf_net, device: torch.device) -> Optional[DenseGraphUnfolding]:
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        print(f"[Warn] dense graph unfolding ckpt not found in {run_dir}")
        return None
    args = extract_args(raw, run_dir)
    model = build_dense_graph(cf_net, args, device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[Info] dense graph unfolding <- {_auto_pick_ckpt(run_dir)} (missing={len(miss)}, unexpected={len(unexp)})")
    model.eval()
    return model


def load_sparse_unfolding(run_dir: Path, cf_net, device: torch.device) -> Optional[SparseUnfoldingBeamformer]:
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        print(f"[Warn] sparse unfolding ckpt not found in {run_dir}")
        return None
    args = extract_args(raw, run_dir)
    model = build_sparse_unfolding(cf_net, args, device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[Info] sparse unfolding <- {_auto_pick_ckpt(run_dir)} (missing={len(miss)}, unexpected={len(unexp)})")
    model.eval()
    return model


# Missing recorded structure is rejected, not filled from legacy defaults.
_PAPER_MODEL_ARGS = {
    "n_layers": 4, "gnn_hidden_edge": 128, "gnn_hidden_node": 128,
    "w_hidden": 64, "u_agg": "max", "agg_mode": "max",
    "init_mode": "rzf_fast", "graph_init": None, "prune_mode": "heuristic",
    "graph_edge_mode": "physics", "graph_C_h_mul": 3, "graph_C_eff_mul": 3,
    "graph_C_schedule": None, "graph_single_score": None, "graph_refresh_every": 4,
    "use_user_weights": True, "phys_uw": True, "phys_grad_feat": True,
    "untie_layers": True, "zero_init_residual": True, "deep_supervision": True,
    "deep_supervision_weight": 0.3, "v_head_mode": "subproblem",
}


def load_ska_du(run_dir: Path, cf_net, device: torch.device) -> SKA_DU:
    """Rebuild recorded paper structure and load its weights strictly.

    Historical paper runs did not expose or record graph_s_thr; the model's
    historical default is 0.01. A recorded conflicting value is rejected.
    Configuration validation does not establish arbitrary file provenance.
    """
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        raise FileNotFoundError(f"SKA-DU checkpoint not found in {run_dir}")
    if not isinstance(raw, dict) or type(raw.get("K")) is not int or raw["K"] != int(cf_net.K):
        raise ValueError("SKA-DU checkpoint must record the evaluated K")
    args = extract_args(raw, run_dir)
    if not isinstance(args, dict):
        raise ValueError("SKA-DU checkpoint must contain model argument metadata")
    for key, expected in _PAPER_MODEL_ARGS.items():
        if key not in args:
            raise ValueError(f"SKA-DU checkpoint missing required argument: {key}")
        value = args[key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"SKA-DU requires {key}={expected!r}, got {value!r}")
    if "graph_s_thr" in args and args["graph_s_thr"] != 0.01:
        raise ValueError("SKA-DU requires graph_s_thr=0.01")
    model = build_sparse_unfolding(cf_net, args, device, model_cls=SKA_DU)
    model.load_state_dict(sd, strict=True)
    print(f"[Info] SKA-DU <- {_auto_pick_ckpt(run_dir)} (strict)")
    model.eval()
    return model


def load_deepfp_cf(run_dir: Path, cf_net, device: torch.device) -> Optional[DeepFP_CF]:
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        print(f"[Warn] DeepFP-CF ckpt not found in {run_dir}")
        return None
    args = extract_args(raw, run_dir)
    model = build_deepfp_cf(cf_net, args, device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[Info] DeepFP-CF <- {_auto_pick_ckpt(run_dir)} (missing={len(miss)}, unexpected={len(unexp)})")
    model.eval()
    return model
