# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import argparse
import math
from pathlib import Path

# thread control env (set BEFORE numpy/torch import)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

from cf_mimo.paths import PROJECT_ROOT as project_root

from cf_mimo.physics import NetWorkConfig, gen_model
from cf_mimo.physics import cal_weighted_sum_rate, _mask_by_S_B, _per_ap_leq_norm_B

from cf_mimo.evaluation import (
    set_seed,
    EvalConfig,
    _prepare_weights as compute_user_weights,
    build_topk_association_batch as build_topk_batch,
    resolve_run_dir,
    load_checkpoint,
    build_multi_map_test_set,
    build_sparse_unfolding as _build_sparse_ckpt,
    build_deepfp_cf as _build_deepfp_cf_ckpt,
    extract_args,
)


def setup_thread_limits(num_torch_threads: int = 1):
    num_torch_threads = max(1, int(num_torch_threads))
    try:
        torch.set_num_threads(num_torch_threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def build_cfg(args, K: int, seed: int | None = None) -> NetWorkConfig:
    return NetWorkConfig(
        M=int(args.M),
        N=int(args.N),
        K=int(K),
        P_max=float(args.P_max),
        AP_limit=int(args.AP_limit),
        UE_limit=int(args.UE_limit),
        area_size=float(args.area_size),
        min_ap_distance=float(args.min_ap_distance),
        seed=int(args.seed if seed is None else seed),
        use_hotspot=bool(args.use_hotspot),
        num_hotspots=int(args.num_hotspots),
        hotspot_radius=float(args.hotspot_radius),
        hotspot_ratio=float(args.hotspot_ratio),
    )


def find_ckpt(root_dir: Path, run_id: int, scenario: str, filenames) -> Path | None:
    run_dir = resolve_run_dir(root_dir, run_id, "", "run")
    if run_dir is None:
        return None
    base = run_dir / scenario
    for name in filenames:
        p = base / name
        if p.exists():
            return p
    return None


def load_weights(
    model: torch.nn.Module,
    ckpt_path: Path | None,
    device: torch.device,
    skip_shape_mismatch_keys=("ue_emb_layer.weight", "ap_emb_layer.weight"),
) -> bool:
    if ckpt_path is None:
        print(f"[Warn] Checkpoint not found: {ckpt_path}")
        return False

    _, state = load_checkpoint(Path(ckpt_path).parent, [Path(ckpt_path).name])

    model_state = model.state_dict()
    filtered = {}
    skipped = []

    for k, v in state.items():
        if k not in model_state:
            continue
        if model_state[k].shape != v.shape:
            skipped.append((k, tuple(v.shape), tuple(model_state[k].shape)))
            # cross-K loading: skip size-mismatched embedding layers
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"[Info] Loaded: {ckpt_path}")
    if skipped:
        for k, s1, s2 in skipped:
            print(f"[Skip] {k}: ckpt{s1} != model{s2}")
    if missing:
        print(f"[Info] Missing keys: {missing}")
    if unexpected:
        print(f"[Info] Unexpected keys: {unexpected}")
    return True


def load_weights_strict(model: torch.nn.Module, ckpt_path: Path | None) -> bool:
    """Load a checkpoint that must match the model exactly.

    DeepFP-CF has no K-dependent parameters (its step-size block only sees
    ``2*N`` inputs, and ``K`` appears solely in the dynamically shaped forward
    tensors), so a model trained at ``train_K`` loads into a ``test_K`` model
    bit-for-bit with no key/shape filtering.
    """
    if ckpt_path is None:
        print(f"[Warn] Checkpoint not found: {ckpt_path}")
        return False

    _, state = load_checkpoint(Path(ckpt_path).parent, [Path(ckpt_path).name])
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        print(f"[Error] Strict load failed for {ckpt_path}: {e}")
        return False
    print(f"[Info] Loaded (strict=True): {ckpt_path}")
    return True


# ============================================================
# read WMMSE from csv
# ============================================================
def read_wmmse_from_csv(csv_path: Path, test_K: int) -> float:
    """
    Try to read WMMSE value for a given K from comparison_metrics_all_K.csv.

    Supported common formats:
      1) columns like: K, WMMSE
      2) columns like: K, Matching+WMMSE / TopK+WMMSE / FixedS_WMMSE
      3) wide format with index/column variants
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"WMMSE csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cols = {c: str(c).strip() for c in df.columns}
    df = df.rename(columns=cols)

    k_candidates = ["K", "k", "num_users", "NumUsers"]
    k_col = next((c for c in k_candidates if c in df.columns), None)
    if k_col is None:
        raise ValueError(f"Cannot find K column in {csv_path}. Columns: {list(df.columns)}")

    row_df = df[df[k_col] == test_K]
    if len(row_df) == 0:
        raise ValueError(f"No row with K={test_K} found in {csv_path}")

    # Long format written by compare_wsr.py: K | Algorithm | Mean WSR | Time (s).
    # Pick JT-WMMSE explicitly -- "G-R-WMMSE" also contains "WMMSE", so a naive
    # fuzzy match would silently select the wrong solver.
    if "Algorithm" in df.columns and "Mean WSR" in df.columns:
        sub = row_df.copy()
        sub["_alg"] = sub["Algorithm"].astype(str).str.strip()
        for label in ("TopK Association + WMMSE", "Top-K Association + WMMSE",
                      "JT-WMMSE", "WMMSE"):
            m = sub[sub["_alg"] == label]
            if len(m) and pd.notna(m["Mean WSR"].iloc[0]):
                return float(m["Mean WSR"].iloc[0])
        fuzzy = sub[sub["_alg"].str.contains("wmmse", case=False, regex=False)]
        fuzzy = fuzzy[~fuzzy["_alg"].str.contains("g-r", case=False, regex=False)]
        if len(fuzzy) and pd.notna(fuzzy["Mean WSR"].iloc[0]):
            return float(fuzzy["Mean WSR"].iloc[0])
        raise ValueError(
            f"No JT-WMMSE row for K={test_K} in {csv_path}. "
            f"Algorithms: {sorted(sub['_alg'].unique())}"
        )

    row = row_df.iloc[0]

    wmmse_candidates = ["WMMSE", "Matching+WMMSE", "TopK+WMMSE", "Top-K+WMMSE",
                        "FixedS_WMMSE", "WMMSE_fixedS", "Matching + WMMSE",
                        "TopK + WMMSE", "Top-K + WMMSE"]
    for c in wmmse_candidates:
        if c in df.columns:
            val = row[c]
            if pd.notna(val):
                return float(val)

    fuzzy = [c for c in df.columns if "wmmse" in c.lower()]
    if len(fuzzy) == 1:
        return float(row[fuzzy[0]])
    if len(fuzzy) > 1:
        raise ValueError(
            f"Multiple WMMSE-like columns found in {csv_path}: {fuzzy}. "
            f"Please specify one manually."
        )
    raise ValueError(f"Cannot find WMMSE column in {csv_path}. Columns: {list(df.columns)}")


# ============================================================
# build models
# ============================================================
def load_ckpt_args(ckpt_path: Path | None) -> dict:
    """The checkpoint's own training args ({} for legacy bare state_dicts)."""
    if ckpt_path is None:
        return {}
    raw, _ = load_checkpoint(Path(ckpt_path).parent, [Path(ckpt_path).name])
    return extract_args(raw, Path(ckpt_path).parent)


def build_sparse(cf, ckpt_args, device):
    """Rebuild from the checkpoint's args, not the CLI defaults.

    The CLI ``--du_*`` knobs predate the Phase-1 upgrade; rebuilding a legacy
    structure and loading an upgraded checkpoint with strict=False silently
    drops every u_nets/w_nets/v_nets/v_sub_nets tensor, so the evaluation
    would score a half-random model. Legacy checkpoints still rebuild
    bit-exactly because every upgrade key defaults off in the factory.
    """
    return _build_sparse_ckpt(cf, dict(ckpt_args or {}), device)


def build_deepfp_cf(cf, ckpt_args, device):
    """Rebuild DeepFP-CF from the checkpoint's own args (cf_layers/cf_hidden/...).

    The checkpoint records ``cf_layers=8``, ``cf_hidden=64``,
    ``cf_init_mode='mrt'``; the factory is the same one used by the compare
    harness (``load_deepfp_cf``), so the evaluation matches ``head_deepfp_cf``.
    """
    return _build_deepfp_cf_ckpt(cf, dict(ckpt_args or {}), device)


# ============================================================
# evaluate sparse unfolding model
# ============================================================
@torch.no_grad()
def eval_sparse(model, cf, H: torch.Tensor, S: torch.Tensor, batch_size: int) -> float:
    model.eval()
    outs = []
    for i in range(0, H.size(0), batch_size):
        Hb = H[i:i + batch_size]
        Sb = S[i:i + batch_size].to(device=Hb.device, dtype=Hb.real.dtype)
        alpha = compute_user_weights(Hb)

        V = model(Hb, Sb, return_aux=False, user_weights=alpha, cand_mask=None)

        V = _per_ap_leq_norm_B(_mask_by_S_B(V, Sb), cf.P_max)  # align with training eval
        outs.append(cal_weighted_sum_rate(cf, Hb, V, Sb, alpha=alpha, noise_power=1.0).sum(dim=1))
    return torch.cat(outs).mean().item()


# ============================================================
# eval DeepFP-CF (same convention as cf_mimo.evaluation.heads.head_deepfp_cf)
# ============================================================
@torch.no_grad()
def eval_deepfp_cf(model, cf, H: torch.Tensor, S: torch.Tensor, batch_size: int) -> float:
    model.eval()
    outs = []
    for i in range(0, H.size(0), batch_size):
        Hb = H[i:i + batch_size]
        Sb = S[i:i + batch_size].to(device=Hb.device, dtype=Hb.real.dtype)
        alpha = compute_user_weights(Hb)

        # head_deepfp_cf: model(H_scaled, S, P_max=..., user_weights=wB)
        V = model(Hb, Sb, P_max=cf.P_max, user_weights=alpha)

        V = _per_ap_leq_norm_B(_mask_by_S_B(V, Sb), float(cf.P_max))
        outs.append(cal_weighted_sum_rate(cf, Hb, V, Sb, alpha=alpha, noise_power=1.0).sum(dim=1))
    return torch.cat(outs).mean().item()


# ============================================================
# main
# ============================================================
def main():
    p = argparse.ArgumentParser(
        description="Cross-K generalization test: load models trained at train_K, test on K_list. "
                    "WMMSE (100 and 5 iters) is read from the comparison CSVs."
    )

    p.add_argument("--train_K", type=int, default=50)
    p.add_argument("--K_list", type=int, nargs="+", default=[10, 20, 30, 40, 50])

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--P_max", type=float, default=0.2)
    p.add_argument("--AP_limit", type=int, default=8)
    p.add_argument("--UE_limit", type=int, default=4)
    p.add_argument("--area_size", type=float, default=650.0)
    p.add_argument("--min_ap_distance", type=float, default=20.0)

    p.add_argument("--use_hotspot", action="store_true")
    p.add_argument("--num_hotspots", type=int, default=3)
    p.add_argument("--hotspot_radius", type=float, default=50.0)
    p.add_argument("--hotspot_ratio", type=float, default=0.8)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_maps", type=int, default=100)
    p.add_argument("--fades_per_map", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--torch_threads", type=int, default=1)

    p.add_argument(
        "--wmmse100_csv",
        type=str,
        default=str(project_root / "compare" / "results" / "baseline_v3" / "comparison_metrics_all_K.csv"),
        help="Main-comparison CSV whose 'TopK Association + WMMSE' row is the 100-iteration "
             "JT-WMMSE reference.",
    )
    p.add_argument(
        "--wmmse5_csv",
        type=str,
        default=str(project_root / "compare" / "results" / "wmmse_at5_detailed"
                    / "comparison_metrics_wmmse5_allK.csv"),
        help="CSV holding the 5-iteration JT-WMMSE operating point.",
    )
    p.add_argument(
        "--save_path",
        type=str,
        default=str(project_root / "compare" / "results" / "diff_user_compare_crossK.csv"),
    )

    p.add_argument("--root_sparse_unfolding", "--root_dugnn", dest="root_sparse_unfolding", type=str, default=str(project_root / "runs" / "as_dugnn_v2"))
    p.add_argument("--run_sparse_unfolding", "--run_dugnn", dest="run_sparse_unfolding", type=int, default=0)
    p.add_argument("--root_deepfp_cf", type=str, default=str(project_root / "runs" / "deepfp_cf"))
    p.add_argument("--run_deepfp_cf", type=int, default=1)

    p.add_argument("--du_layers", type=int, default=4)
    p.add_argument("--du_u_agg", type=str, default="max")
    p.add_argument("--du_v_agg", type=str, default="max")
    p.add_argument("--du_u_hidden_edge", type=int, default=128)
    p.add_argument("--du_u_hidden_user", type=int, default=128)
    p.add_argument("--du_v_hidden_edge", type=int, default=128)
    p.add_argument("--du_v_hidden_node", type=int, default=128)
    p.add_argument("--du_graph_C_h_mul", type=int, default=3)
    p.add_argument("--du_graph_C_eff_mul", type=int, default=3)
    p.add_argument("--du_graph_refresh_every", type=int, default=1)
    p.add_argument("--du_graph_s_thr", type=float, default=0.01)

    args = p.parse_args()
    set_seed(args.seed)
    setup_thread_limits(args.torch_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    ckpt_scenario = f"M{args.M}_K{args.train_K}"
    wmmse100_csv_path = Path(args.wmmse100_csv)
    wmmse5_csv_path = Path(args.wmmse5_csv)

    for test_K in args.K_list:
        print(f"\n=== Evaluating test K={test_K} using checkpoint trained at K={args.train_K} ===")

        eval_cfg = EvalConfig(
            M=args.M, N=args.N, K_list=[test_K], AP_limit=args.AP_limit, UE_limit=args.UE_limit,
            P_max=args.P_max, area_size=args.area_size, min_ap_distance=args.min_ap_distance,
            seed=args.seed, use_hotspot=args.use_hotspot, num_hotspots=args.num_hotspots,
            hotspot_radius=args.hotspot_radius, hotspot_ratio=args.hotspot_ratio,
            num_maps=args.num_maps, test_size=args.fades_per_map,
        )
        cf, H_unscaled, S = build_multi_map_test_set(eval_cfg, test_K)

        noise_power = float(build_cfg(args, test_K).noise_power)
        scale_factor = 1.0 / math.sqrt(noise_power)

        H = (H_unscaled.to(device) * scale_factor).to(torch.complex64)
        S = S.to(device)

        du_ckpt = find_ckpt(Path(args.root_sparse_unfolding), args.run_sparse_unfolding, ckpt_scenario,
                            ["best.pt", "best.pth", "final.pt", "final.pth"])
        deepfp_ckpt = find_ckpt(Path(args.root_deepfp_cf), args.run_deepfp_cf, ckpt_scenario,
                                ["best.pt", "best.pth", "final.pt", "final.pth"])

        sparse_model = build_sparse(cf, load_ckpt_args(du_ckpt), device)
        deepfp_cf = build_deepfp_cf(cf, load_ckpt_args(deepfp_ckpt), device)

        ok_as = load_weights(sparse_model, du_ckpt, device)
        # DeepFP-CF has no K-dependent parameter shapes -> strict load is valid
        # for every test_K even though the checkpoint was trained at K=50.
        ok_deepfp = load_weights_strict(deepfp_cf, deepfp_ckpt)

        row = {"train_K": int(args.train_K), "test_K": int(test_K)}

        try:
            row["WMMSE_100"] = read_wmmse_from_csv(wmmse100_csv_path, int(test_K))
        except Exception as e:
            print(f"[Warn] Failed to read WMMSE_100 for K={test_K} from {wmmse100_csv_path}: {e}")
            row["WMMSE_100"] = float("nan")

        try:
            row["WMMSE"] = read_wmmse_from_csv(wmmse5_csv_path, int(test_K))
        except Exception as e:
            print(f"[Warn] Failed to read WMMSE (5 iters) for K={test_K} from {wmmse5_csv_path}: {e}")
            row["WMMSE"] = float("nan")

        row["DEEPFP_CF"] = (
            eval_deepfp_cf(deepfp_cf, cf, H, S, args.batch_size) if ok_deepfp else float("nan")
        )
        row["ADAPTIVE_UNFOLDING"] = eval_sparse(sparse_model, cf, H, S, args.batch_size) if ok_as else float("nan")

        print(row)
        rows.append(row)

    df = pd.DataFrame(rows)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)

    print("\nSaved to:", save_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()