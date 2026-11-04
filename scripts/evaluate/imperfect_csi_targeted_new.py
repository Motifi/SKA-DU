# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import argparse
import csv
import math
from pathlib import Path

# ---- thread limits before numpy/torch import ----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_interop_threads(1)
torch.set_num_threads(1)

from cf_mimo.paths import PROJECT_ROOT as project_root

from cf_mimo.physics import NetWorkConfig
from cf_mimo.physics import cal_weighted_sum_rate, _mask_by_S_B, _per_ap_leq_norm_B
from cf_mimo.baselines import rzf_beamforming_fixedS

from cf_mimo.training import build_user_weights_from_scaled_H

from cf_mimo.evaluation import (
    set_seed,
    setup_thread_limits,
    _prepare_weights as compute_user_weights,
    build_topk_association_batch as build_topk_batch,
    resolve_run_dir,
    load_checkpoint,
    build_multi_map_test_set,
    EvalConfig,
    build_sparse_unfolding as _build_sparse_ckpt,
    build_deepfp_cf as _build_deepfp_cf_ckpt,
    extract_args,
)


def find_ckpt(run_root: Path, run_id: int, scenario: str, names) -> Path | None:
    run_dir = resolve_run_dir(run_root, run_id, "", "run")
    if run_dir is None:
        return None
    scen_dir = run_dir / scenario
    if not scen_dir.exists():
        return None
    for n in names:
        p = scen_dir / n
        if p.exists():
            return p
    return None


def load_weights(model: torch.nn.Module, ckpt_path: Path | None, device: torch.device) -> bool:
    if ckpt_path is None or not Path(ckpt_path).exists():
        print(f"[Warn] Checkpoint not found: {ckpt_path}")
        return False
    try:
        _, sd = load_checkpoint(Path(ckpt_path).parent, [Path(ckpt_path).name])
        ms = model.state_dict()
        filtered = {k: v for k, v in sd.items() if k in ms and ms[k].shape == v.shape}
        skipped = [k for k, v in sd.items() if k in ms and ms[k].shape != v.shape]
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        print(f"[Info] Loaded: {ckpt_path} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
        if skipped:
            print(f"[Warn] shape-skipped: {skipped}")
        return True
    except Exception as e:
        print(f"[Error] Failed to load {ckpt_path}: {e}")
        return False


def load_ckpt_args(ckpt_path: Path | None) -> dict:
    if ckpt_path is None:
        return {}
    raw, _ = load_checkpoint(Path(ckpt_path).parent, [Path(ckpt_path).name])
    return extract_args(raw, Path(ckpt_path).parent)


def build_sparse(cf, ckpt_args, device):
    return _build_sparse_ckpt(cf, dict(ckpt_args or {}), device)


def build_deepfp_cf(cf, ckpt_args, device):
    return _build_deepfp_cf_ckpt(cf, dict(ckpt_args or {}), device)


def build_cfg(args, seed=None):
    return NetWorkConfig(
        M=int(args.M), N=int(args.N), K=int(args.K),
        P_max=float(args.P_max), AP_limit=int(args.AP_limit), UE_limit=int(args.UE_limit),
        area_size=float(args.area_size), min_ap_distance=float(args.min_ap_distance),
        seed=int(args.seed if seed is None else seed),
        use_hotspot=bool(args.use_hotspot),
        num_hotspots=int(args.num_hotspots),
        hotspot_radius=float(args.hotspot_radius),
        hotspot_ratio=float(args.hotspot_ratio),
    )


@torch.no_grad()
def run_rzf_imperfect(cf, H_est, H_true, S_est, batch_size) -> np.ndarray:
    """Design beamforming using H_est and S_est, evaluate on H_true."""
    out = []
    for i in range(0, H_true.size(0), batch_size):
        Hb_est = H_est[i:i + batch_size]
        Hb_true = H_true[i:i + batch_size]
        Sb = S_est[i:i + batch_size]

        V_list = []
        for b in range(Hb_true.size(0)):
            Vb = rzf_beamforming_fixedS(
                H=Hb_est[b].to(torch.complex128),
                S=Sb[b].to(torch.float32),
                P_max=float(cf.P_max),
                noise=1.0,
                rzf_factor=1.0,
                min_beta_scale=1e-8,
            )
            V_list.append(Vb)
        V = torch.stack(V_list, dim=0).to(H_true.device).to(torch.complex64)
        eval_w = compute_user_weights(Hb_true)
        out.append(cal_weighted_sum_rate(cf, Hb_true, V, Sb, alpha=eval_w, noise_power=1.0).sum(dim=1).detach().cpu())
    return torch.cat(out, dim=0).numpy()


@torch.no_grad()
def run_rzf_perfect(cf, H_true, S_true, batch_size) -> np.ndarray:
    """Perfect-CSI RZF reference: design using H_true, evaluate on H_true."""
    return run_rzf_imperfect(cf=cf, H_est=H_true, H_true=H_true, S_est=S_true, batch_size=batch_size)


def apply_targeted_complete_csi_drop(H_true, drop_ratio) -> torch.Tensor:
    """
    丢失“最弱百分比的完整CSI”：
    对每个 sample，在全部 CSI 系数中，按 |H| 从小到大排序，
    将最弱的 drop_ratio 比例直接置零。
    """
    if drop_ratio <= 0.0:
        return H_true.clone()
    if drop_ratio >= 1.0:
        return torch.zeros_like(H_true)

    B = H_true.size(0)
    flat_abs = H_true.abs().reshape(B, -1)
    D = flat_abs.size(1)

    k_drop = int(round(D * float(drop_ratio)))
    k_drop = max(0, min(D, k_drop))

    if k_drop == 0:
        return H_true.clone()
    if k_drop == D:
        return torch.zeros_like(H_true)

    smallest_idx = torch.topk(flat_abs, k=k_drop, dim=1, largest=False).indices
    keep_mask = torch.ones_like(flat_abs, dtype=torch.bool)
    keep_mask.scatter_(1, smallest_idx, False)
    keep_mask = keep_mask.view_as(H_true)

    H_est = H_true.clone()
    H_est[~keep_mask] = 0.0
    return H_est


def evaluate_one_error(args, cf, H_raw, sparse_model, deepfp, ok_as, ok_fp, csi_error, rzf_perfect_all):
    drop_ratio = max(0.0, min(1.0, csi_error))
    print(f"\n[Info] weakest_complete_csi_drop={drop_ratio:.3f}")

    H_true = H_raw
    H_est = apply_targeted_complete_csi_drop(H_true, drop_ratio)
    S_est = build_topk_batch(H_est, cf).to(H_true.device)

    wsrs_du = []
    wsrs_fp = []

    with torch.no_grad():
        for i in range(0, H_true.size(0), args.batch_size):
            Hb_est = H_est[i:i + args.batch_size]
            Hb_true = H_true[i:i + args.batch_size]
            Sb = S_est[i:i + args.batch_size]
            eval_w = compute_user_weights(Hb_true)

            if ok_as:
                opt_w_du = compute_user_weights(Hb_est)
                V_du = sparse_model(Hb_est, Sb, user_weights=opt_w_du, return_aux=False)
                V_du = _per_ap_leq_norm_B(_mask_by_S_B(V_du, Sb), cf.P_max)
                wsrs_du.append(cal_weighted_sum_rate(cf, Hb_true, V_du, Sb, alpha=eval_w, noise_power=1.0).sum(dim=1).detach())

            if ok_fp:
                # DeepFP-CF designs from the corrupted CSI: its own user weights
                # are rebuilt from the corrupted scaled channel, then the true
                # channel is used only for the WSR evaluation.
                fp_w = build_user_weights_from_scaled_H(Hb_est)
                V_fp = deepfp(Hb_est, Sb, P_max=cf.P_max, user_weights=fp_w)
                V_fp = _per_ap_leq_norm_B(_mask_by_S_B(V_fp, Sb), cf.P_max)
                wsrs_fp.append(cal_weighted_sum_rate(cf, Hb_true, V_fp, Sb, alpha=eval_w, noise_power=1.0).sum(dim=1).detach())

    wsrs_du = torch.cat(wsrs_du).detach().cpu().numpy() if ok_as else np.full(H_true.size(0), np.nan)
    wsrs_fp = torch.cat(wsrs_fp).detach().cpu().numpy() if ok_fp else np.full(H_true.size(0), np.nan)

    wsrs_rzf = run_rzf_imperfect(cf=cf, H_est=H_est, H_true=H_true, S_est=S_est, batch_size=args.batch_size)

    return {
        "weakest_complete_drop_ratio": float(drop_ratio),
        "RZF_mean": float(np.nanmean(wsrs_rzf)),
        "DEEPFP_CF_mean": float(np.nanmean(wsrs_fp)),
        "ADAPTIVE_UNFOLDING_mean": float(np.nanmean(wsrs_du)),
        "RZF_perfectCSI_mean": float(np.nanmean(rzf_perfect_all)),
        "RZF_all": wsrs_rzf,
        "DEEPFP_CF_all": wsrs_fp,
        "ADAPTIVE_UNFOLDING_all": wsrs_du,
        "RZF_perfectCSI_all": rzf_perfect_all,
    }


def main():
    p = argparse.ArgumentParser(
        description="Targeted complete-CSI drop comparison: drop the weakest percentage of full CSI, keeping the same scenario/algorithm setup as imperfect_csi_random_new.py."
    )

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--K", type=int, default=30)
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
        "--csi_error_list",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )
    p.add_argument("--save_csv", type=str,
                   default=str(project_root / "compare" / "results" / "imperfect_csi_targeted_sweep.csv"))
    p.add_argument("--save_detail_dir", type=str,
                   default=str(project_root / "compare" / "results" / "imperfect_csi_targeted_details"))

    p.add_argument("--root_sparse_unfolding", "--root_dugnn", dest="root_sparse_unfolding", type=str, default=str(project_root / "runs" / "as_dugnn_v2"))
    p.add_argument("--run_sparse_unfolding", "--run_dugnn", dest="run_sparse_unfolding", type=int, default=0)

    p.add_argument("--root_deepfp_cf", type=str, default=str(project_root / "runs" / "deepfp_cf"))
    p.add_argument("--run_deepfp_cf", type=int, default=1,
                   help="run index of the DeepFP-CF checkpoint (run_1 is the paper's).")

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

    eval_cfg = EvalConfig(
        M=args.M, N=args.N, K_list=[args.K], AP_limit=args.AP_limit, UE_limit=args.UE_limit,
        P_max=args.P_max, area_size=args.area_size, min_ap_distance=args.min_ap_distance,
        seed=args.seed, use_hotspot=args.use_hotspot, num_hotspots=args.num_hotspots,
        hotspot_radius=args.hotspot_radius, hotspot_ratio=args.hotspot_ratio,
        num_maps=args.num_maps, test_size=args.fades_per_map,
    )
    cf, H_unscaled, _ = build_multi_map_test_set(eval_cfg, args.K)
    scenario = f"M{args.M}_K{args.K}"

    noise_power = float(build_cfg(args).noise_power)
    scale_factor = 1.0 / math.sqrt(noise_power)
    H_raw = (H_unscaled.to(device) * scale_factor).to(torch.complex64)

    du_ckpt = find_ckpt(
        Path(args.root_sparse_unfolding), args.run_sparse_unfolding, scenario,
        ["best.pt", "best.pth", "final.pt", "final.pth"],
    )
    sparse_model = build_sparse(cf, load_ckpt_args(du_ckpt), device)

    fp_ckpt = find_ckpt(
        Path(args.root_deepfp_cf), args.run_deepfp_cf, scenario,
        ["best.pt", "best.pth", "final.pt", "final.pth"],
    )
    deepfp = build_deepfp_cf(cf, load_ckpt_args(fp_ckpt), device)

    ok_as = load_weights(sparse_model, du_ckpt, device)
    ok_fp = load_weights(deepfp, fp_ckpt, device)
    S_true = build_topk_batch(H_raw, cf).to(H_raw.device)

    rzf_perfect_all = run_rzf_perfect(cf=cf, H_true=H_raw, S_true=S_true, batch_size=args.batch_size)

    save_detail_dir = Path(args.save_detail_dir)
    save_detail_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for csi_error in args.csi_error_list:
        result = evaluate_one_error(
            args, cf, H_raw, sparse_model, deepfp,
            ok_as, ok_fp, float(csi_error), rzf_perfect_all,
        )

        print("Mean WSR under targeted complete-CSI drop")
        print(f"RZF              | {result['RZF_mean']:.4f}")
        print(f"DeepFP-CF        | {result['DEEPFP_CF_mean']:.4f}")
        print(f"Sparse unfolding | {result['ADAPTIVE_UNFOLDING_mean']:.4f}")
        print(f"RZF (perfect CSI)| {result['RZF_perfectCSI_mean']:.4f}")

        summary_rows.append([
            result["weakest_complete_drop_ratio"],
            result["RZF_mean"],
            result["DEEPFP_CF_mean"],
            result["ADAPTIVE_UNFOLDING_mean"],
            result["RZF_perfectCSI_mean"],
        ])

        detail_csv = save_detail_dir / f"targeted_complete_drop_{result['weakest_complete_drop_ratio']:.2f}.csv"
        with open(detail_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "weakest_complete_drop_ratio", "RZF", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "RZF_perfectCSI"])
            n = len(result["RZF_all"])
            for idx in range(n):
                w.writerow([
                    idx, result["weakest_complete_drop_ratio"],
                    result["RZF_all"][idx], result["DEEPFP_CF_all"][idx],
                    result["ADAPTIVE_UNFOLDING_all"][idx],
                    result["RZF_perfectCSI_all"][idx],
                ])
        print(f"[Info] saved detail to: {detail_csv}")

    save_csv = Path(args.save_csv)
    save_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(save_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["weakest_complete_drop_ratio", "RZF", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "RZF_perfectCSI"])
        w.writerows(summary_rows)

    print("[Info] perfect-CSI RZF is used as the reference baseline in this script.")
    print(f"[Info] summary saved to: {save_csv}")


if __name__ == "__main__":
    main()