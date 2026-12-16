# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import argparse
import math
from multiprocessing import get_context, cpu_count
from pathlib import Path

# single-threaded worker setup
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

torch.set_num_interop_threads(1)
torch.set_num_threads(1)

from cf_mimo.paths import PROJECT_ROOT as project_root

from cf_mimo.physics import gen_model, NetWorkConfig
from cf_mimo.physics import gen_channel, cal_weighted_sum_rate
from cf_mimo.solvers import grwmmse_solver_fixedS

from cf_mimo.evaluation import (
    set_seed,
    _prepare_weights as compute_user_weights,
    build_topk_association_batch as build_topk_batch,
    resolve_run_dir,
    load_checkpoint,
    build_sparse_unfolding as _build_sparse_ckpt,
    build_deepfp_cf as _build_deepfp_cf_ckpt,
    extract_args,
    apply_los_adjustment,
    apply_rayleigh_variance,
    apply_rician_transition,
    convert_to_percent,
    get_steering_vector_los,
)

# Feasibility projection (same as the training/comparison side).
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B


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


def find_ckpt(run_root: Path, run_id: int, scenario: str, names: list) -> Path | None:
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


def build_cfg(args, seed: int | None = None):
    return NetWorkConfig(
        M=int(args.M),
        N=int(args.N),
        K=int(args.K),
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


def build_sparse(cf, ckpt_args, device):
    """Rebuild from the checkpoint's own args so upgraded checkpoints
    (untied layers / subproblem head) are reconstructed exactly."""
    return _build_sparse_ckpt(cf, dict(ckpt_args or {}), device)


def build_deepfp_cf(cf, ckpt_args, device):
    return _build_deepfp_cf_ckpt(cf, dict(ckpt_args or {}), device)


def load_grwmmse_reference(raw_dir: str | Path, filename: str, x_col: str) -> dict[float, float]:
    """Read the G-R-WMMSE column of an earlier raw CSV for ``--skip_wmmse``.

    The channel transforms are deterministic given the seeded test set, so the
    archived G-R-WMMSE values are valid for the same x grid without re-running
    the solver (which is slow and deliberately available only in the non-skip
    path).
    """
    path = Path(raw_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"--skip_wmmse needs the previous G-R-WMMSE results, missing: {path}"
        )
    df = pd.read_csv(path)
    missing = [c for c in (x_col, "G_R_WMMSE") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}; got {df.columns.tolist()}")
    return {
        round(float(x), 6): float(y)
        for x, y in zip(df[x_col], df["G_R_WMMSE"])
    }


def reuse_grwmmse(reuse_map: dict[float, float], x_value) -> float:
    key = round(float(x_value), 6)
    if key not in reuse_map:
        raise KeyError(
            f"--skip_wmmse: no archived G-R-WMMSE value at x={x_value!r} "
            f"(available: {sorted(reuse_map)[:5]} ...)"
        )
    return reuse_map[key]


def _init_worker(num_threads: int):
    import os, torch
    torch.set_num_threads(max(1, int(num_threads)))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    os.environ["OMP_NUM_THREADS"] = str(max(1, int(num_threads)))


def _worker_wmmse_fixed_S(args):
    cf, H, S, alpha, max_iter = args
    from cf_mimo.physics import cal_weighted_sum_rate

    # G-R-WMMSE (drop-in replacement for the previously missing
    # wmmse_solver_gr_equiv); single solve, returns V directly.
    # mode="parallel" is the Jacobi G-R-WMMSE baseline used in the main
    # comparison (cf_mimo/evaluation/pools.py); the solver default is
    # "sequential", i.e. Gauss-Seidel JT-WMMSE, which is NOT the baseline.
    V_s = grwmmse_solver_fixedS(
        H, S,
        P_max=float(cf.P_max),
        noise=1.0,
        max_iter=int(max_iter),
        user_weights=alpha.to(torch.float64),
        V_init=None,
        mode="parallel",
        return_trace=False,
    )

    H_b = H.unsqueeze(0)
    V_b = V_s.unsqueeze(0)
    S_b = S.unsqueeze(0)
    alpha_b = alpha.unsqueeze(0).to(torch.float64)

    rates = cal_weighted_sum_rate(cf, H_b, V_b, S_b, alpha=alpha_b, noise_power=1.0)
    return float(rates.sum().item())


def run_wmmse_fixed_s(cf, H: torch.Tensor, S: torch.Tensor, max_iter: int, workers: int, torch_threads: int) -> float:
    alpha_all = compute_user_weights(H).detach().cpu()

    tasks = [
        (
            cf,
            H[b].detach().cpu().contiguous(),
            S[b].detach().cpu().contiguous(),
            alpha_all[b].detach().cpu().contiguous(),
            int(max_iter),
        )
        for b in range(H.size(0))
    ]

    ctx = get_context("spawn")
    with ctx.Pool(
        processes=max(1, min(int(workers), cpu_count() or 1)),
        initializer=_init_worker,
        initargs=(int(torch_threads),),
    ) as pool:
        wsrs = pool.map(_worker_wmmse_fixed_S, tasks)

    return float(np.nanmean(np.asarray(wsrs, dtype=np.float64)))


@torch.no_grad()
def eval_sparse(model, cf, H: torch.Tensor, S: torch.Tensor, batch_size: int) -> float:
    outs = []
    model.eval()
    for i in range(0, H.size(0), batch_size):
        Hb = H[i:i + batch_size]
        Sb = S[i:i + batch_size].to(device=Hb.device, dtype=Hb.real.dtype)
        weights = compute_user_weights(Hb)
        V = model(Hb, Sb, user_weights=weights, return_aux=False)
        V = _per_ap_leq_norm_B(_mask_by_S_B(V, Sb), cf.P_max)  # align with training eval
        outs.append(
            cal_weighted_sum_rate(cf, Hb, V, Sb, alpha=weights, noise_power=1.0).sum(dim=1)
        )
    return torch.cat(outs).mean().item()


@torch.no_grad()
def eval_deepfp_cf(model, cf, H: torch.Tensor, S: torch.Tensor, batch_size: int) -> float:
    outs = []
    model.eval()
    for i in range(0, H.size(0), batch_size):
        Hb = H[i:i + batch_size]
        Sb = S[i:i + batch_size].to(device=Hb.device, dtype=Hb.real.dtype)
        weights = compute_user_weights(Hb)
        V = model(Hb, Sb, P_max=cf.P_max, user_weights=weights)
        V = _per_ap_leq_norm_B(_mask_by_S_B(V, Sb), cf.P_max)
        outs.append(
            cal_weighted_sum_rate(cf, Hb, V, Sb, alpha=weights, noise_power=1.0).sum(dim=1)
        )
    return torch.cat(outs).mean().item()


def evaluate_models(cf, H_unscaled_curr, S_unscaled_ref, args, sparse_model, deepfp,
                    ok_as, ok_fp, device, x_value=None, reuse_map=None,
                    run_as=True, run_fp=True, run_gr=True):
    noise_power = float(build_cfg(args).noise_power)
    scale_factor = 1.0 / math.sqrt(noise_power)

    # shift 作用在同一批 nominal channels，固定使用 nominal 下的 S_ref
    S_curr = S_unscaled_ref.to(device=device, dtype=torch.float32)
    H_curr = (H_unscaled_curr.to(device) * scale_factor).to(torch.complex64)

    if not run_gr:
        # Learned-only run: no G-R-WMMSE column and, crucially, no solver call.
        grwmmse = float("nan")
    elif args.skip_wmmse:
        grwmmse = reuse_grwmmse(reuse_map, x_value)
    else:
        grwmmse = run_wmmse_fixed_s(
            cf, H_curr, S_curr, args.wmmse_max_iter, args.workers, args.torch_threads
        )

    res = {
        "G_R_WMMSE": grwmmse,
        "DEEPFP_CF": eval_deepfp_cf(deepfp, cf, H_curr, S_curr, args.batch_size) if (ok_fp and run_fp) else np.nan,
        "ADAPTIVE_UNFOLDING": eval_sparse(sparse_model, cf, H_curr, S_curr, args.batch_size) if (ok_as and run_as) else np.nan,
    }
    return res


def main():
    p = argparse.ArgumentParser(
        description="Channel generalization test under a fixed nominal G-R-WMMSE baseline, aligned with paper-style protocol."
    )

    p.add_argument("--M", type=int, default=50)
    p.add_argument("--K", type=int, default=50)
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
    p.add_argument("--test_size", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--torch_threads", type=int, default=1)
    p.add_argument("--wmmse_max_iter", type=int, default=100,
                   help="G-R-WMMSE iterations; 100 matches the main comparison's "
                        "G-R-WMMSE (100 iters) setting.")
    p.add_argument(
        "--skip_wmmse",
        action="store_true",
        help="Reuse the G-R-WMMSE column of the existing raw CSVs in --reuse_raw_dir "
             "instead of spawning the solver pool (no grwmmse_solver_fixedS call).",
    )
    p.add_argument(
        "--reuse_raw_dir",
        type=str,
        default=str(project_root / "compare" / "results" / "baseline_v3"),
        help="directory holding the general_{rayleigh,rician,los}_new_raw.csv files "
             "whose G_R_WMMSE column is reused with --skip_wmmse",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=str(project_root / "compare" / "results"),
        help="where the general_{rayleigh,rician,los}_new[_raw].csv files go",
    )
    p.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="alias for --out_dir (compare-style spelling); wins when given",
    )
    p.add_argument(
        "--algorithms", nargs="+", default=None,
        choices=["topk_sparse_unfolding", "topk_dugnn", "topk_deepfp_cf", "topk_grwmmse", "topk_wmmse"],
        help="Optional comparison-style filter. When given WITHOUT a solver key "
             "(topk_grwmmse/topk_wmmse), G-R-WMMSE is not computed at all: no "
             "solver is invoked, the G_R_WMMSE column is dropped and only the "
             "requested learned models are evaluated.",
    )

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

    if args.save_dir:
        args.out_dir = args.save_dir

    algo_filter = None if args.algorithms is None else set(args.algorithms)
    run_gr = (algo_filter is None) or bool(algo_filter & {"topk_grwmmse", "topk_wmmse"})
    run_fp = (algo_filter is None) or ("topk_deepfp_cf" in algo_filter)
    run_as = (algo_filter is None) or bool(algo_filter & {"topk_sparse_unfolding", "topk_dugnn"})
    learned_only = algo_filter is not None and not run_gr
    keep_algos = (["DEEPFP_CF", "ADAPTIVE_UNFOLDING"] if learned_only
                  else ["G_R_WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cf = gen_model(build_cfg(args))
    scenario = f"M{args.M}_K{args.K}"

    if args.skip_wmmse:
        print(f"[Info] --skip_wmmse: reusing the archived G-R-WMMSE column from "
              f"{args.reuse_raw_dir} (no worker pool, no solver call).")
    if learned_only:
        print("[Info] learned-only run: G-R-WMMSE is NOT evaluated and no solver "
              "is invoked; only the requested learned models are written.")

    du_ckpt = find_ckpt(
        Path(args.root_sparse_unfolding), args.run_sparse_unfolding, scenario,
        ["best.pt", "best.pth", "final.pt", "final.pth"],
    )
    sparse_model = build_sparse(cf, load_ckpt_args(du_ckpt), device)
    ok_as = load_weights(sparse_model, du_ckpt, device)

    fp_ckpt = find_ckpt(
        Path(args.root_deepfp_cf), args.run_deepfp_cf, scenario,
        ["best.pt", "best.pth", "final.pt", "final.pth"],
    )
    deepfp = build_deepfp_cf(cf, load_ckpt_args(fp_ckpt), device)
    ok_fp = load_weights(deepfp, fp_ckpt, device)

    # 1) 先固定 nominal test channels
    set_seed(args.seed + 10_000)
    H_base_unscaled = torch.stack([gen_channel(cf) for _ in range(int(args.test_size))]).to(torch.complex64)

    # 2) 固定 nominal association，后续所有 shift 共用
    S_ref = build_topk_batch(H_base_unscaled, cf)

    # 3) Rayleigh variance
    reuse_rayleigh = (
        load_grwmmse_reference(args.reuse_raw_dir, "general_rayleigh_new_raw.csv", "Scale")
        if args.skip_wmmse else None
    )
    rows_rayleigh_raw = []
    for s in np.arange(0.5, 10.0, 0.5).tolist():
        print(f"[Rayleigh] variance scale = {s}")
        H_curr = apply_rayleigh_variance(H_base_unscaled, s)
        r = evaluate_models(cf, H_curr, S_ref, args, sparse_model, deepfp,
                            ok_as, ok_fp, device, x_value=s, reuse_map=reuse_rayleigh,
                            run_as=run_as, run_fp=run_fp, run_gr=run_gr)
        r["Scale"] = s
        rows_rayleigh_raw.append(r)
    df_rayleigh_raw = pd.DataFrame(rows_rayleigh_raw)[keep_algos + ["Scale"]]
    if not learned_only:
        df_rayleigh_pct = convert_to_percent(df_rayleigh_raw, "Scale", ref_x=1.0)

    # 4) Rician transition
    reuse_rician = (
        load_grwmmse_reference(args.reuse_raw_dir, "general_rician_new_raw.csv", "K_Factor")
        if args.skip_wmmse else None
    )
    rows_rician_raw = []
    for k in np.arange(0.5, 10.0, 0.5).tolist():
        print(f"[Rician] K = {k}")
        H_curr = apply_rician_transition(H_base_unscaled, k, N=args.N)
        r = evaluate_models(cf, H_curr, S_ref, args, sparse_model, deepfp,
                            ok_as, ok_fp, device, x_value=k, reuse_map=reuse_rician,
                            run_as=run_as, run_fp=run_fp, run_gr=run_gr)
        r["K_Factor"] = k
        rows_rician_raw.append(r)
    df_rician_raw = pd.DataFrame(rows_rician_raw)[keep_algos + ["K_Factor"]]
    if not learned_only:
        df_rician_pct = convert_to_percent(df_rician_raw, "K_Factor", ref_x=1.0)

    # 5) LOS adjustment
    reuse_los = (
        load_grwmmse_reference(args.reuse_raw_dir, "general_los_new_raw.csv", "Strength")
        if args.skip_wmmse else None
    )
    rows_los_raw = []
    for st in np.arange(0.0, 4.5, 0.5).tolist():
        print(f"[LOS] strength = {st}")
        H_curr = apply_los_adjustment(H_base_unscaled, st, N=args.N)
        r = evaluate_models(cf, H_curr, S_ref, args, sparse_model, deepfp,
                            ok_as, ok_fp, device, x_value=st, reuse_map=reuse_los,
                            run_as=run_as, run_fp=run_fp, run_gr=run_gr)
        r["Strength"] = st
        rows_los_raw.append(r)
    df_los_raw = pd.DataFrame(rows_los_raw)[keep_algos + ["Strength"]]
    if not learned_only:
        df_los_pct = convert_to_percent(df_los_raw, "Strength", ref_x=0.0)

    # 保存 raw 和 percent 两套结果
    df_rayleigh_raw.to_csv(out_dir / "general_rayleigh_new_raw.csv", index=False)
    df_rician_raw.to_csv(out_dir / "general_rician_new_raw.csv", index=False)
    df_los_raw.to_csv(out_dir / "general_los_new_raw.csv", index=False)

    if learned_only:
        print("[Info] learned-only run: percentage CSVs need a G-R-WMMSE "
              "denominator, so they are not written.")
    else:
        df_rayleigh_pct.to_csv(out_dir / "general_rayleigh_new.csv", index=False)
        df_rician_pct.to_csv(out_dir / "general_rician_new.csv", index=False)
        df_los_pct.to_csv(out_dir / "general_los_new.csv", index=False)

    print("\n[Done] Saved generalization results to:", out_dir)


if __name__ == "__main__":
    main()
