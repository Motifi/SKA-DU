# -*- coding: utf-8 -*-
"""CPU single-thread latency for the K=30 WSR-vs-latency Pareto figure.

The protocol is copied from the phase-2 timing of
``scripts/evaluate/wmmse_iter_sweep_v2.py`` (the phase that produced the
``ms_per_sample_single`` column of ``wmmse_iter_sweep_v2_K30.csv``):

* CPU only, ``torch.set_num_threads(1)``, batch = 1;
* one untimed warm-up forward (sample 0), then each of the first
  ``--time_samples`` samples is timed individually with ``time.perf_counter``
  and the result is averaged over those samples (the sweep times the first
  ``time_samples = 20`` samples one by one in a single loop; doing one
  ``perf_counter`` per sample here only adds the (negligible) clock reads and
  lets us also report p50);
* the timed unit is the full inference pipeline used by the evaluation head,
  i.e. ``head_sparse_unfolding`` / ``head_deepfp_cf`` in ``cf_mimo.evaluation.heads``:
  model forward + ``_per_ap_leq_norm_B(_mask_by_S_B(V, S), P_max)``;
* the real user weights ``alpha`` (built from the scaled channel, mean-1 per
  sample) are passed to the model, as the spec requires.

A second, supplementary pass times the raw model forward only, so the cost of
the head's mask/projection is visible.

The standard test set is the one the sweep used: ``EvalConfig`` seed 42,
hotspot ON, 100 maps x 10 fades, K = 30.

The script also guards the main table: it re-runs both learned models through
``eval_all_metrics`` on the same test set and aborts (non-zero exit, no JSON)
if their mean WSR does not reproduce the ``baseline_v3`` / ``deepfp_cf_allK``
values.

Checkpoint note
---------------
``runs/as_dugnn/run_30`` (deleted in the 2026-11 cleanup) was the LEGACY
v1 sparse unfolding run: its own
``best_val_wsr`` is 111.78 and it evaluates to ~111.84 on this test set, so it
cannot be the source of the K=30 row (185.0817).  The ``baseline_v3`` row is
the v2 checkpoint under ``runs/as_dugnn_v2/run_1/M50_K30`` (trained 2026-10-31
with ``phys_uw`` / ``v_head_mode=subproblem``); its per-map WSR reproduces
``baseline_v3/detailed_wsr_per_sample_allK.csv`` exactly.  That directory is
therefore the default here, and the WSR gate enforces it.

Usage:
  .venv/Scripts/python.exe scripts/measure/profile_pareto_latency.py --K 30
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg  # noqa: E402

from cf_mimo.evaluation import (  # noqa: E402
    EvalConfig,
    _get_noise_power,
    _prepare_weights,
    build_topk_association_batch,
    eval_all_metrics,
    generate_test_set,
    load_checkpoint,
    load_deepfp_cf,
    load_sparse_unfolding,
    make_base_cfg,
    wsr_metric,
)
from cf_mimo.physics import (  # noqa: E402
    _mask_by_S_B,
    _per_ap_leq_norm_B,
    gen_model,
)

# Reference values the table is built from (never re-derived here).
EXPECTED_SPARSE_WSR = 185.0817203306853   # baseline_v3/comparison_metrics_all_K.csv, K=30
EXPECTED_DEEPFP_WSR = 176.862807472116      # deepfp_cf_allK/comparison_metrics_all_K.csv, K=30
WMMSE100_LATENCY_MS = 6811.377410008572

# run_30 is the legacy v1 sparse unfolding (111.84 on this test set); the baseline_v3
# K=30 row is the v2 checkpoint below -- see the module docstring.
DEFAULT_SPARSE_DIR = "runs/as_dugnn_v2/run_1/M50_K30"
DEFAULT_DEEPFP_DIR = "runs/deepfp_cf/run_1/M50_K30"


# ---------------------------------------------------------------------------
# Test set (identical to wmmse_iter_sweep_v2._collect)
# ---------------------------------------------------------------------------
def collect_samples(cfg: EvalConfig, K: int):
    H_list, S_list, w_list = [], [], []
    cf_net, real_noise = None, None
    for map_idx in range(cfg.num_maps):
        cf_net, H_set = generate_test_set(cfg, K, map_idx)
        if real_noise is None:
            real_noise = _get_noise_power(cf_net)
        wB = _prepare_weights(H_set * (1.0 / math.sqrt(real_noise)))
        S = build_topk_association_batch(H_set, cf_net)
        for j in range(H_set.size(0)):
            H_list.append(H_set[j].contiguous())
            S_list.append(S[j].contiguous())
            w_list.append(wB[j].contiguous())
    return cf_net, real_noise, H_list, S_list, w_list


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def summarise(xs) -> dict:
    xs = sorted(xs)
    n = len(xs)
    return {
        "n": n,
        "mean_ms": statistics.fmean(xs) * 1e3,
        "std_ms": (statistics.stdev(xs) * 1e3) if n > 1 else 0.0,
        "p50_ms": xs[n // 2] * 1e3,
        "p95_ms": xs[min(n - 1, int(round(0.95 * (n - 1))))] * 1e3,
        "min_ms": xs[0] * 1e3,
        "max_ms": xs[-1] * 1e3,
    }


def _model_forward(model, kind: str, H1, S1, w1, P_max: float):
    if kind == "sparse_unfolding":
        return model(H1, S=S1, user_weights=w1, return_aux=False)
    if kind == "deepfp_cf":
        return model(H1, S1, P_max=P_max, user_weights=w1)
    raise ValueError(kind)


def _head_postprocess(V, S1, P_max: float):
    """What ``head_sparse_unfolding`` / ``head_deepfp_cf`` do after the forward."""
    return _per_ap_leq_norm_B(_mask_by_S_B(V, S1), P_max)


def time_model(model, kind: str, H_list, S_list, w_list, scale: float,
               P_max: float, n: int, warmup: int):
    """One warm-up forward, then ``n`` individually timed samples on CPU/1 thread."""
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model = model.to(device).eval()

    def _prep(i):
        H1 = (H_list[i] * scale).unsqueeze(0).to(torch.complex64)
        S1 = S_list[i].unsqueeze(0).to(torch.float32)
        w1 = w_list[i].unsqueeze(0).to(torch.float32)
        return H1, S1, w1

    with torch.inference_mode():
        # --- pass A: full head pipeline (canonical number) -----------------
        H1, S1, w1 = _prep(0)
        _head_postprocess(_model_forward(model, kind, H1, S1, w1, P_max), S1, P_max)
        full = []
        for i in range(n):
            H1, S1, w1 = _prep(i)
            t0 = time.perf_counter()
            V = _model_forward(model, kind, H1, S1, w1, P_max)
            _head_postprocess(V, S1, P_max)
            full.append(time.perf_counter() - t0)

        # --- pass B: raw forward only (supplementary) ----------------------
        H1, S1, w1 = _prep(0)
        _model_forward(model, kind, H1, S1, w1, P_max)
        fwd = []
        for i in range(n):
            H1, S1, w1 = _prep(i)
            t0 = time.perf_counter()
            _model_forward(model, kind, H1, S1, w1, P_max)
            fwd.append(time.perf_counter() - t0)
    return summarise(full), summarise(fwd)


def peak_rss_mb():
    """Process peak working set (Windows) / ru_maxrss (POSIX), in MB."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        # Without an explicit restype the (pseudo-)handle is truncated to int.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb)
        return counters.PeakWorkingSetSize / (1024.0 ** 2) if ok else None
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Checkpoint parameter count
# ---------------------------------------------------------------------------
def param_count(run_dir: Path):
    raw, sd = load_checkpoint(run_dir)
    if sd is None:
        raise SystemExit(f"no checkpoint under {run_dir}")
    n_complex = sum(1 for v in sd.values() if torch.is_complex(v))
    # Convention: a complex tensor counts as 2 real parameters.
    n_real = sum(int(v.numel()) * (2 if torch.is_complex(v) else 1) for v in sd.values())
    return n_real, n_complex


# ---------------------------------------------------------------------------
# WSR gate: reproduce the source CSV values through the eval harness
# ---------------------------------------------------------------------------
WSR_LABELS = {
    "Sparse unfolding": "TopK Association + Sparse Unfolding",
    "DeepFP-CF": "TopK Association + DeepFP-CF",
}


def verify_wsr(cfg: EvalConfig, K: int, models: dict, expected: dict, device,
               tol: float):
    """One pass over the standard test set for both learned models."""
    for m in models.values():
        m.to(device).eval()
    eval_cfg = EvalConfig(**vars(cfg))
    eval_cfg.algorithms = ["topk_sparse_unfolding", "topk_deepfp_cf"]
    acc = {key: 0.0 for key in WSR_LABELS}
    for map_idx in range(eval_cfg.num_maps):
        cf_net, H_set = generate_test_set(eval_cfg, K, map_idx)
        det, _ = eval_all_metrics(
            cf_net, H_set, models, eval_cfg, device, None, wsr_metric)
        for key, label in WSR_LABELS.items():
            if label in det:
                acc[key] += float(det[label].mean().item())
    out = {}
    for key in WSR_LABELS:
        wsr = acc[key] / float(eval_cfg.num_maps)
        out[key] = {
            "recomputed": wsr,
            "expected": float(expected[key]),
            "abs_diff": abs(wsr - float(expected[key])),
            "tol": tol,
            "match": bool(abs(wsr - float(expected[key])) <= tol),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_maps", type=int, default=100)
    ap.add_argument("--test_size", type=int, default=10)
    ap.add_argument("--time_samples", type=int, default=20,
                    help="samples timed individually (sweep default: 20)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed warm-up forwards (sweep default: 1)")
    ap.add_argument("--sparse_dir", type=str, default=DEFAULT_SPARSE_DIR)
    ap.add_argument("--deepfp_dir", type=str, default=DEFAULT_DEEPFP_DIR)
    ap.add_argument("--verify_wsr", action=argparse.BooleanOptionalAction,
                    default=True, help="gate on the source-CSV WSR values")
    ap.add_argument("--verify_device", type=str, default="auto",
                    choices=["auto", "cpu", "cuda"])
    ap.add_argument("--expected_sparse_wsr", type=float,
                    default=EXPECTED_SPARSE_WSR)
    ap.add_argument("--expected_deepfp_wsr", type=float,
                    default=EXPECTED_DEEPFP_WSR)
    ap.add_argument("--wsr_tol", type=float, default=1e-3,
                    help="absolute tolerance for the WSR reproduction gate")
    ap.add_argument("--out", type=str, default=None,
                    help="optional JSON path for the measurements")
    args = ap.parse_args()

    cfg = EvalConfig(K_list=[args.K], seed=args.seed, use_hotspot=True,
                     num_maps=args.num_maps, test_size=args.test_size)
    print(f"[Pareto] K={args.K} test set = {cfg.num_maps}x{cfg.test_size} "
          f"(hotspot ON, seed {cfg.seed}); timing first {args.time_samples} "
          f"samples, warmup={args.warmup}, CPU 1 thread")

    cf_net, real_noise, H_list, S_list, w_list = collect_samples(cfg, args.K)
    scale = 1.0 / math.sqrt(real_noise)
    Btot = len(H_list)
    n = min(args.time_samples, Btot)
    print(f"[Pareto] collected {Btot} samples; timing {n}")

    base_cfg = make_base_cfg(cfg, args.K)
    cf_ref = gen_model(base_cfg)

    as_dir = resolve_run_arg(args.sparse_dir)
    fp_dir = resolve_run_arg(args.deepfp_dir)
    as_model = load_sparse_unfolding(as_dir, cf_ref, torch.device("cpu"))
    fp_model = load_deepfp_cf(fp_dir, cf_ref, torch.device("cpu"))
    if as_model is None or fp_model is None:
        raise SystemExit("failed to load a checkpoint")

    as_params, as_complex = param_count(as_dir)
    fp_params, fp_complex = param_count(fp_dir)
    print(f"[Params] sparse unfolding real={as_params} (complex tensors: {as_complex})")
    print(f"[Params] DeepFP-CF real={fp_params} (complex tensors: {fp_complex}, x2 convention)")

    # ---------------- Part 1: CPU single-thread latency --------------------
    torch.set_num_threads(1)
    results = {}
    for key, model, kind in (("Sparse unfolding", as_model, "sparse_unfolding"),
                             ("DeepFP-CF", fp_model, "deepfp_cf")):
        full, fwd = time_model(model, kind, H_list, S_list, w_list, scale,
                               float(cf_ref.P_max), n, args.warmup)
        results[key] = {
            "checkpoint_dir": str(as_dir if kind == "sparse_unfolding" else fp_dir),
            "kind": kind,
            "params_real": as_params if kind == "sparse_unfolding" else fp_params,
            "peak_rss_mb": peak_rss_mb(),
            "head_pipeline": full,
            "forward_only": fwd,
        }
        rss = results[key]["peak_rss_mb"]
        rss_txt = f"{rss:.1f} MB" if rss is not None else "n/a"
        print(f"[Latency] {key:<20} head={full['mean_ms']:9.3f} ms "
              f"(p50 {full['p50_ms']:9.3f})  forward={fwd['mean_ms']:9.3f} ms "
              f"(p50 {fwd['p50_ms']:9.3f})  peakRSS={rss_txt}",
              flush=True)

    # ---------------- WSR gate --------------------------------------------
    wsr_block = {"skipped": True}
    if args.verify_wsr:
        if args.verify_device == "cpu":
            device = torch.device("cpu")
        elif args.verify_device == "cuda":
            device = torch.device("cuda")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gate = verify_wsr(cfg, args.K, {"sparse_unfolding": as_model, "deepfp_cf": fp_model},
                          {"Sparse unfolding": args.expected_sparse_wsr,
                           "DeepFP-CF": args.expected_deepfp_wsr},
                          device, args.wsr_tol)
        wsr_block = {"device": str(device), "models": gate}
        ok_all = True
        for key, g in gate.items():
            ok_all = ok_all and g["match"]
            print(f"[Gate] {key} WSR on {device} = {g['recomputed']:.10f} "
                  f"(expected {g['expected']:.10f}, |diff|={g['abs_diff']:.2e})")
        if not ok_all:
            print("[Gate] MISMATCH -- refusing to write any output. "
                  "The main table must not be built from this checkpoint/config.")
            raise SystemExit(2)

    payload = {
        "K": args.K,
        "test_set": {"num_maps": cfg.num_maps, "test_size": cfg.test_size,
                     "seed": cfg.seed, "use_hotspot": True},
        "protocol": {"device": "cpu", "torch_threads": 1, "batch_size": 1,
                     "warmup": args.warmup, "time_samples": n,
                     "timed_unit": "model forward + head mask/projection",
                     "user_weights": "real alpha from scaled H (mean-1 per sample)"},
        "models": results,
        "wsr_gate": wsr_block,
        "reference_wmmse100_latency_ms": WMMSE100_LATENCY_MS,
    }
    if args.out:
        out = Path(PROJECT_ROOT) / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Pareto] wrote {out}")

    print("\n[Pareto] plot coordinates (latency = head-pipeline mean):")
    for key, r in results.items():
        print(f"  {key:<20} x={r['head_pipeline']['mean_ms']:.6f} ms  "
              f"p50={r['head_pipeline']['p50_ms']:.6f}")


if __name__ == "__main__":
    main()
