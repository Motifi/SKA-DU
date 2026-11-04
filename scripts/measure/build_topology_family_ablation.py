# -*- coding: utf-8 -*-
"""Build the K=30 graph-topology family ablation table.

SUPERSEDED for the paper -- kept only as the record of how the independently
trained family numbers were obtained.  The family comparison conflates
architecture with topology: ``ServingOnlyUnfolding`` and ``DenseGraphUnfolding`` are the legacy
139k-parameter family (MRT initialisation, no closed-form (u, w) update, no
4x4 subproblem head), not Sparse unfolding with a different graph, so their gap to
Sparse unfolding is mostly architecture.  The paper instead uses the one-checkpoint
graph-budget sweep in ``build_topology_density_ablation.py``.

Families (all trained independently, canonical M=50 N=4 scenario):
    DUDNN        runs/dudnn_fixeds           (no graph; serving links are MLP inputs)
    ServingOnlyUnfolding       runs/dusgnn/run_2           (serving-only graph)
    Sparse unfolding     runs/as_dugnn_v2/run_1      (learned/heuristic sparse graph, ours)
    Dense graph unfolding  runs/dugnn_dense/run_1      (complete AP--UE graph)

PROTOCOL (identical for every family)
-------------------------------------
* Test set: EvalConfig seed 42, hotspot ON, 100 topologies x 10 fades = 1000
  samples, M=50, N=4, K=30.  Topology seed = 42 + map_idx; fade seed reset to
  topo_seed + 10_000; association = Top-L (L=8) built from unscaled H.
* WSR: ``cf_mimo.evaluation.wsr_metric`` on unscaled H, alpha built from scaled
  H and normalised to mean 1 per sample, physical noise from the network.
  Model inference uses H / sqrt(noise).  Feasibility head after the model:
  ``_per_ap_leq_norm_B(_mask_by_S_B(V, S), P_max)``.
* Edges/UE: read from what each family actually uses.  Sparse unfolding exposes
  ``last_edge_mask``; ServingOnlyUnfolding's graph is exactly the serving set; Dense graph unfolding's
  graph is all M APs.  DUDNN has NO graph (0 edges); the serving links it
  consumes through its MLP heads are reported separately in
  ``service_links_per_ue`` and are not graph edges.
* Latency: CPU only, ``torch.set_num_threads(1)``, batch=1, one untimed
  warm-up sample, one discarded full warm-up round, then 5 timed rounds of 20
  samples timed individually with ``perf_counter`` (garbage collector
  suspended).  The reported value is the median of the per-round means; the std
  is the spread of the round means; p50 pools all timed per-sample timings.
  Timed unit = model forward + head association mask + per-AP power projection.
  Input preparation, association construction and channel generation are
  outside the timed region.  Same timed unit as
  ``scripts/plot/plot_v2_graph_ablations.py`` / ``scripts/measure/profile_pareto_latency.py``.
* Parameter count: trainable real parameters, ``sum(p.numel())``.

DUDNN K=30 STATUS
-----------------
Only a K=10 DUDNN checkpoint exists (runs/dudnn_fixeds/run_1/M50_K10).  DUDNN's
U/W/V heads are per-(m,n,k) MLPs, so the module is K-agnostic and the K=10
weights load into a K=30 architecture with 0 missing / 0 unexpected keys, but a
K=10-trained model is NOT a K=30 result.  The DUDNN row therefore reports
architecture-level parameters and latency (K=30), and no WSR.  The cross-K
diagnostic WSR, if computed, is written to the ``notes`` column with an explicit
label and never placed in the WSR column.

Usage
-----
  .venv/Scripts/python.exe scripts/measure/build_topology_family_ablation.py
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import statistics
import sys
import time
from pathlib import Path

# The single-thread latency protocol depends on these being set before
# numpy/torch are imported.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cf_mimo.paths import PROJECT_ROOT, RESULTS_ROOT  # noqa: E402

from cf_mimo.evaluation import (  # noqa: E402
    EvalConfig,
    _get_noise_power,
    _prepare_weights,
    build_multi_map_test_set,
    extract_args,
    load_checkpoint,
    load_dense_graph,
    load_sparse_unfolding,
    load_serving_only,
    make_base_cfg,
    wsr_metric,
)
from cf_mimo.models import DUDNN  # noqa: E402
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B  # noqa: E402

# Published Sparse unfolding K=30 references (baseline_v3), used as a hard gate.
EXPECTED_SPARSE_WSR = 185.0817203306853
EXPECTED_SPARSE_EDGES = 30.864599227905273
S_THR = 0.01

DEFAULT_OUT_DIR = RESULTS_ROOT / "baseline_v3"
DEFAULT_CSV = DEFAULT_OUT_DIR / "topology_family_ablation_K30.csv"
DEFAULT_TEX = DEFAULT_OUT_DIR / "topology_family_ablation_K30.tex"


# ---------------------------------------------------------------------------
# Test set
# ---------------------------------------------------------------------------
def build_test_set(K: int, num_maps: int, test_size: int, seed: int,
                   use_hotspot: bool):
    cfg = EvalConfig(
        K_list=[K], num_maps=num_maps, test_size=test_size,
        seed=seed, use_hotspot=use_hotspot,
    )
    cf, H_unscaled, S = build_multi_map_test_set(cfg, K)
    noise = _get_noise_power(cf)
    scale = 1.0 / math.sqrt(noise)
    H_scaled = (H_unscaled * scale).to(torch.complex64)
    w64 = _prepare_weights(H_scaled).to(torch.float64)
    topo_of = np.repeat(np.arange(num_maps), test_size)
    return cfg, cf, H_unscaled, H_scaled, S, w64, noise, topo_of


# ---------------------------------------------------------------------------
# WSR + edges
# ---------------------------------------------------------------------------
@torch.inference_mode()
def eval_family(model, kind: str, cf, H_scaled, H_unscaled, S, w64, noise,
                topo_of, device, batch_size: int = 64):
    """Returns (wsr, wsr_std_topo, edges_total, edges_serving, edges_nonserving).

    kind:
      sparse  -> edges from model.last_edge_mask (Sparse unfolding)
      serving -> graph is exactly the serving set (ServingOnlyUnfolding)
      dense   -> graph is the complete M x K bipartite graph (Dense graph unfolding)
    """
    model = model.to(device).eval()
    device = next(model.parameters()).device
    s_thr = float(getattr(model, "s_cfg", {}).get("graph_s_thr", S_THR))
    w32 = w64.to(torch.float32)

    wsr_chunks, edge_chunks, serv_chunks = [], [], []
    for i in range(0, H_scaled.shape[0], batch_size):
        hb = H_scaled[i:i + batch_size].to(device)
        sb = S[i:i + batch_size].to(device)
        wb = w32[i:i + batch_size].to(device)

        V = model(hb, S=sb, user_weights=wb, return_aux=False)
        V = _per_ap_leq_norm_B(_mask_by_S_B(V, sb), float(model.P_max))

        serv = (sb > s_thr).sum(dim=1).to("cpu").float()
        if kind == "sparse":
            em = getattr(model, "last_edge_mask", None)
            if em is None:
                raise RuntimeError(f"{type(model).__name__} did not set last_edge_mask")
            edges = em.sum(dim=1).to("cpu").float()
        elif kind == "serving":
            edges = serv.clone()
        elif kind == "dense":
            edges = torch.full((hb.shape[0], hb.shape[3]), float(model.M))
        elif kind == "none":
            # DUDNN: no message-passing graph.  Used for the cross-K
            # diagnostic only; the serving links are not graph edges.
            edges = torch.zeros((hb.shape[0], hb.shape[3]))
        else:
            raise ValueError(f"unknown graph kind {kind!r}")

        wsr_chunks.append(
            wsr_metric(
                cf,
                H_unscaled[i:i + batch_size].to(torch.complex64),
                V.to(torch.complex64).cpu(),
                S[i:i + batch_size],
                w64[i:i + batch_size],
                noise,
            ).to(torch.float64).cpu()
        )
        edge_chunks.append(edges)
        serv_chunks.append(serv)

    W = torch.cat(wsr_chunks).numpy()
    E = torch.cat(edge_chunks).numpy()
    SV = torch.cat(serv_chunks).numpy()

    topo_ids = np.unique(topo_of)
    per_topo = np.array([W[topo_of == t].mean() for t in topo_ids])
    std_topo = float(per_topo.std(ddof=1)) if per_topo.size > 1 else 0.0

    return (
        float(W.mean()),
        std_topo,
        float(E.mean()),
        float(SV.mean()),
        float((E - SV).mean()),
        int(W.size),
        int(topo_ids.size),
    )


# ---------------------------------------------------------------------------
# CPU single-thread latency (batch=1, forward + head mask/projection)
# ---------------------------------------------------------------------------
def time_cpu(model, H_scaled, S, w64, n_samples: int, warmup: int, rounds: int,
             discard_rounds: int = 1):
    """Time model forward + head masking/projection at batch=1, 1 CPU thread.

    After the single-sample warm-up, ``discard_rounds`` full rounds are run
    untimed to bring the CPU to a steady state.  Each timed round then measures
    ``n_samples`` samples individually.  The reported latency is the MEDIAN of
    the timed per-round means; the reported std is the spread of those round
    means; p50 pools all timed per-sample timings.
    """
    torch.set_num_threads(1)
    model = model.to("cpu").eval()
    P_max = float(model.P_max)
    w32 = w64.to(torch.float32)

    def _run(i: int):
        h1 = H_scaled[i].unsqueeze(0).contiguous()
        s1 = S[i].unsqueeze(0).contiguous()
        w1 = w32[i].unsqueeze(0).contiguous()
        V = model(h1, S=s1, user_weights=w1, return_aux=False)
        _per_ap_leq_norm_B(_mask_by_S_B(V, s1), P_max)

    with torch.inference_mode():
        for _ in range(max(0, int(warmup))):
            _run(0)
        for _ in range(max(0, int(discard_rounds))):
            for i in range(int(n_samples)):
                _run(i)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            round_means, all_ts = [], []
            for _ in range(int(rounds)):
                ts = []
                for i in range(int(n_samples)):
                    t0 = time.perf_counter()
                    _run(i)
                    ts.append(time.perf_counter() - t0)
                round_means.append(statistics.fmean(ts))
                all_ts.extend(ts)
        finally:
            if gc_was_enabled:
                gc.enable()

    return {
        "mean_ms": statistics.median(round_means) * 1e3,
        "std_ms": (statistics.stdev(round_means) * 1e3) if len(round_means) > 1 else 0.0,
        "p50_ms": sorted(all_ts)[len(all_ts) // 2] * 1e3,
        "n": len(all_ts),
        "rounds": int(rounds),
        "discard_rounds": int(discard_rounds),
        "round_means_ms": [x * 1e3 for x in round_means],
    }


def count_real_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Family construction
# ---------------------------------------------------------------------------
def _require_ckpt(run_dir: Path) -> Path:
    if not run_dir.exists():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    return run_dir


def load_family(label: str, base_cfg, device):
    """Returns (model, graph_kind, checkpoint_path, run_dir, loader_note)."""
    K = int(base_cfg.K)
    if label == "Serving-only unfolding":
        run_dir = _require_ckpt(PROJECT_ROOT / "runs" / "dusgnn" / "run_2" / f"M50_K{K}")
        model = load_serving_only(run_dir, base_cfg, device)
        return model, "serving", run_dir / "best.pt", run_dir, ""
    if label == "Sparse unfolding":
        run_dir = _require_ckpt(PROJECT_ROOT / "runs" / "as_dugnn_v2" / "run_1" / f"M50_K{K}")
        model = load_sparse_unfolding(run_dir, base_cfg, device)
        return model, "sparse", run_dir / "best.pt", run_dir, ""
    if label == "Dense graph unfolding":
        run_dir = _require_ckpt(PROJECT_ROOT / "runs" / "dugnn_dense" / "run_1" / f"M50_K{K}")
        model = load_dense_graph(run_dir, base_cfg, device)
        return model, "dense", run_dir / "best.pt", run_dir, ""
    if label == "DUDNN":
        # No K=30 checkpoint: derive the K=30 architecture from the only
        # existing DUDNN checkpoint's training hyper-parameters.
        src_dir = _require_ckpt(PROJECT_ROOT / "runs" / "dudnn_fixeds" / "run_1" / "M50_K10")
        raw, state = load_checkpoint(src_dir)
        if state is None:
            raise FileNotFoundError(f"no DUDNN checkpoint under {src_dir}")
        a = extract_args(raw, src_dir)
        model = DUDNN(
            cf_network=base_cfg,
            n_layers=int(a.get("n_layers", 8)),
            hidden_u=int(a.get("hidden_u", 128)),
            hidden_w=int(a.get("hidden_w", 128)),
            hidden_v=int(a.get("hidden_v", 128)),
            noise_power=1.0,
            init_residual_alpha=float(a.get("init_residual_alpha", 0.5)),
            input_scale=bool(a.get("input_scale", True)),
        ).to(device)
        # K-agnostic module: the K=10 weights load at K=30.  Keep them for the
        # cross-K diagnostic only; the table row remains architecture-level.
        miss, unexp = model.load_state_dict(state, strict=False)
        if miss or unexp:
            print(f"  [warn] DUDNN K10 -> K30 load: missing={len(miss)} unexpected={len(unexp)}")
        return model, "none", None, src_dir, "DUDNN has no K=30 checkpoint"
    raise ValueError(f"unknown family {label!r}")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    "family", "K", "wsr", "wsr_std_across_topologies", "real_params",
    "edges_per_ue_total", "edges_per_ue_serving", "edges_per_ue_nonserving",
    "service_links_per_ue", "cpu_latency_ms", "cpu_latency_std_ms",
    "cpu_latency_p50_ms", "cpu_latency_n", "cpu_latency_rounds",
    "cpu_latency_discard_rounds", "protocol", "checkpoint", "data_source",
    "notes",
]


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k) for k in CSV_FIELDS})


def _fmt(x, nd=2):
    return "N/A" if x is None else f"{x:.{nd}f}"


def _fmt_latex_int(n):
    return "N/A" if n is None else f"{n:,}".replace(",", "{,}")


def write_tex(path: Path, rows, K: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\caption{Graph-topology family ablation at $K=%d$. All families "
                 r"share the same $M=50$, $N=4$ hotspot test protocol (100 "
                 r"topologies $\times$ 10 fades, seed 42, 1000 samples). WSR is "
                 r"the weighted sum rate; Std is the standard deviation of the "
                 r"per-topology mean WSR across the 100 topologies. Params are "
                 r"trainable real parameters. Edges are message-passing graph "
                 r"edges per user (mean over users and samples); serving edges "
                 r"are the fixed Top-$L$ AP--UE association links ($L=8$) and "
                 r"non-serving edges are the remaining graph edges. Latency is "
                 r"single-thread CPU, batch 1, one discarded warm-up round plus "
                 r"5 timed rounds $\times$ 20 samples; the reported value is the "
                 r"median of the per-round means and covers the model forward "
                 r"plus association masking and per-AP power projection. "
                 r"Serving-only unfolding, Sparse unfolding and Dense graph unfolding are independently trained "
                 r"$K=%d$ checkpoints. Sparse unfolding and Dense graph unfolding operate at their "
                 r"trained graph budgets (30.86 and 50 edges/UE, respectively), so "
                 r"their difference reflects topology together with the trained "
                 r"operating point.}" % (K, K))
    lines.append(r"\label{tab:topology_family_ablation_k%d}" % K)
    lines.append(r"\begin{tabular}{lccccccc}")
    lines.append(r"\toprule")
    lines.append(r"Family & WSR & Std. & Params & Edges/UE & Serving & Non-serv. & Latency (ms) \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(
            f"{r['family']} & {_fmt(r['wsr_num'])} & {_fmt(r['wsr_std_num'])} & "
            f"{_fmt_latex_int(r['real_params'])} & {_fmt(r['edges_total_num'])} & "
            f"{_fmt(r['edges_serving_num'])} & {_fmt(r['edges_nonserving_num'])} & "
            f"{_fmt(r['latency_num'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hotspot", dest="use_hotspot", action="store_false")
    ap.set_defaults(use_hotspot=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--time-samples", type=int, default=20)
    ap.add_argument("--latency-rounds", type=int, default=5,
                    help="number of timed timing rounds; reported latency is "
                         "the median of the per-round means")
    ap.add_argument("--discard-rounds", type=int, default=1,
                    help="full untimed rounds run before timing to reach CPU "
                         "steady state")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-csv", type=str, default=str(DEFAULT_CSV))
    ap.add_argument("--out-tex", type=str, default=str(DEFAULT_TEX))
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing CSV/TEX outputs")
    ap.add_argument("--no-cross-k-note", dest="cross_k_note", action="store_false",
                    help="do not compute the DUDNN K=10-trained cross-K diagnostic")
    ap.set_defaults(cross_k_note=True)
    args = ap.parse_args()

    out_csv = Path(args.out_csv)
    out_tex = Path(args.out_tex)
    for p in (out_csv, out_tex):
        if p.exists() and not args.force:
            raise SystemExit(f"refusing to overwrite {p} (pass --force)")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    K = int(args.K)
    cfg, cf, H_un, H_scaled, S, w64, noise, topo_of = build_test_set(
        K, args.num_maps, args.test_size, args.seed, args.use_hotspot)
    base_cfg = make_base_cfg(cfg, K)
    B = int(H_un.shape[0])
    print(f"protocol: M=50 N=4 K={K} hotspot={args.use_hotspot} seed={args.seed} "
          f"test={args.num_maps}x{args.test_size}={B} samples; device={device}")
    print(f"latency: CPU 1 thread, batch=1, warmup={args.warmup}, "
          f"{args.discard_rounds} discarded round(s) + {args.latency_rounds} "
          f"timed rounds x {args.time_samples} samples, median of round means, "
          f"forward+head mask/projection\n")

    protocol = (
        f"M=50,N=4,K={K}; hotspot={str(args.use_hotspot).lower()}; seed={args.seed}; "
        f"{args.num_maps} maps x {args.test_size} fades ({B} samples); "
        "WSR on unscaled H with physical noise; models see H/sqrt(noise); "
        "alpha=1/sqrt(energy), mean-1 per sample; "
        f"latency CPU 1 thread, batch=1, warmup={args.warmup}, "
        f"{args.discard_rounds} discarded + {args.latency_rounds} timed rounds "
        f"x {args.time_samples} samples, median of round means, "
        "forward+head mask/projection"
    )

    order = ["Serving-only unfolding", "Sparse unfolding", "Dense graph unfolding"]
    display = {
        "Serving-only unfolding": "Serving-only unfolding",
        "Sparse unfolding": "Sparse unfolding",
        "Dense graph unfolding": "Dense graph unfolding",
    }
    rows = []
    for label in order:
        print(f"== {label}")
        model, kind, ckpt, src_dir, loader_note = load_family(label, base_cfg, device)
        if model is None:
            raise SystemExit(f"{label}: could not build/load a model")
        params = count_real_params(model)

        if kind != "none":
            (wsr, wsr_std, e_tot, e_serv, e_non, n_samples,
             n_topo) = eval_family(model, kind, cf, H_scaled, H_un, S, w64,
                                   noise, topo_of, device, args.batch)
            data_source = f"independent K={K} checkpoint: {ckpt}"
            notes = ""
        else:
            wsr, wsr_std, e_tot, e_serv, e_non = None, None, 0.0, 0.0, 0.0
            n_samples, n_topo = B, int(np.unique(topo_of).size)
            data_source = (
                f"architecture-level only (no K={K} checkpoint); hyper-parameters "
                f"and K=10 weights from {ckpt if ckpt else src_dir}"
            )
            notes = (
                "No K=30 checkpoint exists; WSR is unavailable and is NOT "
                "substituted. DUDNN has no message-passing graph (0 edges); it "
                "consumes serving links through MLP heads. Parameters and "
                "latency are measured on the K=30 architecture."
            )

        # Serving links: always from S (for DUDNN these are MLP inputs, not edges).
        serv_links = float(S.sum(dim=1).float().mean())

        lat = time_cpu(model, H_scaled, S, w64,
                       n_samples=args.time_samples, warmup=args.warmup,
                       rounds=args.latency_rounds,
                       discard_rounds=args.discard_rounds)
        print(f"  params={params:,}  WSR={'NA' if wsr is None else f'{wsr:.4f}'}"
              f"  std={'NA' if wsr_std is None else f'{wsr_std:.4f}'}"
              f"  edges/UE={e_tot:.3f} (serv {e_serv:.3f}, non {e_non:.3f})"
              f"  latency={lat['mean_ms']:.3f} ms (p50 {lat['p50_ms']:.3f}; "
              f"rounds {', '.join(f'{x:.2f}' for x in lat['round_means_ms'])})")

        # Hard gate: the ours row must reproduce the published baseline_v3 value.
        if label == "Sparse unfolding" and K == 30:
            if abs(wsr - EXPECTED_SPARSE_WSR) > 1e-2:
                raise SystemExit(
                    f"Sparse unfolding WSR gate FAILED: {wsr:.6f} vs "
                    f"{EXPECTED_SPARSE_WSR:.6f}")
            if abs(e_tot - EXPECTED_SPARSE_EDGES) > 1e-2:
                print(f"  [warn] Sparse unfolding edges {e_tot:.4f} vs reference "
                      f"{EXPECTED_SPARSE_EDGES:.4f}")
            print("  [gate] Sparse unfolding WSR reproduces baseline_v3 K=30")

        # DUDNN cross-K diagnostic: K=10-trained weights run on the K=30 test
        # set.  Recorded in notes only, never in the WSR column.
        if label == "DUDNN" and args.cross_k_note:
            wsr_ck, _, _, _, _, _, _ = eval_family(
                model, "none", cf, H_scaled, H_un, S, w64, noise, topo_of,
                device, args.batch)
            notes += (f" Cross-K diagnostic (K=10-trained weights evaluated at "
                      f"K=30, NOT a K=30 result): WSR={wsr_ck:.4f}; not used as "
                      f"the DUDNN row.")
            print(f"  [diagnostic] DUDNN K10-trained weights at K=30: "
                  f"WSR={wsr_ck:.4f} (cross-K; not the table value)")

        rows.append({
            "family": display[label],
            "K": K,
            "wsr": "N/A" if wsr is None else f"{wsr:.6f}",
            "wsr_std_across_topologies": "N/A" if wsr_std is None else f"{wsr_std:.6f}",
            "real_params": params,
            "edges_per_ue_total": f"{e_tot:.6f}",
            "edges_per_ue_serving": f"{e_serv:.6f}",
            "edges_per_ue_nonserving": f"{e_non:.6f}",
            "service_links_per_ue": f"{serv_links:.6f}",
            "cpu_latency_ms": f"{lat['mean_ms']:.6f}",
            "cpu_latency_std_ms": f"{lat['std_ms']:.6f}",
            "cpu_latency_p50_ms": f"{lat['p50_ms']:.6f}",
            "cpu_latency_n": lat["n"],
            "cpu_latency_rounds": lat["rounds"],
            "cpu_latency_discard_rounds": lat["discard_rounds"],
            "protocol": protocol,
            "checkpoint": str(ckpt) if ckpt else f"none (K={K}); only K=10 at {src_dir}",
            "data_source": data_source,
            "notes": notes or loader_note,
            # numeric copies for the TeX writer
            "wsr_num": wsr,
            "wsr_std_num": wsr_std,
            "edges_total_num": e_tot,
            "edges_serving_num": e_serv,
            "edges_nonserving_num": e_non,
            "latency_num": lat["mean_ms"],
        })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(out_csv, rows)
    write_tex(out_tex, rows, K)
    print(f"\nwrote {out_csv}")
    print(f"wrote {out_tex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
