# -*- coding: utf-8 -*-
"""
Reproduce / audit the measurement behind Table III's edges-per-UE and latency.

Finding under audit: `measure_efficiency_table.py` builds every model with
RANDOM weights and feeds `torch.randn` channels (no checkpoint is ever loaded,
`make_cfg()` is used only for the association). This script checks how much that
matters by measuring the SAME quantity under several protocols:

  A. paper protocol  : random weights, torch.randn channels, batch=64,
                       warmup=5, runs=20, no CUDA sync      <- what the script does
  B. physical channels, random weights, same timing knobs
  C. physical channels + trained checkpoint (if available), paper timing knobs
  D. physical channels + trained checkpoint, batch=1, warmup=100, >=1000 samples
                       <- what the plan's protocol actually requires

Also reports the association edge count, which bounds the "edges/UE" figure:
serving graph's serving-only count should equal the Table III entry of 6.0.

Run: .venv/bin/python audit_efficiency_measurement.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.physics import NetWorkConfig, gen_model
from cf_mimo.physics import (
    gen_channel, _per_ap_leq_norm_B, _mask_by_S_B,
)
from cf_mimo.solvers import select_topk_association
from cf_mimo.models.ska_du import SparseUnfoldingBeamformer
from cf_mimo.models.ska_du import DenseGraphUnfolding
from cf_mimo.models.ska_du import ServingOnlyUnfolding
from cf_mimo.evaluation import build_topk_association_batch

M, N, K = 50, 4, 30
AP_LIMIT, UE_LIMIT, P_MAX = 8, 4, 0.2
NOISE_POWER = 6.3e-14

S_CFG = {
    "u_hidden_edge": 128, "u_hidden_user": 128, "u_agg": "max",
    "w_hidden": 64, "v_hidden_edge": 128, "v_hidden_node": 128, "v_agg": "max",
    "enable_nan_guard": False, "enable_layer_aux": False,
    "prune_mode": "heuristic", "graph_C_h_mul": 3, "graph_C_eff_mul": 3,
    "graph_refresh_every": 4,
}


def make_cfg():
    return NetWorkConfig(
        M=M, N=N, K=K, P_max=P_MAX, AP_limit=AP_LIMIT, UE_limit=UE_LIMIT,
        area_size=650.0, min_ap_distance=20.0, seed=42,
        use_hotspot=True, num_hotspots=3, hotspot_radius=50.0, hotspot_ratio=0.8,
    )


def sparse_unfolding_edges(model, H, S, w):
    with torch.no_grad():
        model(H, S=S, user_weights=w, return_aux=False)
    return float(model.last_edge_stats["edges_per_ue"])


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device = {device}\n")

    cf = make_cfg()
    net = gen_model(cf)
    B = 64

    # ---- A: paper protocol (random weights + randn channels) -------------
    H_rand = torch.randn(B, M, N, K, dtype=torch.cfloat, device=device)
    S_rand = build_topk_association_batch(H_rand.detach().cpu(), cf).to(
        device=device, dtype=H_rand.real.dtype)
    w_rand = torch.ones(B, K, device=device)

    m = SparseUnfoldingBeamformer(cf, n_layers=4, s_cfg=S_CFG, noise_power=1.0).to(device).eval()
    e_rand = sparse_unfolding_edges(m, H_rand, S_rand, w_rand)
    print(f"A. randn channels, random weights : edges/UE = {e_rand:.1f}   "
          f"(Table III says 30.4)")

    # ---- B: physical channels, random weights ---------------------------
    scale = 1.0 / math.sqrt(NOISE_POWER)
    Hl = torch.stack([gen_channel(net) for _ in range(B)]).to(torch.complex64)
    S_phys = select_topk_association(Hl, ap_limit=AP_LIMIT,
                                     ue_limit=UE_LIMIT).to(torch.float32)
    H_phys = (Hl * scale).to(torch.complex64).to(device)
    S_phys_d = S_phys.to(device)
    w_phys = torch.ones(B, K, device=device)

    m2 = SparseUnfoldingBeamformer(cf, n_layers=4, s_cfg=S_CFG, noise_power=1.0).to(device).eval()
    e_phys = sparse_unfolding_edges(m2, H_phys, S_phys_d, w_phys)
    print(f"B. physical channels, random wts  : edges/UE = {e_phys:.1f}")

    # ---- serving-only edge count (should match Table III's 6.0) ---------
    serv = float((S_phys > 0.01).sum(dim=1).float().mean().item())
    serv_rand = float((S_rand > 0.01).sum(dim=1).float().mean().item())
    print(f"\n   serving edges/UE: physical={serv:.2f}  randn={serv_rand:.2f}   "
          f"(Table III serving graph says 6.0)")

    # ---- C: trained checkpoint if present -------------------------------
    ckpts = sorted((PROJECT_ROOT / "runs" / "as_dugnn_v2").glob("run_*/M50_K30/best.pt"))
    if ckpts:
        ck = ckpts[-1]
        payload = torch.load(ck, map_location="cpu", weights_only=False)
        args = payload.get("args", {}) if isinstance(payload, dict) else {}
        s_cfg_ck = dict(S_CFG)
        for k in ("graph_C_h_mul", "graph_C_eff_mul", "graph_refresh_every"):
            if args.get(k) is not None:
                s_cfg_ck[k] = int(args[k])
        m3 = SparseUnfoldingBeamformer(cf, n_layers=int(args.get("n_layers", 4)),
                      s_cfg=s_cfg_ck, noise_power=1.0).to(device).eval()
        sd = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
        missing, unexpected = m3.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"   [warn] ckpt load: missing={len(missing)} unexpected={len(unexpected)}")
        e_ck = sparse_unfolding_edges(m3, H_phys, S_phys_d, w_phys)
        print(f"C. physical channels, TRAINED ckpt: edges/UE = {e_ck:.1f}   "
              f"({ck}, val {payload.get('best_val_wsr')})")
    else:
        print("C. no runs/as_dugnn_v2/run_*/M50_K30/best.pt on this machine -> skipped")
        print("   (the trained checkpoint lives on the training host)")

    # ---- D: latency protocol comparison ---------------------------------
    print("\n--- CPU single-thread latency protocol comparison (Sparse unfolding) ---")
    torch.set_num_threads(1)

    def fwd(model, H, S, w):
        with torch.no_grad():
            V = model(H, S=S, user_weights=w, return_aux=False)
            return _per_ap_leq_norm_B(_mask_by_S_B(V, S), P_MAX)

    model = m2  # physical-channel model, CPU
    model_cpu = model.to("cpu")
    H_cpu = H_phys.to("cpu")
    S_cpu = S_phys_d.to("cpu")
    w_cpu = w_phys.to("cpu")

    # D-1: paper knobs (batch 64, warmup 5, runs 20)
    for _ in range(5):
        fwd(model_cpu, H_cpu, S_cpu, w_cpu)
    t0 = time.perf_counter()
    for _ in range(20):
        fwd(model_cpu, H_cpu, S_cpu, w_cpu)
    t1 = time.perf_counter()
    lat_paper = (t1 - t0) * 1000.0 / 20 / 64
    print(f"D-1 paper knobs (batch=64, warmup=5, runs=20)   : {lat_paper:7.2f} ms/sample")

    # D-2: protocol knobs (batch 1, warmup 100, >=1000 samples)
    H1 = H_cpu[:1]
    S1 = S_cpu[:1]
    w1 = w_cpu[:1]
    for _ in range(100):
        fwd(model_cpu, H1, S1, w1)
    n = 1000
    t0 = time.perf_counter()
    for _ in range(n):
        fwd(model_cpu, H1, S1, w1)
    t1 = time.perf_counter()
    lat_proto = (t1 - t0) * 1000.0 / n
    print(f"D-2 protocol (batch=1, warmup=100, n={n})      : {lat_proto:7.2f} ms/sample")
    print(f"\n    ratio protocol/paper = {lat_proto / lat_paper:.2f}x   "
          f"(Table III says 29.72 ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
