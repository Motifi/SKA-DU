# DECISIVE comparison for the paper's positioning, to run on the DESKTOP.
# Same machine, same protocol (CPU single-thread, batch 1; and batched GPU):
#   1) Sparse unfolding forward latency (ms/sample)   vs   WMMSE sweeps
#   2) the WSR each one reaches, so quality and cost are read on one table.
# Run: .venv\Scripts\python.exe -u head2head_desktop.py
import json, sys, time
import torch
from cf_mimo.evaluation import EvalConfig, generate_test_set
from cf_mimo.paths import PROJECT_ROOT as ROOT
from cf_mimo.physics import (cal_weighted_sum_rate, _mask_by_S_B, _per_ap_leq_norm_B)
from cf_mimo.solvers import select_topk_association, wmmse_solver_fixedS_jt
from cf_mimo.baselines import mrt_beamforming_fixedS
from cf_mimo.training import build_user_weights_from_scaled_H, make_network_config
from cf_mimo.models.ska_du_entry import build_model as _build_sparse_unfolding

P_MAX, NOISE = 0.2, 6.3e-14
OUT = ROOT / 'head2head_results.txt'
def say(m):
    with OUT.open('a') as fh: fh.write(m + '\n')
    print(m, flush=True)

torch.set_num_threads(1)
for K in (30, 50):
    d = ROOT/'runs/as_dugnn_v2'/'run_1'/f'M50_K{K}'
    ck = torch.load(d/'best.pt', map_location='cpu', weights_only=False)
    A = ck['args'] if isinstance(ck['args'], dict) else json.loads(ck['args'])
    class NS: pass
    ns = NS(); ns.__dict__.update(A)
    model = _build_sparse_unfolding(ns, make_network_config(ns, K), torch.device('cpu'))
    model.load_state_dict({k.replace('module.',''):v for k,v in ck['model_state_dict'].items()}, strict=False)
    model.eval()
    ecfg = EvalConfig(K_list=[K], use_hotspot=True, seed=42, M=50, N=4, P_max=P_MAX, AP_limit=8,
                      UE_limit=4, area_size=650.0, min_ap_distance=20.0, num_hotspots=3,
                      hotspot_radius=50.0, hotspot_ratio=0.8, test_size=2)
    Hr, S = [], []
    for m in range(5):
        _, Hm = generate_test_set(ecfg, K, m)
        for b in range(Hm.shape[0]):
            Hr.append(Hm[b]); S.append(select_topk_association(Hm[b], 8, 4))
    Hr = torch.stack(Hr); S = torch.stack(S).float(); Hs = (Hr*(1.0/(NOISE**0.5))).to(torch.complex64)
    w = build_user_weights_from_scaled_H(Hs)
    def wsr(V): return cal_weighted_sum_rate(None,Hr,V,S,alpha=w,noise_power=NOISE).sum(1).mean().item()
    Vm = torch.stack([mrt_beamforming_fixedS(Hs[b], S[b], P_MAX) for b in range(Hr.shape[0])])
    with torch.inference_mode():
        V_as = _per_ap_leq_norm_B(_mask_by_S_B(model(Hs, S, user_weights=w, return_aux=False), S), P_MAX)
    say(f'\n=== K={K}, {Hr.shape[0]} samples, CPU single-thread ===')
    say(f'{"method":34s} {"WSR":>8} {"vs Sparse unfolding":>12} {"ms/sample":>10}')
    def row(tag, V, ms): say(f'{tag:34s} {wsr(V):8.2f} {100*(wsr(V)/wsr(V_as)-1):+11.1f}% {ms:10.2f}')
    # Sparse unfolding timing (reps)
    with torch.inference_mode():
        for _ in range(20): model(Hs[:1], S[:1], user_weights=w[:1], return_aux=False)
        t0 = time.perf_counter()
        for _ in range(50): model(Hs[:1], S[:1], user_weights=w[:1], return_aux=False)
        t_as1 = (time.perf_counter()-t0)/50*1000
        if torch.cuda.is_available():
            model_gpu = model.to('cuda')
            Hc, Sc, wc = Hs.cuda(), S.cuda(), w.cuda()
            for _ in range(10): model_gpu(Hc[:16], Sc[:16], user_weights=wc[:16], return_aux=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30): model_gpu(Hc[:16], Sc[:16], user_weights=wc[:16], return_aux=False)
            torch.cuda.synchronize(); t_asb = (time.perf_counter()-t0)/30/16*1000
            model.to('cpu')
        else:
            t_asb = float('nan')
    row('Sparse unfolding (batch 1 CPU)', V_as, t_as1)
    say(f'{"Sparse unfolding (batch 16 GPU, per sample)":34s} {"":>8} {"":>12} {t_asb:10.2f}')
    for n in (1, 2, 5, 10, 50):
        t0 = time.perf_counter()
        V = torch.stack([wmmse_solver_fixedS_jt(Hs[b], S[b], P_MAX, 1.0, max_iter=n,
                                                user_weights=w[b], V_init=Vm[b]) for b in range(Hr.shape[0])])
        row(f'WMMSE {n} sweep(s)', V, (time.perf_counter()-t0)/Hr.shape[0]*1000)
say('\ndone')
