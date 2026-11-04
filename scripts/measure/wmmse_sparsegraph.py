# Exact solver restricted to the SAME graph Sparse unfolding uses.
#   H_graph[m,:,k] = h_{m,k} if (m,k) in E else 0     (E = serving U topC_h U topC_eff)
# The solver then designs against that approximate interference model, while the
# WSR is always evaluated on the TRUE channel.  K=30, paper protocol.
import json, sys, time
import torch
from cf_mimo.paths import PROJECT_ROOT as ROOT
from cf_mimo.evaluation import EvalConfig, generate_test_set
from cf_mimo.physics import gen_channel, cal_weighted_sum_rate, _mask_by_S_B, _per_ap_leq_norm_B
from cf_mimo.solvers import select_topk_association, wmmse_solver_fixedS_jt
from cf_mimo.baselines import mrt_beamforming_fixedS
from cf_mimo.physics import NetWorkConfig, gen_model
from cf_mimo.training import build_user_weights_from_scaled_H, make_network_config
from cf_mimo.models.ska_du_entry import build_model as _build_sparse_unfolding

K, P_MAX, NOISE, NMAPS, FADES = 30, 0.2, 6.3e-14, 20, 10
ITERS = (1, 2, 5, 10, 20, 50, 100)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ecfg = EvalConfig(K_list=[K], use_hotspot=True, seed=42, M=50, N=4, P_max=P_MAX,
                  AP_limit=8, UE_limit=4, area_size=650.0, min_ap_distance=20.0,
                  num_hotspots=3, hotspot_radius=50.0, hotspot_ratio=0.8, test_size=FADES)
Hr, S = [], []
for m in range(NMAPS):
    _, Hm = generate_test_set(ecfg, K, m)
    for b in range(Hm.shape[0]):
        Hr.append(Hm[b]); S.append(select_topk_association(Hm[b], 8, 4))
Hr = torch.stack(Hr).to(DEV); S = torch.stack(S).float().to(DEV)
Hs = (Hr*(1.0/(NOISE**0.5))).to(torch.complex64)
B = Hr.shape[0]
w = build_user_weights_from_scaled_H(Hs)
def true_wsr(V): return cal_weighted_sum_rate(None,Hr,V,S,alpha=w,noise_power=NOISE).sum(1).mean().item()

# --- Sparse unfolding reference + its graph ---
ck = torch.load(ROOT/'runs/as_dugnn_v2'/'run_1'/f'M50_K{K}'/'best.pt', map_location='cpu', weights_only=False)
A = ck['args'] if isinstance(ck['args'], dict) else json.loads(ck['args'])
class NS: pass
ns = NS(); ns.__dict__.update(A)
cfg = make_network_config(ns, K)
model = _build_sparse_unfolding(ns, cfg, torch.device('cpu'))
model.load_state_dict({k.replace('module.',''):v for k,v in ck['model_state_dict'].items()}, strict=False)
model.eval()
V_mrt = torch.stack([mrt_beamforming_fixedS(Hs[b].cpu(), S[b].cpu(), P_MAX) for b in range(B)]).to(DEV)
with torch.inference_mode():
    V_as = _per_ap_leq_norm_B(_mask_by_S_B(model(Hs.cpu(), S.cpu(), user_weights=w.cpu(), return_aux=False), S.cpu()), P_MAX).to(DEV)
    edge = model._dynamic_edge_mask(Hs, V_mrt, S)          # [B,M,K] bool, the network's graph
edges_per_ue = edge.float().sum(dim=1).mean().item()
serving_per_ue = S.sum(dim=1).mean().item()
print(f'=== {B} samples, K={K}, hotspot ON ===')
print(f'MRT                  WSR {true_wsr(V_mrt):7.2f}')
print(f'Sparse unfolding             WSR {true_wsr(V_as):7.2f}   (its graph: {edges_per_ue:.2f} edges/UE, serving {serving_per_ue:.2f})')
lo, hi = 1.05*true_wsr(V_as), 1.10*true_wsr(V_as)
print(f'target band (5-10% above Sparse unfolding): {lo:.1f} .. {hi:.1f}\n')
H_graph = (Hs * edge.unsqueeze(2)).contiguous()
print(f'{"solver":26s}' + ''.join(f'{("it"+str(i)):>9}' for i in ITERS) + '   time/sample')
for tag, Huse in (('full graph', Hs), ('Sparse unfolding graph', H_graph)):
    traces, t0 = [], time.time()
    for b in range(B):
        _, tr = wmmse_solver_fixedS_jt(Huse[b], S[b], P_MAX, 1.0, max_iter=max(ITERS),
                                       user_weights=w[b], V_init=V_mrt[b], return_trace=True)
        traces.append(tr)
    dt = (time.time()-t0)/B
    mean = [sum(t[i] for t in traces)/B for i in ITERS]
    print(f'{tag:26s}' + ''.join(f'{v:9.2f}' for v in mean) + f'   {dt*1000:7.1f} ms')
# sanity: what the sparse solver believes vs what it truly achieves (sample 0)
V_sp = wmmse_solver_fixedS_jt(H_graph[0], S[0], P_MAX, 1.0, max_iter=100,
                              user_weights=w[0], V_init=V_mrt[0], return_trace=True)
_, tr_s = V_sp
_, tr_f = wmmse_solver_fixedS_jt(Hs[0], S[0], P_MAX, 1.0, max_iter=100,
                                 user_weights=w[0], V_init=V_mrt[0], return_trace=True)
true_sp = cal_weighted_sum_rate(None, Hr[:1], tr_s[0]*0 + V_sp[0].unsqueeze(0), S[:1],
                                alpha=w[:1], noise_power=NOISE).sum().item()
print(f'\nsample 0: sparse solver internal trace {tr_s[-1][-1]:.1f} (its model) vs full {tr_f[-1]:.1f}')
print(f'sample 0: true-channel WSR of the sparse solution {true_sp:.2f}')
