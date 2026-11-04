# Which WMMSE variant lands 5-10% above Sparse unfolding at high latency?
# K=30, paper protocol (hotspot ON, seed 42), 20 maps x 10 fades = 200 samples.
import json, sys, time
import torch
from cf_mimo.paths import PROJECT_ROOT as ROOT
from cf_mimo.evaluation import EvalConfig, generate_test_set
from cf_mimo.physics import cal_weighted_sum_rate, _mask_by_S_B, _per_ap_leq_norm_B
from cf_mimo.solvers import select_topk_association, wmmse_solver_fixedS_jt
from cf_mimo.baselines import mrt_beamforming_fixedS
from cf_mimo.training import build_user_weights_from_scaled_H, make_network_config, build_topk_batch
from cf_mimo.models.ska_du_entry import build_model as _build_sparse_unfolding

K, P_MAX, NOISE, NMAPS, FADES = 30, 0.2, 6.3e-14, 20, 10
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ITERS = (1, 2, 3, 5, 10, 20, 50, 100)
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
def wsr_all(V):  # V on DEV, returns mean alpha-WSR over the batch
    return cal_weighted_sum_rate(None, Hr, V, S, alpha=build_user_weights_from_scaled_H(Hs),
                                 noise_power=NOISE).sum(1).mean().item()
print(f'=== {B} samples ({NMAPS} maps x {FADES} fades), K={K}, hotspot ON, device={DEV} ===')
Vm = torch.stack([mrt_beamforming_fixedS(Hs[b].cpu(), S[b].cpu(), P_MAX) for b in range(B)]).to(DEV)
print(f'MRT (init)                     WSR {wsr_all(Vm):7.2f}')

# Sparse unfolding reference on the same samples
ck = torch.load(ROOT/'runs/as_dugnn_v2'/'run_1'/f'M50_K{K}'/'best.pt', map_location='cpu', weights_only=False)
A = ck['args'] if isinstance(ck['args'], dict) else json.loads(ck['args'])
class NS: pass
ns = NS(); ns.__dict__.update(A)
cfg = make_network_config(ns, K)
model = _build_sparse_unfolding(ns, cfg, torch.device('cpu'))
model.load_state_dict({k.replace('module.',''):v for k,v in ck['model_state_dict'].items()}, strict=False)
model.eval()
with torch.inference_mode():
    V_as = _per_ap_leq_norm_B(_mask_by_S_B(model(Hs.cpu(), S.cpu(), user_weights=build_user_weights_from_scaled_H(Hs.cpu()), return_aux=False), S.cpu()), P_MAX).to(DEV)
as_wsr = wsr_all(V_as)
print(f'Sparse unfolding                       WSR {as_wsr:7.2f}   <-- target band: {1.05*as_wsr:.1f} .. {1.10*as_wsr:.1f}')

VARIANTS = [
    ('seq  damping=1.0', dict(sweep_mode='sequential', damping=1.0)),
    ('par  damping=1.0', dict(sweep_mode='parallel',   damping=1.0)),
    ('seq  damping=0.5', dict(sweep_mode='sequential', damping=0.5)),
    ('seq  damping=0.3', dict(sweep_mode='sequential', damping=0.3)),
    ('seq  damping=0.1', dict(sweep_mode='sequential', damping=0.1)),
    ('par  damping=0.5', dict(sweep_mode='parallel',   damping=0.5)),
    ('par  damping=0.3', dict(sweep_mode='parallel',   damping=0.3)),
]
print(f'\n{"variant":18s}' + ''.join(f'{("it"+str(i)):>9}' for i in ITERS))
lo, hi = 1.05*as_wsr, 1.10*as_wsr
for name, kw in VARIANTS:
    traces = []
    t0 = time.time()
    for b in range(B):
        w = build_user_weights_from_scaled_H(Hs)[b]
        _, tr = wmmse_solver_fixedS_jt(Hs[b], S[b], P_MAX, 1.0, max_iter=max(ITERS),
                                       user_weights=w, V_init=Vm[b], return_trace=True, **kw)
        traces.append(tr)
    dt = (time.time()-t0)/B
    mean = [sum(t[i] for t in traces)/B for i in ITERS]
    row = ''.join(f'{v:9.2f}' for v in mean)
    hits = [i for i, v in zip(ITERS, mean) if lo <= v <= hi]
    print(f'{name:18s}{row}   {int(dt*1000)}ms/sample  in-band iters: {hits}')
