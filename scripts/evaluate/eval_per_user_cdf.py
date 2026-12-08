"""Reproduce the K=30 paper test set and export unweighted per-user rates.

Fresh inference for the two learned checkpoints; fresh corrected G-R-WMMSE.
The unchanged serial WMMSE SINRs are reused only after every reconstructed
sample WSR agrees with the canonical paper CSV. Results are never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd
import torch
import cf_mimo
from cf_mimo.evaluation import (
    EvalConfig, generate_test_set, make_base_cfg, load_all_models,
    eval_all_metrics, sinr_metric,
)
from cf_mimo.evaluation.util import (
    _get_noise_power, _prepare_weights, build_topk_association_batch,
)
from cf_mimo.physics import gen_model
from cf_mimo.solvers import grwmmse_solver_fixedS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def solve_gr(task):
    sid, hn, sn, an, noise = task
    h = torch.from_numpy(hn).to(torch.complex128)
    s = torch.from_numpy(sn).float()
    a = torch.from_numpy(an).double()
    with torch.inference_mode():
        v, trace = grwmmse_solver_fixedS(
            H=h, S=s, P_max=.2, noise=noise, max_iter=100,
            user_weights=a, V_init=None, delta=1e-6, rho_tilde=None,
            mode='parallel', beta=.7, beta_decay=.1, return_trace=True,
        )
        assert torch.isfinite(v).all(), f'Nonfinite beamformer at {sid}'
        power = v.abs().square().sum(dim=(1, 2))
        assert float(power.max()) <= .2 * (1 + 1e-6), f'Power violation at {sid}'
        assert float((v * (1 - s.unsqueeze(1))).abs().max()) <= 1e-10
        sinr = sinr_metric(None, h[None], v[None], s[None], a[None], noise)[0]
        rates = torch.log2(1 + sinr).numpy()
        assert np.isfinite(rates).all() and (rates >= 0).all()
    return sid, rates, len(trace) - 1, float(power.max())


def canonical_wsr(folder, label, n):
    df = pd.read_csv(ROOT / 'compare/results' / folder / 'detailed_wsr_per_sample_allK.csv')
    df = df[df.K.eq(30) & df.Algorithm.eq(label) & df.sample_id.lt(n)]
    df = df.sort_values('sample_id')
    assert len(df) == n and np.array_equal(df.sample_id, np.arange(n))
    return df.WSR.to_numpy(float)


def audit_rates(name, rates, alpha, expected, tolerance=2e-3):
    assert rates.shape == alpha.shape and np.isfinite(rates).all()
    assert (rates >= 0).all()
    actual = (rates * alpha).sum(1)
    error = np.abs(actual - expected)
    print(f'[check] {name}: WSR={actual.mean():.8f}; max sample error={error.max():.8g}', flush=True)
    assert error.max() <= tolerance, f'{name} differs from canonical WSR: {error.max()}'
    return {'mean_wsr': float(actual.mean()), 'canonical_mean_wsr': float(expected.mean()),
            'max_abs_sample_wsr_error': float(error.max()), 'tolerance': tolerance}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-maps', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert Path(cf_mimo.__file__).resolve().is_relative_to(ROOT / 'src')
    assert 1 <= args.num_maps <= 100
    out = (ROOT / args.output).resolve()
    previous = None
    if args.resume:
        previous = json.loads((out/'manifest.json').read_text())
        assert 'finished_utc' not in previous and not (out/'per_user_rates_K30.csv').exists()
        assert previous['protocol']['maps'] == args.num_maps
        for rel,digest in previous['checkpoint_sha256'].items():
            assert sha256(ROOT/rel)==digest, f'Checkpoint changed: {rel}'
        for rel,digest in previous['source_sha256'].items():
            if rel != str(Path(__file__).relative_to(ROOT)):
                assert sha256(ROOT/rel)==digest, f'Source changed: {rel}'
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'gr_checkpoints').mkdir()
    start = time.perf_counter()
    cfg = EvalConfig(num_maps=args.num_maps, test_size=10, seed=42,
                     algorithms=['topk_ska_du', 'topk_deepfp_cf'])
    cfg.root_sparse_unfolding = str(ROOT / 'runs/as_dugnn_v2')
    cfg.root_deepfp_cf = str(ROOT / 'runs/deepfp_cf')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoints = [ROOT / 'runs/as_dugnn_v2/run_1/M50_K30/best.pt',
                   ROOT / 'runs/deepfp_cf/run_1/M50_K30/best.pt']
    sources = [ROOT / 'src/cf_mimo/solvers/wmmse.py',
               ROOT / 'src/cf_mimo/evaluation/datasets.py',
               ROOT / 'src/cf_mimo/evaluation/util.py',
               ROOT / 'src/cf_mimo/evaluation/heads.py',
               ROOT / 'compare/results/baseline_v3/detailed_sinr_per_user_allK.csv',
               ROOT / 'compare/results/baseline_v3/detailed_wsr_per_sample_allK.csv',
               ROOT / 'compare/results/deepfp_cf_allK/detailed_wsr_per_sample_allK.csv',
               Path(__file__)]
    manifest = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'package_path': str(Path(cf_mimo.__file__).resolve()),
        'torch_version': torch.__version__, 'python_version': sys.version,
        'device': str(device), 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'protocol': {'M':50,'N':4,'K':30,'maps':args.num_maps,'fades_per_map':10,
                     'test_seed':42,'AP_limit':8,'UE_limit':4,'P_max':.2,
                     'use_hotspot':True,'area_size':650,'hotspot_ratio':.8,
                     'num_hotspots':3,'hotspot_radius':50,'min_ap_distance':20,
                     'metric':'unweighted per-user log2(1+SINR), bps/Hz',
                     'association':'same channel-based TopK association for every method',
                     'weights':'existing _prepare_weights; inverse sqrt channel energy, mean 1',
                     'grwmmse':'current parallel implementation, 100 iteration budget, beta=.7, beta_decay=.1, delta=1e-6',
                     'workers':args.workers,'worker_threads':1},
        'checkpoint_sha256': {str(p.relative_to(ROOT)):sha256(p) for p in checkpoints},
        'source_sha256': {str(p.relative_to(ROOT)):sha256(p) for p in sources},
        'origins': {'SKA-DU':'fresh checkpoint inference','DeepFP-CF':'fresh checkpoint inference',
                    'G-R-WMMSE (100 iters)':'fresh solve; old SINR CSV rejected as stale',
                    'WMMSE (100 iters)':'reused canonical SINR; each sample WSR audited'},
    }
    if previous:
        manifest['previous_attempt'] = previous
        manifest['resumed_utc'] = datetime.now(timezone.utc).isoformat()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    models = load_all_models(cfg, 'M50_K30', gen_model(make_base_cfg(cfg,30)), device)
    assert models['ska_du'] is not None and models['deepfp_cf'] is not None
    # Independently require strict DeepFP state matching as its default loader is permissive.
    from cf_mimo.evaluation.checkpoints import _select_state_dict
    raw = torch.load(checkpoints[1], map_location='cpu', weights_only=False)
    models['deepfp_cf'].load_state_dict(_select_state_dict(raw), strict=True)
    rates = {'SKA-DU':[], 'DeepFP-CF':[]}
    alpha_list, tasks = [], []
    channel_hash, support_hash = hashlib.sha256(), hashlib.sha256()
    with torch.inference_mode():
        for m in range(args.num_maps):
            cf,h = generate_test_set(cfg,30,m)
            noise = _get_noise_power(cf)
            a = _prepare_weights(h / math.sqrt(noise))
            s = build_topk_association_batch(h,cf)
            channel_hash.update(h.numpy().tobytes()); support_hash.update(s.numpy().tobytes())
            alpha_list.append(a.numpy().astype(float))
            results,_ = eval_all_metrics(cf,h,models,cfg,device,None,sinr_metric)
            for label,sinr in results.items():
                name = label.replace('TopK Association + ','')
                rates[name].append(np.log2(1 + sinr.numpy().astype(float)))
            for j in range(10):
                tasks.append((m*10+j,h[j].numpy(),s[j].numpy(),a[j].numpy(),noise))
            if (m+1)%10==0 or m+1==args.num_maps:
                print(f'[inference] maps={m+1}/{args.num_maps}; elapsed={time.perf_counter()-start:.1f}s',flush=True)
    alpha = np.concatenate(alpha_list)
    rates = {k:np.concatenate(v) for k,v in rates.items()}
    n = len(alpha)
    validation = {}
    validation['SKA-DU'] = audit_rates('SKA-DU',rates['SKA-DU'],alpha,canonical_wsr('baseline_v3','TopK Association + AS-DUGNN',n))
    validation['DeepFP-CF'] = audit_rates('DeepFP-CF',rates['DeepFP-CF'],alpha,canonical_wsr('deepfp_cf_allK','TopK Association + DeepFP-CF',n))
    old = pd.read_csv(ROOT / 'compare/results/baseline_v3/detailed_sinr_per_user_allK.csv')
    old = old[old.K.eq(30)&old.sample_id.lt(n)]
    for source_name,target in [('TopK Association + WMMSE','WMMSE (100 iters)'),
                               ('TopK Association + G-R-WMMSE','stale_gr')]:
        g=old[old.Algorithm.eq(source_name)].sort_values(['sample_id','user_idx'])
        assert len(g)==n*30 and not g.duplicated(['sample_id','user_idx']).any()
        assert np.array_equal(g.sample_id,np.repeat(np.arange(n),30))
        assert np.array_equal(g.user_idx,np.tile(np.arange(30),n))
        r=np.log2(1+g.SINR.to_numpy(float)).reshape(n,30)
        if target=='stale_gr':
            manifest['rejected_old_gr_wsr']=float((r*alpha).sum(1).mean())
        else:
            rates[target]=r
            validation[target]=audit_rates(target,r,alpha,canonical_wsr('baseline_v3',source_name,n))
    np.savez_compressed(out/'learned_and_serial_rates.npz',alpha=alpha,**rates)
    print(f'[solver] starting corrected G-R-WMMSE on {n} samples, {args.workers} workers',flush=True)
    gr=np.full((n,30),np.nan)
    iterations=np.zeros(n,dtype=int)
    max_power=np.zeros(n)
    completed=0
    for path in sorted((out/'gr_checkpoints').glob('*.npz')):
        sid=int(path.stem)
        assert 0<=sid<n
        with np.load(path) as saved:
            r=saved['rates']
            assert r.shape==(30,) and np.isfinite(r).all() and (r>=0).all()
            gr[sid]=r; iterations[sid]=int(saved['iterations']); max_power[sid]=float(saved['max_power'])
        completed+=1
    pending=[task for task in tasks if not np.isfinite(gr[task[0]]).all()]
    if completed:
        expected=canonical_wsr('baseline_v3','TopK Association + G-R-WMMSE',n)
        done=np.isfinite(gr).all(axis=1)
        assert np.max(np.abs((gr[done]*alpha[done]).sum(1)-expected[done]))<=2e-3
        print(f'[resume] kept {completed}/{n} verified samples; {len(pending)} remain',flush=True)
    with mp.get_context('spawn').Pool(args.workers,initializer=worker_init) as pool:
        for sid,r,it,power in pool.imap_unordered(solve_gr,pending,chunksize=1):
            gr[sid]=r; iterations[sid]=it; max_power[sid]=power
            np.savez_compressed(out/'gr_checkpoints'/f'{sid:04d}.npz',rates=r,iterations=it,max_power=power)
            completed+=1
            if completed%25==0 or completed==n:
                print(f'[solver] {completed}/{n}; elapsed={time.perf_counter()-start:.1f}s',flush=True)
                (out/'progress.json').write_text(json.dumps({'completed':completed,'total':n,'elapsed_seconds':time.perf_counter()-start}))
    label='G-R-WMMSE (100 iters)'
    rates[label]=gr
    validation[label]=audit_rates(label,gr,alpha,canonical_wsr('baseline_v3','TopK Association + G-R-WMMSE',n),tolerance=2e-3)
    frames=[]
    for name,r in rates.items():
        frames.append(pd.DataFrame({'sample_id':np.repeat(np.arange(n),30),
            'map_idx':np.repeat(np.arange(n)//10,30),'fade_idx':np.repeat(np.arange(n)%10,30),
            'user_idx':np.tile(np.arange(30),n),'algorithm':name,
            'alpha':alpha.ravel(),'rate_bps_hz':r.ravel()}))
    df=pd.concat(frames,ignore_index=True)
    assert len(df)==n*30*4 and not df.duplicated(['sample_id','user_idx','algorithm']).any()
    df.to_csv(out/'per_user_rates_K30.csv',index=False)
    manifest.update({'finished_utc':datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds':time.perf_counter()-start,'channels_sha256':channel_hash.hexdigest(),
        'serving_support_sha256':support_hash.hexdigest(),'validation':validation,
        'gr_iterations_min':int(iterations.min()),'gr_iterations_max':int(iterations.max()),
        'gr_max_ap_power':float(max_power.max()),'per_user_rows':len(df),
        'output_sha256':sha256(out/'per_user_rates_K30.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('[DONE]',out,flush=True)


if __name__=='__main__':
    mp.freeze_support()
    main()
