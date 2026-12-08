"""Fresh K=10 rate CDF evaluation and K=30 beam-power diagnostics.

Uses identical serving supports and the original WSR weights for all methods.
No minimum-rate constraint, power floor, or model change is introduced.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib,json,math,multiprocessing as mp,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch,cf_mimo
from cf_mimo.evaluation import EvalConfig,generate_test_set,make_base_cfg,load_all_models,sinr_metric
from cf_mimo.evaluation.heads import GPU_HEADS
from cf_mimo.evaluation.util import _get_noise_power,_prepare_weights,build_topk_association_batch
from cf_mimo.physics import gen_model
from cf_mimo.solvers import grwmmse_solver_fixedS,wmmse_solver_fixedS_jt

ORDER=['WMMSE (100 iters)','G-R-WMMSE (100 iters)','DeepFP-CF','SKA-DU']
FIELDS=['rate_bps_hz','tx_power_w','tx_power_share','desired_over_noise','interference_over_noise','sinr_float64','serving_aps']
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init_worker():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)


def diagnostics(h,v,s,a,noise):
    if h.ndim==3: h,v,s,a=h[None],v[None],s[None],a[None]
    assert torch.isfinite(v).all()
    assert float((v*(1-s.unsqueeze(2))).abs().max())<1e-7
    power_ap=v.abs().square().sum((2,3))
    assert float(power_ap.max())<=.2*(1+1e-5)
    # The first column uses exactly the existing SINR metric and precision.
    sinr=sinr_metric(None,h,v,s,a,noise)
    rate=torch.log2(1+sinr.double())
    hc=h.to(torch.complex128).flatten(1,2)
    vc=v.to(torch.complex128).flatten(1,2)
    g=hc.mH@vc
    desired=g.diagonal(dim1=-2,dim2=-1).abs().square()
    interference=(g.abs().square().sum(-1)-desired).clamp_min(0)
    sinr64=desired/(interference+noise)
    p=v.to(torch.complex128).abs().square().sum((1,2))
    share=p/p.sum(1,keepdim=True).clamp_min(1e-30)
    values=torch.stack([rate,p,share,desired/noise,interference/noise,sinr64,s.sum(1)],dim=-1)
    assert torch.isfinite(values).all() and (values>=0).all()
    return values.detach().cpu().numpy(),float(power_ap.max())


def solve(task):
    k,sid,hn,sn,an,noise=task
    h=torch.from_numpy(hn).to(torch.complex128);s=torch.from_numpy(sn).float();a=torch.from_numpy(an).double()
    values=[];iterations=[];powers=[]
    with torch.inference_mode():
        for label in ORDER[:2]:
            kw=dict(H=h,S=s,P_max=.2,noise=noise,max_iter=100,user_weights=a,V_init=None,delta=1e-6,return_trace=True)
            if label.startswith('G-'):
                v,trace=grwmmse_solver_fixedS(**kw,mode='parallel',beta=.7,beta_decay=.1,rho_tilde=None)
            else: v,trace=wmmse_solver_fixedS_jt(**kw)
            value,power=diagnostics(h,v,s,a,noise)
            values.append(value[0]);iterations.append(len(trace)-1);powers.append(power)
    return k,sid,np.stack(values),np.array(iterations),np.array(powers)


def save_atomic(path,**arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    tmp.replace(path)


def validate_wsr(k,name,rates,alpha):
    folder='deepfp_cf_allK' if name=='DeepFP-CF' else 'baseline_v3'
    label={'SKA-DU':'TopK Association + AS-DUGNN','DeepFP-CF':'TopK Association + DeepFP-CF',
           ORDER[0]:'TopK Association + WMMSE',ORDER[1]:'TopK Association + G-R-WMMSE'}[name]
    data=pd.read_csv(ROOT/'compare/results'/folder/'detailed_wsr_per_sample_allK.csv')
    n=len(rates); old=data[data.K.eq(k)&data.Algorithm.eq(label)&data.sample_id.lt(n)].sort_values('sample_id')
    assert len(old)==n and np.array_equal(old.sample_id,np.arange(n))
    actual=(rates*alpha).sum(1);error=np.abs(actual-old.WSR.to_numpy())
    info={'mean_wsr':float(actual.mean()),'old_detail_mean':float(old.WSR.mean()),'max_sample_difference':float(error.max())}
    if name==ORDER[1] and k==10:
        # Historical detail rows at K=10 may still use the pre-correction schedule.
        # Record that discrepancy, and compare the full run to the published summary.
        summary=pd.read_csv(ROOT/'compare/results/baseline_v3/comparison_metrics_all_K.csv')
        row=summary[summary.K.eq(k)&summary.Algorithm.eq(label)]
        info['published_summary_mean']=float(row['Mean WSR'].iloc[0])
        if n==1000: assert abs(actual.mean()-info['published_summary_mean'])<.015
    else: assert error.max()<2e-3,(k,name,info)
    print('[check]',k,name,json.dumps(info),flush=True)
    return info


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cases',nargs='+',default=['30:10','10:100'],help='K:num_maps; always ten fades per map')
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--output',required=True)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1)
    assert Path(cf_mimo.__file__).resolve().is_relative_to(ROOT/'src')
    cases={int(x.split(':')[0]):int(x.split(':')[1]) for x in args.cases}
    out=ROOT/args.output;previous=None
    if args.resume:
        previous=json.loads((out/'manifest.json').read_text());assert 'finished_utc' not in previous
        assert previous['cases']=={str(k):v for k,v in cases.items()}
        for rel,h in previous['file_sha256'].items():assert digest(ROOT/rel)==h
    else:out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();device=torch.device('cuda')
    files=[Path(__file__),ROOT/'src/cf_mimo/solvers/wmmse.py',ROOT/'src/cf_mimo/solvers/association.py',
           ROOT/'src/cf_mimo/evaluation/datasets.py',ROOT/'src/cf_mimo/evaluation/heads.py',ROOT/'src/cf_mimo/evaluation/util.py']
    for k in cases:
        files.extend([ROOT/f'runs/{kind}/run_1/M50_K{k}/best.pt' for kind in ['as_dugnn_v2','deepfp_cf']])
    meta={'started_utc':datetime.now(timezone.utc).isoformat(),'cases':cases,
          'code_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
          'package_path':cf_mimo.__file__,'torch_version':torch.__version__,
          'file_sha256':{str(f.relative_to(ROOT)):digest(f) for f in files},
          'protocol':{'M':50,'N':4,'seed':42,'fades_per_map':10,'AP_limit':8,'UE_limit':4,
                      'P_max':.2,'hotspot':True,'weights':'original inverse sqrt channel energy',
                      'solver_budget':100,'workers':args.workers,'threads_per_worker':1,
                      'no_minimum_rate_constraint':True,'all_methods_freshly_evaluated':True},
          'diagnostics':{'near_zero_rate':'rate < 1e-6 bps/Hz',
                         'negligible_beam':'user transmit power / total network transmit power < 1e-8',
                         'exact_zero_beam':'user transmit power == 0',
                         'fields':FIELDS}}
    if previous:meta['previous_attempt']=previous
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    tasks=[];storage={}
    from cf_mimo.evaluation.checkpoints import _select_state_dict
    with torch.inference_mode():
        for k,maps in cases.items():
            dest=out/f'K{k}';dest.mkdir(exist_ok=args.resume);(dest/'checkpoints').mkdir(exist_ok=args.resume)
            cfg=EvalConfig(K_list=[k],num_maps=maps,algorithms=['topk_ska_du','topk_deepfp_cf'])
            cfg.root_sparse_unfolding=str(ROOT/'runs/as_dugnn_v2');cfg.root_deepfp_cf=str(ROOT/'runs/deepfp_cf')
            models=load_all_models(cfg,f'M50_K{k}',gen_model(make_base_cfg(cfg,k)),device)
            raw=torch.load(ROOT/f'runs/deepfp_cf/run_1/M50_K{k}/best.pt',map_location='cpu',weights_only=False)
            models['deepfp_cf'].load_state_dict(_select_state_dict(raw),strict=True)
            learned={name:[] for name in ORDER[2:]};alphas=[];channel_hash=hashlib.sha256()
            for mi in range(maps):
                cf,h=generate_test_set(cfg,k,mi);noise=_get_noise_power(cf)
                scale=1.0/math.sqrt(noise)
                s=build_topk_association_batch(h,cf);a=_prepare_weights(h*scale);alphas.append(a.numpy())
                channel_hash.update(h.numpy().tobytes())
                hg=h.to(device);sg=s.to(device)
                ctx={'cf':cf,'cfg':cfg,'device':device,'models':models,'H_gpu':hg,
                     'H_scaled':(hg*scale).to(torch.complex64),'wB_gpu':a.to(device),
                     'wB_cpu':a,'real_noise':noise,'cache':{}}
                for name,head in [('SKA-DU','ska_du'),('DeepFP-CF','deepfp_cf')]:
                    v=GPU_HEADS[head](ctx,sg)
                    value,_=diagnostics(hg,v,sg,a.to(device),noise);learned[name].append(value)
                for j in range(10):tasks.append((k,mi*10+j,h[j].numpy(),s[j].numpy(),a[j].numpy(),noise))
            alpha=np.concatenate(alphas).astype(float)
            vals={name:np.concatenate(v) for name,v in learned.items()}
            for name,val in vals.items():validate_wsr(k,name,val[:,:,0],alpha)
            save_atomic(dest/'learned.npz',alpha=alpha,**vals)
            storage[k]={'alpha':alpha,'values':vals,'channel_sha256':channel_hash.hexdigest()}
            print(f'[learned] K={k}: {maps*10} samples',flush=True)
    pending=[];completed=0
    for task in tasks:
        k,sid,*_=task;p=out/f'K{k}/checkpoints/{sid:04d}.npz'
        if p.exists():
            with np.load(p) as z:assert z['values'].shape==(2,k,len(FIELDS)) and np.isfinite(z['values']).all()
            completed+=1
        else:pending.append(task)
    print(f'[solvers] {completed} existing, {len(pending)} pending sample pairs',flush=True)
    with mp.get_context('spawn').Pool(args.workers,initializer=init_worker) as pool:
        for k,sid,values,it,power in pool.imap_unordered(solve,pending,chunksize=1):
            save_atomic(out/f'K{k}/checkpoints/{sid:04d}.npz',values=values,iterations=it,max_ap_power=power)
            completed+=1
            if completed%20==0 or completed==len(tasks):
                record={'completed':completed,'total':len(tasks),'elapsed_seconds':time.perf_counter()-start,'latest_K':k}
                print('[progress]',json.dumps(record),flush=True)
                (out/'progress.json').write_text(json.dumps(record))
    meta['results']={}
    for k,rec in storage.items():
        n=len(rec['alpha']);dest=out/f'K{k}';sol=[];its=[]
        for sid in range(n):
            with np.load(dest/f'checkpoints/{sid:04d}.npz') as z:sol.append(z['values']);its.append(z['iterations'])
        sol=np.stack(sol);its=np.stack(its)
        for i,name in enumerate(ORDER[:2]):rec['values'][name]=sol[:,i]
        frames=[];checks={}
        for name,val in rec['values'].items():
            checks[name]=validate_wsr(k,name,val[:,:,0],rec['alpha'])
            frame=pd.DataFrame(val.reshape(-1,len(FIELDS)),columns=FIELDS)
            frame.insert(0,'algorithm',name);frame.insert(0,'user_idx',np.tile(np.arange(k),n))
            frame.insert(0,'fade_idx',np.repeat(np.arange(n)%10,k));frame.insert(0,'map_idx',np.repeat(np.arange(n)//10,k))
            frame.insert(0,'sample_id',np.repeat(np.arange(n),k));frame['alpha']=rec['alpha'].ravel();frames.append(frame)
        df=pd.concat(frames,ignore_index=True);df.to_csv(dest/f'per_user_rates_K{k}.csv',index=False)
        stats=[]
        for name,g in df.groupby('algorithm'):
            served=g.serving_aps.gt(0);low=g.rate_bps_hz.lt(1e-6);off=g.tx_power_share.lt(1e-8)
            stats.append({'algorithm':name,'users':len(g),'no_serving_AP':int((~served).sum()),
                          'near_zero_rate':int(low.sum()),'served_near_zero_rate':int((served&low).sum()),
                          'served_near_zero_negligible_beam':int((served&low&off).sum()),
                          'served_near_zero_exact_zero_beam':int((served&low&g.tx_power_w.eq(0)).sum()),
                          'p5':float(g.rate_bps_hz.quantile(.05)),'p10':float(g.rate_bps_hz.quantile(.1))})
        pd.DataFrame(stats).to_csv(dest/'beam_diagnostics_summary.csv',index=False)
        meta['results'][k]={'channels_sha256':rec['channel_sha256'],'validation':checks,
                           'iteration_min':its.min(0).tolist(),'iteration_max':its.max(0).tolist(),
                           'data_sha256':digest(dest/f'per_user_rates_K{k}.csv'),'diagnostics':stats}
    meta['finished_utc']=datetime.now(timezone.utc).isoformat();meta['elapsed_seconds']=time.perf_counter()-start
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print('[DONE]',out,flush=True)


if __name__=='__main__':mp.freeze_support();main()
