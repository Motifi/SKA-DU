"""Paired imperfect-CSI, transfer, matched training and slow-association panels."""
import argparse
import math
from argparse import Namespace

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step3 import (
    C, ERROR_SEED, LEVELS, OUT, baseline, digest, panel, read, read_json, ska, store,
    summarize, validate, _prepare_weights, sha,
)
from cf_mimo.evaluation.supplement import head, check_and_score
from cf_mimo.models.supplement import build_variant
from cf_mimo.physics import cal_weighted_sum_rate
from cf_mimo.physics.estimation import estimate, moments, topk_gain, slow_weights
from cf_mimo.solvers.centralized import centralized

if __package__:
    from .imperfect_csi_wmmse_baselines import grwmmse_parallel_batched, wmmse_jt_batched
else:
    from imperfect_csi_wmmse_baselines import grwmmse_parallel_batched, wmmse_jt_batched

CLASSIC=("gr100","wmmse5","pmmse")
ZERO=("ska30","deepfp","gat",*CLASSIC)
LARGE=("ska50","ska50_dense","ska30","ska30_dense","gr100","pmmse","deepfp","gat")
SLOW=("ska30","wmmse100","gr100","deepfp","gat","pmmse")


def trained(key,cf,device):
    root=OUT/f"runs/{key}"
    ck=root/"best.pt"
    if sha(ck)!=read_json(root/"finished.json")["sha256"]:
        raise ValueError(key)
    raw=torch.load(ck,map_location="cpu",weights_only=False)
    model=build_variant(Namespace(**raw["args"]),cf,device)
    model.load_state_dict(raw["model_state_dict"],strict=True)
    return model.eval()


def model_for(key,cf,device):
    if key in ("L4", "L5"):
        return ska(cf,int(key[1:]),30,device)
    if key=="deepfp_deep":
        from cf_mimo.models.deepfp_cf import DeepFP_CF
        root=OUT/"runs/deepfp_deep"
        info=read_json(root/"finished.json")
        path=root/"run_1/M50_K30/best.pt"
        if sha(path)!=info["sha256"]:
            raise ValueError(path)
        raw=torch.load(path,map_location="cpu",weights_only=False)
        model=DeepFP_CF(N=4,n_layers=info["depth"],hidden_size=64,init_mode="mrt",noise_power=1.)
        model.load_state_dict(raw["model_state_dict"],strict=True)
        return model.to(device).eval()
    if key.startswith("ska"):
        src=int(key[3:5])
        return ska(cf,10,src,device,cf.M if key.endswith("dense") else C)
    if key in ("gat","deepfp","deepfp_large"):
        return baseline(key,50 if cf.M==100 else 30,device)
    if key in ("ft","l4_sparse","l4_dense"):
        return trained(key,cf,device)
    return None


def forward(key,model,x,s,a,cf,policy):
    if key in ("gr100","wmmse5","wmmse100"):
        fn=grwmmse_parallel_batched if key=="gr100" else wmmse_jt_batched
        return fn(x.cdouble(),s,cf.P_max,1.,5 if key=="wmmse5" else 100,
                  user_weights=a.double(),delta=1e-6,eigh_impl="real8")[0]
    if key in ("pmmse","rzf"):
        return centralized(x.cdouble(),s,a.double(),cf.P_max,key,policy[key],cf.AP_limit)
    return head("deepfp" if key=="deepfp_deep" else key,model,x,s,a,cf.P_max)


def noise_panel(h,beta,db):
    if db==0:
        return h
    g=torch.Generator().manual_seed(ERROR_SEED)
    z=torch.randn(h.shape,generator=g,dtype=torch.complex128)
    eta=10**(db/10)
    est=estimate(h.cdouble(),beta.double(),eta,z)
    raw=moments(h.cdouble(),est)
    scale=beta.double().unsqueeze(2).sqrt()
    standardized=moments(h/scale,est/scale)
    store(f"3b/diagnostics/{db}.json",dict(db=db,eta=eta,seed=ERROR_SEED,
          raw=raw,standardized=standardized,innovation=digest(z),
          raw_relative_deviation=abs(raw["mean_ratio"]/eta-1),
          standardized_relative_deviation=abs(standardized["mean_ratio"]/eta-1)))
    return est.cfloat()


def inputs_for(data,scenario):
    cf,h,s,a,beta,geometry=data
    scale=1/math.sqrt(cf.noise_power)
    if scenario.startswith("nmse"):
        db=int(scenario[4:])
        est=noise_panel(h,beta,db)
        mask=topk_gain(est.abs().square().sum(2),cf.AP_limit,cf.UE_limit)
        weights=_prepare_weights(est*scale)
        if not db:
            torch.testing.assert_close(s,mask,rtol=0,atol=0)
            torch.testing.assert_close(a,weights,rtol=0,atol=0)
        return est,mask,weights,a
    if scenario.startswith(("beta","geometry")):
        gain=geometry if scenario.startswith("geometry") else beta
        mask=topk_gain(gain,cf.AP_limit,cf.UE_limit)
        weights=slow_weights(gain,cf.N,cf.noise_power) if scenario.endswith("_both") else a
        return h,mask,weights,weights
    return h,s,a,a


@torch.inference_mode()
def evaluate(key,model,cf,h,instant,est,s,w,target,scenario):
    policy=read_json(OUT/"3a/policy.json")["selected"]
    scale=1/math.sqrt(cf.noise_power)
    chunk=32 if scenario.startswith("nmse") else 10
    if key in ("wmmse5","wmmse100"):
        chunk=1000
    elif key=="gr100":
        chunk=250 if cf.M==50 else 50
    elif key in ("pmmse","rzf"):
        chunk=32
    rows=[]
    for start in range(0,len(h),chunk):
        hh,aa,ee,ss,ww,tt=[t[start:start+chunk].cuda() for t in (h,instant,est,s,w,target)]
        x=ee*scale
        if key in ("pmmse","rzf","gr100","wmmse100","wmmse5"):
            x=ee.cdouble()*scale
        v=forward(key,model,x,ss,ww,cf,policy)
        p,leak=validate(cf,v,ss)
        def score(alpha):
            if scenario.startswith("nmse"):
                return cal_weighted_sum_rate(cf,hh.to(v.dtype)*scale,v,ss,alpha=alpha,noise_power=1.).sum(1).double()
            return check_and_score(cf,hh.to(v.dtype),ss,alpha.double(),v)[0]
        y=score(tt)
        true_y=score(aa) if scenario.endswith("_both") else y
        if not torch.isfinite(y).all() or y.min()<0:
            raise ValueError(key)
        # Learned message graph, dense FP/GR coupling, and the local P-MMSE
        # AP set are not equivalent. Also report physical serving degree.
        if model is not None and hasattr(model,"last_edge_mask"):
            mask=model.last_edge_mask.bool()
            if (ss.bool() & ~mask).any():
                raise ValueError("Dropped serving edge")
            edge=mask.sum((1,2)).double()/cf.K
        elif key=="pmmse":
            edge=ss.sum((1,2)).double()/cf.K
        else:
            edge=torch.full_like(y,float(cf.M))
        rows.append(torch.stack((y,true_y,p,leak,ss.sum((1,2)).double()/cf.K,edge),1).cpu().numpy())
    df=pd.DataFrame(np.concatenate(rows),columns=["wsr","wsr_instant_alpha","power","leakage",
                                                 "serving_per_ue","edges_per_ue"])
    sid=np.arange(len(h))
    return df.assign(key=key,scenario=scenario,sample_id=sid,map_idx=sid//10,fade_idx=sid%10,
                     density_pct=df.edges_per_ue*100/cf.M)


def run(group,data,scenarios,keys):
    cf,h,s,a,*_=data
    models={key:model_for(key,cf,"cuda") for key in keys}
    all_rows=[]
    for scenario in scenarios:
        est,mask,w,target=inputs_for(data,scenario)
        store(f"{group}/inputs/{scenario}.json",dict(estimate=digest(est),support=digest(mask),
            weights=digest(w),target=digest(target),truth=digest(h),instant=digest(a),
            changed_support_fraction=float((s!=mask).double().mean())))
        for key in keys:
            path=OUT/f"{group}/samples/{scenario}_{key}.csv"
            if not path.exists():
                df=evaluate(key,models[key],cf,h,a,est,mask,w,target,scenario)
                store(path.relative_to(OUT),df)
            df=read(path)
            if (not df.key.eq(key).all() or not df.scenario.eq(scenario).all()
                    or not np.array_equal(df.sample_id,np.arange(len(h)))):
                raise ValueError(path)
            all_rows.append(df)
            print(scenario,key,round(df.wsr.mean(),5),flush=True)
    return pd.concat(all_rows,ignore_index=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["zero","ft","large","matched","slow"])
    phase=parser.parse_args().phase
    torch.set_num_threads(1)
    if phase in ("zero","ft"):
        df=run("3b",panel(30),[f"nmse{db}" for db in LEVELS],ZERO if phase=="zero" else ("ft",))
    elif phase in ("large","matched"):
        df=run("3c",panel(60),["M100"],LARGE if phase=="large" else ("l4_sparse","l4_dense"))
    else:
        df=run("3c",panel(30),["instant","beta","beta_both","geometry","geometry_both"],SLOW)
    group="3b" if phase in ("zero","ft") else "3c"
    summary=summarize(df)
    g=df.groupby(["scenario","key"],sort=False)
    summary["mean_instant"]=g.wsr_instant_alpha.mean().values
    summary["std_instant"]=g.wsr_instant_alpha.std().values
    store(f"{group}/{phase}.csv",summary)


if __name__=="__main__":
    main()
