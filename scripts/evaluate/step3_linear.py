"""3A. Select power allocation on held-out validation H, then score all loads."""
import math
import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step3 import (
    OUT, KS, read, read_json, store, source, panel, association, _prepare_weights, summarize,
)
from cf_mimo.evaluation.supplement import check_and_score
from cf_mimo.solvers.centralized import partial_directions, global_directions, allocate


@torch.inference_mode()
def evaluate(data):
    cf,h,s,a = data[:4]
    blocks=[]
    for start in range(0,len(h),32):
        raw,mask,alpha = (v[start:start+32].cuda() for v in (h,s,a))
        x = raw.cdouble() / math.sqrt(cf.noise_power)
        for key,fn in (("pmmse",partial_directions),("rzf",global_directions)):
            d=fn(x,mask,cf.M*cf.P_max/cf.K)
            for policy in ("equal","weighted"):
                v=allocate(d,alpha.double(),cf.P_max,policy)
                w,p,leak=check_and_score(cf,raw.cdouble(),mask,alpha.double(),v)
                n=len(raw)
                blocks.append(pd.DataFrame(dict(scenario=f"K{cf.K}",key=key+"_"+policy,
                    sample_id=start+np.arange(n),wsr=w.cpu().numpy(),power=p.cpu().numpy(),
                    leakage=leak.cpu().numpy(),serving_per_ue=mask.sum((1,2)).cpu().numpy()/cf.K,
                    edges_per_ue=np.nan,density_pct=np.nan)))
    return pd.concat(blocks,ignore_index=True).sort_values(["key","sample_id"]).reset_index(drop=True)


def main():
    torch.set_num_threads(1)
    cf=panel(30)[0]
    val=torch.load(source("L10_K30").parent/"H_val_unscaled.pt",map_location="cpu",weights_only=True)
    if len(val)!=300:
        raise ValueError("Wrong selection panel")
    f=evaluate((cf,val,association(val,cf),_prepare_weights(val*(1/math.sqrt(cf.noise_power)))))
    store("3a/validation_samples.csv",f)
    means=f.groupby("key").wsr.mean().to_dict()
    best={alg:max(("equal","weighted"),key=lambda p:means[alg+"_"+p]) for alg in ("pmmse","rzf")}
    print("Validation",means,best,flush=True)
    store("3a/policy.json",dict(selected=best,validation=means,n=300,
          virtual_power="M*P_max/K",q="M*P_max*r_k/sum(r); r=1 or alpha",
          direction="unit column on support; per-AP projection to ball",reference="https://arxiv.org/pdf/1908.03119"))
    results=[]
    for k in KS:
        path=OUT/f"3a/K{k}.csv"
        if not path.exists():
            df=evaluate(panel(k))
            df=df.assign(map_idx=df.sample_id//10,fade_idx=df.sample_id%10)
            store(f"3a/K{k}.csv",df)
        df=read(path)
        if not df.groupby("key").size().eq(1000).all():
            raise ValueError(k)
        summary=summarize(df)
        summary["K"]=k
        summary["selected"]=summary.key.isin([n+"_"+p for n,p in best.items()])
        results.append(summary)
        print(k,summary[["key","mean_wsr"]].round(4).to_dict("records"),flush=True)
    store("3a/summary.csv",pd.concat(results,ignore_index=True))


if __name__=="__main__":
    main()
