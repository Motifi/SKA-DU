"""Untimed verification for the auxiliary K=10 CPU run against the quality panel."""
import math
import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step2 import OUT, checked, panel, read, read_json, save, sha
from cf_mimo.evaluation.supplement import head, check_and_score


@torch.inference_mode()
def replay(stage):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cf,h,s,a = panel(10)
    key = "L10_K10"
    m1,info = checked((10,10,"full"),cf,"cpu")
    m2,_ = checked((10,10,"full"),cf,"cuda")
    spec = read_json(stage/"start.json")
    if info["sha256"] != spec["methods"][key]["sha256"]:
        raise ValueError("Changed weights")
    cpu = read(stage/f"cpu_{key}.csv")
    gpu = read(stage/f"cuda_{key}.csv")
    reference = read(OUT/f"quality/{key}.csv")
    before = []
    for device,model,batch in [("cpu",m1,1),("cuda",m2,1),("cuda",m2,10)]:
        blocks,beams,masks = [],[],[]
        scaled = (h[:20]*(1/math.sqrt(cf.noise_power))).to(device)
        for i in range(0,20,batch):
            hh,ss,aa = [t[i:i+batch].to(device) for t in (h,s,a)]
            inp = scaled[i:i+1] if batch==1 else hh*(1/math.sqrt(cf.noise_power))
            v = head(key,model,inp,ss,aa,cf.P_max)
            blocks.append(check_and_score(cf,hh,ss,aa,v)[0].cpu())
            masks.append(model.last_edge_mask.cpu())
            beams.append(v.cpu())
        w = torch.cat(blocks).numpy()
        v = torch.cat(beams)
        if batch==1:
            w = check_and_score(cf,h[:20].to(device),s[:20].to(device),
                                a[:20].to(device),v.to(device))[0].cpu().numpy()
        mask = torch.cat(masks)
        # Evaluate all three sets of beams on one common high-precision head.
        hd,vd = h[:20].cdouble(),v.cdouble()
        g = torch.einsum("bmnk,bmnj->bkj",hd.conj(),vd).abs().square()
        wanted = g.diagonal(dim1=1,dim2=2).clone()
        g.diagonal(dim1=1,dim2=2).zero_()
        exact = (a[:20].double()*torch.log2(1+wanted/(g.sum(2)+cf.noise_power+1e-20))).sum(1)
        control = check_and_score(cf,hd,s[:20],a[:20].double(),vd)[0]
        torch.testing.assert_close(control,exact,rtol=0,atol=1e-8)
        before.append((w,exact.numpy(),mask,v))
    result = pd.DataFrame(dict(sample_id=range(20)))
    for (w,exact,mask,v), saved, label in zip(before,(cpu,gpu,reference),("cpu","gpu","panel")):
        np.testing.assert_allclose(w,saved.wsr[:20],rtol=0,atol=1e-9)
        result[label+"_wsr"] = w
        result[label+"_rescored128"] = exact
        result[label+"_mask_diff"] = (mask!=before[-1][2]).flatten(1).sum(1).numpy()
        result[label+"_beam_max_abs_diff"] = (v-before[-1][-1]).abs().flatten(1).amax(1).numpy()
    result["diff"] = (result.cpu_wsr-result.panel_wsr).abs()
    result["diff128"] = (result.cpu_rescored128-result.panel_rescored128).abs()
    save(result,stage/"precision_K10.csv")
    print(result.loc[result["diff"].idxmax()].to_string())
    print("K10 maximum high-precision difference",result.diff128.max())


if __name__=="__main__":
    stage, = (OUT/"timing").glob("*/start.json")
    replay(stage.parent)
