"""Frozen Step 2 sources, paired test panels and Step 3 output integrity."""
from argparse import Namespace
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.config import EvalConfig
from cf_mimo.evaluation.step1 import read, read_json, sha, write_csv, write_json
from cf_mimo.evaluation.step2 import LOCK, OUT as S2, PROJECT_ROOT, relative
from cf_mimo.evaluation.util import _prepare_weights, set_seed
from cf_mimo.models.supplement import build_variant
from cf_mimo.physics import NetWorkConfig, gen_model, gen_channel
from cf_mimo.solvers.association import select_topk_association

OUT = S2.parent/"step3_tcom_strengthening"
CFG = read_json(LOCK)
C = CFG["C_STAR"]
if not CFG["complete"] or CFG["neural_uw"] or CFG["variant"]!="ska_dgu" or CFG["graph_rule"]!="dual":
    raise ValueError("Need completed Step 2")
KS = (10,20,30,40,50)
LEVELS = (0,-25,-20,-15,-10,-5)
ERROR_SEED = 3100042
CORE = CFG["logical_cpu"]


def store(file, obj):
    path = OUT/file
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(path)
    if isinstance(obj,pd.DataFrame):
        if path.exists():
            pd.testing.assert_frame_equal(read(path),obj.reset_index(drop=True),
                                          check_dtype=False,rtol=1e-11,atol=1e-10)
        else:
            write_csv(path,obj)
    elif path.exists():
        if read_json(path)!=obj:
            raise ValueError(path)
    else:
        write_json(path,obj)
    return path


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def pin():
    """Bind the whole measuring process to the Step 2 performance core."""
    import ctypes as ct
    import struct
    lib = ct.WinDLL("kernel32",use_last_error=True)
    data,length = ct.create_string_buffer(65536),ct.c_ulong()
    if not lib.GetSystemCpuSetInformation(data,len(data),ct.byref(length),None,0):
        raise ct.WinError()
    offset,classes = 0,{}
    while offset<length.value:
        size,kind,_,group,logical,physical,_,_,level,_ = struct.unpack_from("<IIIH6B",data,offset)
        if not kind and not group:
            classes[logical] = level
        offset += size
    if classes[CORE]!=max(classes.values()) or min(classes.values())==max(classes.values()):
        raise ValueError("Expected a performance core")
    lib.GetCurrentProcess.restype = ct.c_void_p
    lib.SetProcessAffinityMask.argtypes = [ct.c_void_p,ct.c_size_t]
    if not lib.SetProcessAffinityMask(lib.GetCurrentProcess(),1<<CORE):
        raise ct.WinError()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if lib.GetCurrentProcessorNumber()!=CORE:
        raise RuntimeError("Affinity drift")
    return dict(pid=os.getpid(),logical_cpu=CORE,efficiency_class=classes[CORE],
                all_classes=sorted(set(classes.values())),omp=int(os.environ["OMP_NUM_THREADS"]),
                mkl=int(os.environ["MKL_NUM_THREADS"]),intra=torch.get_num_threads(),
                inter=torch.get_num_interop_threads(),gpu=torch.cuda.get_device_name(),torch=torch.__version__)


def network(k,seed):
    big = k==60
    return NetWorkConfig(M=100 if big else 50,N=4,K=k,P_max=.2,AP_limit=8,UE_limit=4,
                         area_size=920. if big else 650.,min_ap_distance=20.,seed=int(seed),
                         use_hotspot=True,num_hotspots=6 if big else 3,hotspot_radius=50.,hotspot_ratio=.8,
                         strict_spacing=big)


def topology(k,seed):
    # The archived sampler only inspects the immediate grid neighborhood.
    # Check actual pair distances; enforce 20 m for all NEW 100-AP panels.
    cf = gen_model(network(k,seed))
    xy = torch.tensor([(p.x,p.y) for p in cf.APs],dtype=torch.float64)
    spacing = torch.pdist(xy).min().item()
    if k==60 and spacing<20.:
        raise RuntimeError("Invalid topology spacing")
    return cf,seed,spacing


def association(h,cf):
    return select_topk_association(h,cf.AP_limit,cf.UE_limit).float()


def panel(k):
    cache = OUT/f"inputs/K{k}.pt"
    info = cache.with_suffix(".json")
    if info.exists():
        meta=read_json(info)
        if sha(cache)!=meta["sha256"]:
            raise ValueError(cache)
        return (gen_model(network(k,meta["seeds"][0])),*torch.load(cache,map_location="cpu",weights_only=True))
    hs,ss,aa,betas,geometry,seeds,distances = [],[],[],[],[],[],[]
    maps=20 if k==60 else 100
    for index in range(maps):
        cf,seed,spacing=topology(k,42+index)
        set_seed(seed+10000)
        h,beta = (torch.stack(x) for x in zip(*(gen_channel(cf,return_beta=True) for _ in range(10))))
        xy = torch.tensor([(p.x,p.y) for p in cf.APs],dtype=torch.float32)
        ue = torch.tensor([(p.x,p.y) for p in cf.UEs],dtype=torch.float32)
        from cf_mimo.physics import PL0_DB,PL_EXP,MIN_DISTANCE_M,SHADOWING_STD_DB
        pathloss = PL0_DB+PL_EXP*torch.cdist(xy,ue).clamp_min(MIN_DISTANCE_M).log10()
        long_term = (10**(-pathloss/10))*math.exp(.5*(math.log(10)*SHADOWING_STD_DB/10)**2)
        geometry.append(long_term.expand(10,-1,-1))
        hs.append(h)
        ss.append(association(h,cf))
        aa.append(_prepare_weights(h*(1/math.sqrt(cf.noise_power))))
        betas.append(beta)
        seeds.append(seed)
        distances.append(spacing)
    tensors = tuple(torch.cat(g) for g in (hs,ss,aa,betas,geometry))
    check = paper.inputs(*tensors[:3])
    if k!=60 and check!=CFG["tests"][str(k)]:
        raise ValueError(f"Panel hash mismatch K={k}")
    cache.parent.mkdir(exist_ok=True,parents=True)
    if cache.exists():
        for old,new in zip(torch.load(cache,weights_only=True),tensors):
            torch.testing.assert_close(old,new,rtol=0,atol=0)
    else:
        with cache.open("xb") as fp:
            torch.save(tensors,fp)
    store(f"inputs/K{k}.json",
          dict(**check,beta=digest(tensors[3]),geometry=digest(tensors[4]),seeds=seeds,
               minimum_spacing=distances,sha256=sha(cache),M=cf.M,K=k,n=len(tensors[0])))
    return (cf,*tensors)


def source(key):
    baseline=key in CFG["baseline_checkpoints"]
    files=CFG["baseline_checkpoints" if baseline else "checkpoints"]
    hashes=CFG["baseline_sha256" if baseline else "checkpoint_sha256"]
    path=PROJECT_ROOT/files[key]
    if sha(path)!=hashes[key]:
        raise ValueError(key)
    return path


def ska(cf,l,k,device,c=C):
    path=source(f"L{l}_K{k}")
    raw=torch.load(path,map_location="cpu",weights_only=False)
    args=Namespace(**raw["args"])
    if (args.seed,args.n_layers,args.graph_budget,args.graph_rule,raw["K"])!=(42,l,C,"dual",k):
        raise ValueError(path)
    model=build_variant(args,cf,device)
    model.load_state_dict(raw["model_state_dict"],strict=True)
    if set(dict(model.named_children()))!={"v_sub_nets"}:
        raise ValueError("Inactive modules")
    model.set_graph_budget(c)
    return model.eval()


def baseline(key,k,device):
    path=source(f"{key}_K{k}")
    if sha(path)!=read_json(paper.quality(key,k)/"inputs.json")["sha256"]:
        raise ValueError(key)
    return paper.load_net(key,k,device)


def validate(cf,beam,s):
    power=beam.abs().square().sum((2,3)).amax(1)
    leak=(beam*(1-s.unsqueeze(2))).abs().flatten(1).amax(1)
    if not torch.isfinite(beam).all() or power.max()>cf.P_max*(1+1e-5) or leak.max()!=0:
        raise ValueError("Invalid power/support")
    return power,leak


def summarize(df):
    return df.groupby(["scenario","key"],sort=False).agg(
        n=("wsr","size"),mean_wsr=("wsr","mean"),std_wsr=("wsr","std"),
        max_power=("power","max"),leakage=("leakage","max"),
        serving_per_ue=("serving_per_ue","mean"),edges_per_ue=("edges_per_ue","mean"),
        density_pct=("density_pct","mean")).reset_index()
