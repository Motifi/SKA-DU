"""Dedicated, single-process CPU and CUDA comparison including the two old paper models."""
from datetime import datetime, timezone
import math
import os
import platform
import sys
import time
import uuid

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step1 import performance_cores, write_csv, write_json
from cf_mimo.evaluation.step2 import (
    ABLATE, BASES, DEPTH, EXTRA, JOBS, KS, LOAD, ORIGINAL, OUT, checked,
    freeze_check, inputs, name, panel, read, read_json, relative, save, sha,
)
from cf_mimo.evaluation.supplement import check_and_score, count_params, head
from cf_mimo.paths import PROJECT_ROOT
from cf_mimo.solvers import wmmse_solver_fixedS_jt

if __package__:
    from .measure_parallel_latency_K30 import grwmmse_parallel_vectorized
else:
    from measure_parallel_latency_K30 import grwmmse_parallel_vectorized

ORDER = [*BASES, *map(name, DEPTH+ABLATE), *ORIGINAL, *EXTRA, *map(name, LOAD)]
BY_NAME = {name(j): j for j in JOBS}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def pin():
    import ctypes as ct
    import winreg
    if os.name != "nt":
        raise RuntimeError("This benchmark requires the Windows performance-core host")
    logical, = performance_cores(single=True)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ct.c_void_p
    process = kernel.GetCurrentProcess()
    kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
    mask = 1 << logical
    if not kernel.SetProcessAffinityMask(process, mask):
        raise ct.WinError(ct.get_last_error())
    actual, system = ct.c_size_t(), ct.c_size_t()
    kernel.GetProcessAffinityMask.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    if not kernel.GetProcessAffinityMask(process, ct.byref(actual), ct.byref(system)) or actual.value != mask:
        raise RuntimeError("Process affinity not fixed")
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as reg:
        cpu = winreg.QueryValueEx(reg, "ProcessorNameString")[0]
    return dict(cpu=cpu, logical_cpu=logical, process_mask=actual.value,
                selection="Highest Windows EfficiencyClass, unparked physical core, one logical processor")


def solver_spec(key):
    for prefix in ("WMMSE","GR"):
        if key.startswith(prefix):
            return prefix, int(key[len(prefix):])
    return None, 0


def eligible(key, device):
    return device == "cpu" or not key.startswith("WMMSE")


def prepare():
    if len(set(ORDER)) != len(ORDER):
        raise ValueError("Repeated key")
    base = read(OUT / "quality/paper_K30.csv")
    panels = {}
    for k in KS:
        cf,h,s,a = panel(k)
        if inputs(h,s,a) != read_json(OUT / f"inputs/K{k}.json"):
            raise ValueError(k)
        panels[k] = cf, h[:20].clone(), s[:20].clone(), a[:20].clone()
    models, metadata, refs = {}, {}, {}
    for key in ORDER:
        if key in BY_NAME:
            job = BY_NAME[key]
            model, info = checked(job,panels[job[1]][0])
            if info["sha256"] != read_json(OUT / f"quality/{key}.json")["sha256"]:
                raise ValueError(key)
            refs[key] = read(OUT / f"quality/{key}.csv").wsr.to_numpy()[:20]
        else:
            refs[key] = base.loc[base.key==key,"wsr"].to_numpy()[:20]
            kind,budget = solver_spec(key)
            model = None if kind or key == "rzf" else paper.load_net(key,30,"cpu")
            info = dict(key=key,K=30,budget=budget,params=count_params(key,model)[0],source="paper")
            if model is not None:
                meta = read_json(paper.quality(key) / "inputs.json")
                if meta["active"] != info["params"]:
                    raise ValueError("Paper parameter mismatch")
                info.update(sha256=meta["sha256"], checkpoint=relative(type(OUT)(meta["checkpoint"])))
        models[key], metadata[key] = model, info
    return panels, models, metadata, refs


def operation(key, model, data, device):
    cf, raw, s, w = data
    kind, it = solver_spec(key)
    s = s.to(device)
    if kind:
        h = raw.to(device, dtype=torch.complex128)
        a = w.to(device, dtype=torch.float64)
        if kind == "WMMSE":
            def call(i):
                return wmmse_solver_fixedS_jt(h[i],s[i],cf.P_max,cf.noise_power,it,a[i],
                                              delta=1e-6,V_init=None)
        else:
            def call(i):
                return grwmmse_parallel_vectorized(h[i],s[i],cf.P_max,cf.noise_power,it,a[i],
                        delta=1e-6,beta=.7,beta_decay=.1,compute_dtype=torch.complex128)[0]
        return call
    h = (raw * (1/math.sqrt(cf.noise_power))).to(device)
    a = w.to(device)
    def call(i):
        return head(key,model,h[i:i+1],s[i:i+1],a[i:i+1],cf.P_max)
    return call


def measure(key, data, device, call, refs, context):
    cf,h,s,a = data
    call(0)
    times, beams, logical = [], [], []
    cuda = device=="cuda"
    import ctypes
    current = ctypes.windll.kernel32.GetCurrentProcessorNumber
    for i in range(20):
        logical.append(current())
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        beam = call(i)
        if cuda:
            torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        beams.append(beam)
        times.append(elapsed)
    v = torch.stack(beams) if solver_spec(key)[0] else torch.cat(beams)
    w,p,leak = check_and_score(cf,h.to(device,v.dtype),s.to(device),a.to(device,v.real.dtype),v)
    values = w.cpu().numpy()
    if set(logical) != {context["logical_cpu"]}:
        raise ValueError("Core drift")
    return pd.DataFrame(dict(run_id=context["run_id"],pid=os.getpid(),logical_cpu=logical,
                              key=key,K=cf.K,device=device,sample_id=np.arange(20),ms=times,
                              wsr=values,abs_wsr_diff=abs(values-refs),power=p.cpu().numpy(),
                              leakage=leak.cpu().numpy(),dtype=str(v.dtype)))


def validate(df, spec):
    if not (df.run_id.eq(spec["run_id"]) & df.pid.eq(spec["pid"]) &
            df.logical_cpu.eq(spec["logical_cpu"]) & df.ms.gt(0)).all():
        raise ValueError("Incorrect measurement provenance")
    if not np.isfinite(df.select_dtypes("number")).all().all():
        raise ValueError("Invalid timing")
    if df.abs_wsr_diff.max()>.01:
        # No tolerance change for the main table. Auxiliary K10 is only
        # accepted after an exact untimed replay and independent FP64 scoring.
        for r in df[df.abs_wsr_diff>.01].itertuples():
            if (r.key,r.device)!=("L10_K10","cpu"):
                raise ValueError("Timed WSR mismatch")
        check = OUT/"timing"/spec["run_id"]/"precision_K10.csv"
        audit = read(check)
        if (sha(check)!=spec["precision_sha256"] or audit.diff128.max()>.001
                or not (audit.cpu_mask_diff==0).all() or not (audit.gpu_mask_diff==0).all()):
            raise ValueError("Unresolved K10 discrepancy")
        for device,field in [("cpu","cpu_wsr"),("cuda","gpu_wsr")]:
            values = df[(df.key=="L10_K10")&(df.device==device)]
            np.testing.assert_allclose(values.wsr,audit[field],rtol=0,atol=1e-9)
        np.testing.assert_allclose(audit.panel_wsr,read(OUT/"quality/L10_K10.csv").wsr[:20],
                                   rtol=0,atol=1e-9)
    for device in ("cpu","cuda"):
        part = df[df.device == device]
        expected = [k for k in ORDER if eligible(k,device)]
        np.testing.assert_array_equal(part.key, np.repeat(expected,20))
        np.testing.assert_array_equal(part.sample_id, np.tile(np.arange(20),len(expected)))


def publish(root, df, spec):
    stage = root / spec["run_id"]
    if df.abs_wsr_diff.max()>.01:
        check = stage/"precision_K10.csv"
        if not check.exists():
            raise ValueError("Inspect per-sample discrepancies before publishing")
        spec["precision_sha256"] = sha(check)
    validate(df,spec)
    summary = df.groupby(["key","K","device"],sort=False).agg(
        n=("ms","size"),mean_ms=("ms","mean"),std_ms=("ms","std"),median_ms=("ms","median"),
        max_wsr_error=("abs_wsr_diff","max")).reset_index()
    save(df,root/"samples.csv")
    save(summary.assign(run_id=spec["run_id"],pid=spec["pid"],logical_cpu=spec["logical_cpu"]),
         root/"summary.csv")
    write_json(root/"protocol.json",spec)


def recover(root, start):
    spec = read_json(start)
    if spec["order"] != ORDER or start.parent.name != spec["run_id"]:
        raise ValueError("Incomplete timing order")
    files = [start.parent/f"{device}_{key}.csv" for device in ("cpu","cuda")
             for key in ORDER if eligible(key,device)]
    if not all(p.exists() for p in files):
        raise ValueError("Cannot splice different processes into one run")
    spec["end"] = datetime.fromtimestamp(max(p.stat().st_mtime for p in files),timezone.utc).isoformat()
    spec["end_source"] = "Last original measurement shard mtime. Collated after numerical audit."
    spec["source_shards"] = {p.name:sha(p) for p in files}
    publish(root,pd.concat([read(p) for p in files],ignore_index=True),spec)
    print("Restored all original timing samples from PID",spec["pid"])


@torch.inference_mode()
def main():
    root = OUT/"timing"
    done = root/"protocol.json"
    if done.exists():
        validate(read(root/"samples.csv"),read_json(done))
        return
    pending = list(root.glob("*/start.json"))
    if pending:
        start, = pending
        return recover(root,start)
    affinity = pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    freeze_check()
    panels,models,meta,refs = prepare()
    run = uuid.uuid4().hex
    spec = dict(**affinity, pid=os.getpid(),run_id=run, batch=1,seed=42, sample_ids=list(range(20)),
                warmup=1,timed=20,clock="perf_counter_ns",cuda_sync="before and after each call",
                torch_threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
                omp=int(os.environ["OMP_NUM_THREADS"]),mkl=int(os.environ["MKL_NUM_THREADS"]),
                torch=torch.__version__,gpu=torch.cuda.get_device_name(),machine=platform.platform(),
                order=ORDER,methods=meta,source_sha256=sha(PROJECT_ROOT/"scripts/measure/measure_step2.py"),
                scope="Resident normalized inputs, initializer, graph, forward, masking and projection or entire solver",
                excluded="Channel generation, association, transfers, external scoring, file I/O",
                solvers="WMMSE AP sequential CPU only. Vectorized GR beta=.7 decay=.1. Complex128 delta=1e-6",
                start=timestamp())
    stage = root/run
    write_json(stage/"start.json",spec)
    blocks = []
    for device in ("cpu","cuda"):
        for model in models.values():
            if model is not None:
                model.to(device)
        ops = {key:operation(key,models[key],panels[meta[key]["K"]],device)
               for key in ORDER if eligible(key,device)}
        for key,call in ops.items():
            block = measure(key,panels[meta[key]["K"]],device,call,refs[key],spec)
            write_csv(stage/f"{device}_{key}.csv",block)
            blocks.append(block)
            print(device,key,round(block.ms.mean(),4),block.abs_wsr_diff.max(),flush=True)
    spec["end"] = timestamp()
    df = pd.concat(blocks,ignore_index=True)
    publish(root,df,spec)


if __name__ == "__main__":
    main()
