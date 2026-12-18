"""Single P-core timing. Run as python -m scripts.measure.measure_step3."""
import ctypes
import importlib.util
import math
import os
import time
import uuid

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step3 import OUT, CORE, pin, read_json, panel, store, validate
from cf_mimo.evaluation.supplement import check_and_score
from scripts.evaluate.step3_scenarios import forward, model_for, LARGE

SMALL = ("pmmse", "rzf", "L4", "L5", "ska30", "deepfp", "deepfp_large", "gat", "gr100", "deepfp_deep")
BIG = (*LARGE, "l4_sparse", "l4_dense")
BATCHED = tuple(k for k in SMALL if k not in ("rzf", "deepfp_deep"))
REPS = 20


def compilation():
    from torch.utils._triton import has_triton
    info = dict(backend="inductor", triton=importlib.util.find_spec("triton") is not None)
    try:
        info["has_triton"] = bool(has_triton())
        if not info["has_triton"]:
            raise RuntimeError("CUDA Inductor needs Triton, torch.utils._triton.has_triton() is False")
        fn = torch.compile(lambda x: x.sin()+1, backend="inductor", fullgraph=True)
        x = torch.randn(1024, device="cuda")
        torch.testing.assert_close(fn(x), x.sin()+1)
    except Exception as error:
        return dict(**info, enabled=False, reason=str(error)[:1000])
    return dict(**info, enabled=True)


def measure(key, model, data, device, batch, context, compiled=False):
    cf, h, s, w = data[:4]
    policy = read_json(OUT/"3a/policy.json")["selected"]
    double = key in ("pmmse", "rzf", "gr100")
    cuda = device == "cuda"
    ids = torch.arange(REPS*batch) % len(h)
    raw = h[ids].to(device, torch.cdouble if double else torch.cfloat)
    x = raw*(1/math.sqrt(cf.noise_power))
    s = s[ids].to(device)
    a = w[ids].to(device, x.real.dtype)
    def call(xx, ss, aa):
        return forward(key, model, xx, ss, aa, cf, policy)
    if compiled:
        call = torch.compile(call, backend="inductor", fullgraph=True)
    call(x[:batch], s[:batch], a[:batch])
    rows, beams = [], []
    for i in range(REPS):
        offset = i*batch
        xx, ss, aa = (z[offset:offset+batch] for z in (x, s, a))
        core = ctypes.windll.kernel32.GetCurrentProcessorNumber()
        if core != CORE:
            raise ValueError("Core drift")
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter_ns()
        v = call(xx, ss, aa)
        if cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter_ns()-start)/1e6
        beams.append(v)
        rows.append(dict(pid=os.getpid(), run_id=context["run_id"], core=core, M=cf.M, K=cf.K,
                         key=key, device=device, batch=batch, repeat=i, first_id=offset%len(h),
                         compiled=compiled, ms=ms, ms_rb=ms/batch, dtype=str(v.dtype)))
    v = torch.cat(beams)
    validate(cf, v, s)
    y, p, leak = check_and_score(cf, raw.to(v.dtype), s, a.double(), v)
    df = pd.DataFrame(rows)
    scores = pd.DataFrame(dict(sample_id=ids.numpy(), repeat=np.repeat(np.arange(REPS), batch),
                              wsr=y.cpu().numpy(), power=p.cpu().numpy(), leakage=leak.cpu().numpy()))
    prefix = f"timing/{context['run_id']}/M{cf.M}_{key}_{device}_{batch}" + ("_compiled" if compiled else "")
    store(prefix+".csv", df)
    store(prefix+"_checks.csv", scores)
    print(cf.M, key, device, batch, round(df.ms.mean(), 4), round(float(y.mean()), 3), flush=True)
    return df, scores


@torch.inference_mode()
def main():
    if (OUT/"timing/finished.json").exists():
        return
    ctx = pin()
    if not (ctx["omp"] == ctx["mkl"] == ctx["intra"] == ctx["inter"] == 1):
        raise RuntimeError("Thread settings")
    ctx.update(run_id=uuid.uuid4().hex, warmup=1, samples=REPS, first=0, cuda_synchronize="before/after",
               inputs="device-resident H/sigma, S, alpha. Wrap to id 0 past end of panel",
               scope="initialization, graph, solver, masking and projection, excluding scoring")
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        os.environ[name] = str(OUT/"temp"/name)
    base = f"timing/{ctx['run_id']}"
    store(base+"/context.json", ctx)
    print(ctx, flush=True)
    blocks, reference, checks = [], {}, []
    for k, keys in [(30, SMALL), (60, BIG)]:
        data = panel(k)
        for device in ("cpu", "cuda"):
            for key in keys:
                model = model_for(key, data[0], device)
                df, scores = measure(key, model, data, device, 1, ctx)
                blocks.append(df)
                if device == "cpu":
                    reference[k, key] = scores.wsr
                else:
                    dy = (reference[k, key]-scores.wsr).abs()
                    checks.append(dict(K=k, key=key, max_abs_diff=dy.max(), mean_abs_diff=dy.mean()))
                del model
        if k == 30:
            for b in (16, 32, 64):
                for key in BATCHED:
                    model = model_for(key, data[0], "cuda")
                    df, _ = measure(key, model, data, "cuda", b, ctx)
                    blocks.append(df)
                    del model
    compile_info = compilation()
    if compile_info["enabled"]:
        data = panel(30)
        for key in BATCHED:
            model = model_for(key, data[0], "cuda")
            for b in (1, 64):
                try:
                    df, _ = measure(key, model, data, "cuda", b, ctx, compiled=True)
                    blocks.append(df)
                except Exception as exc:
                    compile_info[f"{key}_{b}"] = str(exc)[:1000]
    raw = pd.concat(blocks, ignore_index=True)
    summary = raw.groupby(["K", "key", "device", "batch", "compiled"], sort=False).agg(
        mean_ms=("ms", "mean"), std_ms=("ms", "std"), median_ms=("ms", "median"),
        n=("ms", "size"), ms_rb=("ms_rb", "mean")).reset_index()
    summary["rb_per_second"] = 1000/summary.ms_rb
    if not (summary.n.eq(REPS).all() and raw.pid.nunique()==raw.core.nunique()==1 and
            len(summary[~summary.compiled]) == 2*(len(SMALL)+len(BIG))+3*len(BATCHED)):
        raise RuntimeError("Incomplete matrix")
    store("timing/compile.json", compile_info)
    store("timing/samples.csv", raw)
    store("timing/summary.csv", summary)
    store("timing/checks.csv", pd.DataFrame(checks))
    store("timing/finished.json", dict(**ctx, rows=len(raw), groups=len(summary)))


if __name__ == "__main__":
    main()
