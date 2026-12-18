"""One dedicated P-core process for Table II and every Fig. 4 abscissa.

Run from the checkout with python -m scripts.measure.measure_tcom_paper_final.
"""
import math
import os
import uuid

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step1 import write_csv, write_json
from cf_mimo.evaluation.step3 import CFG, S2, OUT as S3, panel, read, read_json, ska, paper
from cf_mimo.solvers.centralized import centralized
from scripts.measure.measure_step2 import operation, pin, measure, solver_spec, timestamp
from scripts.evaluate.step3_scenarios import model_for

ROOT = S2.parent/"paper_figures_export"
LAYERS = (1, 2, 4, 5, 6, 8, 10)
LINEAR = ("pmmse", "global_rzf")
MAIN = ("WMMSE100", "WMMSE5", "GR100", "GR10", *LINEAR, "rzf", "gat",
        "deepfp", "deepfp_deep", "deepfp_large", *(f"L{i}_K30" for i in LAYERS))
EXTRA = tuple(f"{alg}{it}" for alg in ("WMMSE", "GR") for it in (1, 2, 3, 5, 10, 20, 50, 100)
              if f"{alg}{it}" not in MAIN)


def linear_op(key, data, device):
    cf, h, s, w = data
    x = h.to(device, torch.cdouble)*(1/math.sqrt(cf.noise_power))
    ss = s.to(device)
    a = w.to(device, torch.double)
    kind = "pmmse" if key == "pmmse" else "rzf"
    assert read_json(S3/"3a/policy.json")["selected"][kind] == "weighted"
    def call(i):
        return centralized(x[i:i+1], ss[i:i+1], a[i:i+1], cf.P_max, kind, "weighted", cf.AP_limit)
    return call


def setup():
    cf, h, s, a = panel(30)[:4]
    assert paper.inputs(h, s, a) == CFG["tests"]["30"] and len(h) == 1000 and CFG["C_STAR"] == 8
    data = (cf, h[:20], s[:20], a[:20])
    refs, models = {}, {}
    base = read(S2/"quality/paper_K30.csv")
    lin = read(S3/"3a/K30.csv")
    for key in MAIN + EXTRA:
        if key.startswith("L"):
            net = ska(cf, int(key[1:key.index("_")]), 30, "cpu")
            df = read(S2/f"quality/{key}.csv")
        elif key in LINEAR:
            net = None
            df = lin[lin.key == ("pmmse_weighted" if key=="pmmse" else "rzf_weighted")]
        elif key == "deepfp_deep":
            net = model_for(key, cf, "cpu")
            df = read(S3/"3d/samples/instant_deepfp_deep.csv")
        else:
            net = None if solver_spec(key)[0] or key=="rzf" else model_for(key, cf, "cpu")
            df = base[base.key==key]
        df = df.sort_values("sample_id")
        assert np.array_equal(df.sample_id, np.arange(1000)), (key, len(df))
        refs[key] = df.wsr.to_numpy()[:20]
        models[key] = net
    return data, refs, models


@torch.inference_mode()
def main():
    root = ROOT/"timing"
    if (root/"protocol.json").exists():
        raise FileExistsError("Timing already sealed")
    affinity = pin()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert affinity["logical_cpu"] == 6 and affinity["process_mask"] == 64
    data, refs, models = setup()
    spec = dict(**affinity, pid=os.getpid(), run_id=uuid.uuid4().hex, batch=1, warmup_id=0,
                sample_ids=list(range(20)), cuda_sync="before and after", start=timestamp(),
                omp=1, mkl=1, torch_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, inputs=CFG["tests"]["30"],
                table=list(MAIN), cpu_trajectory=list(EXTRA), C_STAR=8, K=30)
    stage = root/spec["run_id"]
    write_json(stage/"start.json", spec)
    blocks = []
    for device in ("cpu", "cuda"):
        for net in models.values():
            if net is not None:
                net.to(device)
        for key in MAIN + (EXTRA if device=="cpu" else ()):
            if device=="cuda" and key.startswith("WMMSE"):
                continue
            tag = "deepfp" if key=="deepfp_deep" else key
            op = linear_op(key, data, device) if key in LINEAR else operation(tag, models[key], data, device)
            block = measure(key, data, device, op, refs[key], spec)
            write_csv(stage/f"{device}_{key}.csv", block)
            print(device, key, round(block.ms.mean(), 4), "max WSR error", block.abs_wsr_diff.max(), flush=True)
            blocks.append(block)
    df = pd.concat(blocks, ignore_index=True)
    assert len(df)==920 and df.logical_cpu.eq(6).all() and df.pid.eq(os.getpid()).all()
    assert df.ms.gt(0).all() and df.abs_wsr_diff.max()<.01 and df.leakage.max()<1e-9
    spec.update(end=timestamp(), max_wsr_diff=float(df.abs_wsr_diff.max()))
    write_csv(root/"samples.csv", df)
    write_json(root/"protocol.json", spec)


if __name__ == "__main__":
    main()
