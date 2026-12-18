"""Choose one DeepFP depth on CPU latency alone, without any accuracy tuning."""
import ctypes
import math
import time

import pandas as pd
import torch

from cf_mimo.evaluation.step3 import OUT, pin, panel, store, ska, set_seed, CORE
from cf_mimo.evaluation.supplement import head
from cf_mimo.models.deepfp_cf import DeepFP_CF


@torch.inference_mode()
def main():
    if (OUT/"3d/choice.json").exists():
        return
    context = pin()
    assert context["omp"] == context["mkl"] == context["intra"] == context["inter"] == 1
    set_seed(42)
    cf, h, s, w = panel(30)[:4]
    h = h*(1/math.sqrt(cf.noise_power))
    target = ska(cf, 10, 30, "cpu")
    grid = list(range(9, 21))
    candidates = {l: DeepFP_CF(N=4, n_layers=l, hidden_size=64, init_mode="mrt",
                                noise_power=1.).eval() for l in grid}
    rows = []
    for turn, order in enumerate([grid, grid[::-1]]):
        for l in [0, *order, 0]:
            m = target if l == 0 else candidates[l]
            key = "ska30" if l == 0 else "deepfp"
            def call(i):
                return head(key, m, h[i:i+1], s[i:i+1], w[i:i+1], cf.P_max)
            call(0)
            samples = []
            for i in range(20):
                assert ctypes.windll.kernel32.GetCurrentProcessorNumber() == CORE
                start = time.perf_counter_ns()
                out = call(i)
                ms = (time.perf_counter_ns()-start)/1e6
                assert torch.isfinite(out).all()
                samples.append(ms)
                rows.append(dict(key=key, depth=l or 10, turn=turn, sample_id=i,
                                 block=len(rows)//20, ms=ms, pid=context["pid"], core=CORE))
            print(turn, key, l or 10, sum(samples)/20, flush=True)
    df = pd.DataFrame(rows)
    store("3d/pilot_samples.csv", df)
    agg = df.groupby(["key", "depth"]).ms.agg(["mean", "median", "std", "size"]).reset_index()
    reference = float(agg.loc[agg.key.eq("ska30"), "mean"].iloc[0])
    agg["gap"] = abs(agg["mean"] - reference)
    depth = int(agg[agg.key.eq("deepfp")].sort_values(["gap", "depth"]).iloc[0].depth)
    store("3d/pilot.csv", agg)
    store("3d/choice.json", dict(**context, depth=depth, reference=reference, grid=grid,
          criterion="min absolute mean time gap over forward and reverse sweeps, tie to shallower"))
    print("Selected", depth)


if __name__ == "__main__":
    main()
