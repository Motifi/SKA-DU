"""Run as python -m scripts.evaluate.step3_deep."""
import math
import pandas as pd
import torch

from cf_mimo.evaluation.step3 import OUT, S2, panel, read, store, summarize
from cf_mimo.evaluation.supplement import count_params
from scripts.evaluate.step3_scenarios import model_for, forward, run
from scripts.measure.cost_step2 import Arithmetic, row, CONVENTION


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = panel(30)
    cf, raw, s, a = data[:4]
    df = run("3d", data, ["instant"], ["deepfp_deep"])
    store("3d/quality.csv", summarize(df))
    store("3d/convention.json", CONVENTION)
    costs = []
    x = raw*(1/math.sqrt(cf.noise_power))
    prev = read(S2/"table_II.csv").set_index("key")
    for key in ("deepfp", "deepfp_large", "deepfp_deep", "ska30"):
        model = model_for(key, cf, "cpu")
        params = count_params("no_uw" if key == "ska30" else key, model)[0]
        samples = []
        for i in range(20):
            with Arithmetic() as counter:
                forward(key, model, x[i:i+1], s[i:i+1], a[i:i+1], cf, {})
            samples.append(dict(**row(key, 30, i, counter.counts), params=params))
        table = pd.DataFrame(samples)
        if key != "deepfp_deep":
            old = prev.loc["L10_K30" if key == "ska30" else key]
            for col in ["params", "macs", "flops"]:
                assert abs(table[col].mean()-old[col]) < .1, (key, col)
        store(f"3d/cost/{key}.csv", table)
        costs.append(table)
    summary = pd.concat(costs).groupby("key")[["params", "flops", "macs"]].mean()
    store("3d/cost.csv", summary.reset_index())
    print(summary)


if __name__ == "__main__":
    main()
