"""Paired WSR contrasts. Resample topologies and keep their ten fades together."""
import numpy as np
import pandas as pd
from cf_mimo.evaluation.step3 import OUT, S2, KS, LEVELS, read, store


def paired(scenario, key, ref, a, b, metric="wsr"):
    a = a.sort_values("sample_id")
    b = b.sort_values("sample_id")
    ids = np.arange(len(a))
    for f in (a, b):
        assert np.array_equal(f.sample_id, ids) and np.array_equal(f.map_idx, ids//10)
        assert np.array_equal(f.fade_idx, ids%10)
    x, y = a[metric].to_numpy(), b[metric].to_numpy()
    delta = (x-y).reshape(-1, 10).mean(1)
    rng = np.random.default_rng(42)
    boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(scenario=scenario, key=key, reference=ref, metric=metric,
                n=len(x), maps=len(delta), mean=x.mean(), reference_mean=y.mean(),
                delta=delta.mean(), retention=100*x.mean()/y.mean(),
                ci95_low=lo, ci95_high=hi, topology_win_pct=100*(delta>0).mean())


def sample(group, scenario, key):
    return read(OUT/f"{group}/samples/{scenario}_{key}.csv")


def main():
    rows = []
    for k in KS:
        f = read(OUT/f"3a/K{k}.csv")
        x = read(S2/f"quality/L10_K{k}.csv")
        for name in ("pmmse", "rzf"):
            key = name+"_weighted"
            ref = name+"_equal"
            rows.append(paired(f"K{k}", key, ref, f[f.key==key], f[f.key==ref]))
            rows.append(paired(f"K{k}", "ska", key, x, f[f.key==key]))
    for db in LEVELS:
        scenario = f"nmse{db}"
        for key, ref in (("ft", "ska30"), ("ska30", "gat"), ("ft", "gat"), ("ska30", "gr100")):
            rows.append(paired(scenario, key, ref, sample("3b", scenario, key),
                               sample("3b", scenario, ref)))
    for key, ref in (("ska50", "ska50_dense"), ("ska30", "ska30_dense"), ("ska50", "gr100"),
                     ("ska30", "gr100"), ("l4_sparse", "l4_dense")):
        rows.append(paired("M100", key, ref, sample("3c", "M100", key), sample("3c", "M100", ref)))
    for scenario in ("beta", "beta_both", "geometry", "geometry_both"):
        for key in ("ska30", "wmmse100", "gr100", "deepfp", "gat", "pmmse"):
            rows.append(paired(scenario, key, "instant", sample("3c", scenario, key),
                               sample("3c", "instant", key), "wsr_instant_alpha"))
    rows.append(paired("deep", "ska30", "deepfp_deep", read(S2/"quality/L10_K30.csv"),
                       sample("3d", "instant", "deepfp_deep")))
    store("contrasts.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
