"""Build and validate the paper tables from completed Step 3 jobs."""
import numpy as np
import pandas as pd

from cf_mimo.evaluation.step3 import (
    OUT, S2, CFG, CORE, C, KS, LEVELS, read, read_json, sha, source, store,
)


def require_valid(df, n):
    assert df.n.eq(n).all() and df.leakage.eq(0).all() and df.max_power.max() <= .200002
    assert np.isfinite(df[["mean_wsr", "std_wsr"]]).all().all()


def timings(k):
    t = read(OUT/"timing/summary.csv")
    df = t[(t.K == k) & t.batch.eq(1) & ~t.compiled]
    return pd.concat([df[df.device.eq(d)].set_index("key")[["mean_ms", "std_ms", "median_ms"]]
                     .add_prefix(d+"_") for d in ("cpu", "cuda")], axis=1)


def main():
    for key in read_json(OUT/"source_config.json")["weights"]:
        source(key)
    for k in (*KS, 60):
        meta = read_json(OUT/f"inputs/K{k}.json")
        assert meta["sha256"] == sha(OUT/f"inputs/K{k}.pt")
        if k in KS:
            for col, expected in CFG["tests"][str(k)].items():
                assert meta[col] == expected
        else:
            assert meta["n"] == 200 and min(meta["minimum_spacing"]) >= 20.
    ctx = read_json(OUT/"timing/finished.json")
    pilot = read_json(OUT/"3d/choice.json")
    assert ctx["logical_cpu"] == pilot["logical_cpu"] == CORE
    assert ctx["intra"] == ctx["inter"] == ctx["omp"] == ctx["mkl"] == 1
    raw = read(OUT/"timing/samples.csv")
    assert raw.pid.eq(ctx["pid"]).all() and raw.core.eq(CORE).all() and raw.run_id.eq(ctx["run_id"]).all()
    assert len(raw[~raw.compiled]) == 1280 and raw.ms.gt(0).all()
    table = read(S2/"table_II.csv").set_index("key")
    linear = read(OUT/"3a/summary.csv")
    require_valid(linear, 1000)
    assert len(linear) == 20 and linear.selected.sum() == 10
    loads = read(S2/"fig3/summary.csv")
    columns = ["key", "K", "mean_wsr", "std_wsr", "n"]
    df = pd.concat([linear[columns], loads[loads.key.eq("SKA-DGU")][columns]], ignore_index=True)
    store("tables/3a_load.csv", df)
    linears = linear[(linear.K==30)&linear.selected].set_index("key")
    r = []
    for key, parent in (("pmmse","pmmse_weighted"), ("rzf","rzf_weighted"), ("L4","L4_K30"),
                        ("L5","L5_K30"), ("ska30","L10_K30")):
        v = (linears if key in ("pmmse","rzf") else table).loc[parent]
        r.append(dict(key=key, mean_wsr=v.mean_wsr, std_wsr=v.std_wsr))
    small = pd.DataFrame(r).set_index("key").join(timings(30))
    assert small.notna().all().all()
    store("tables/3a_latency.csv", small.reset_index())
    nmse = pd.concat([read(OUT/f"3b/{name}.csv") for name in ("zero", "ft")], ignore_index=True)
    require_valid(nmse, 1000)
    assert len(nmse)==42 and nmse.groupby("key").scenario.nunique().eq(len(LEVELS)).all()
    store("tables/3b_estimation.csv", nmse)
    big = pd.concat([read(OUT/f"3c/{name}.csv") for name in ("large", "matched")], ignore_index=True)
    require_valid(big, 200)
    big = big.set_index("key").join(timings(60))
    assert len(big)==10 and big.notna().all().all()
    store("tables/3c_network.csv", big.reset_index())
    ratios = []
    for key, dense in (("ska50","ska50_dense"), ("ska30","ska30_dense"), ("l4_sparse","l4_dense")):
        a, b = big.loc[key], big.loc[dense]
        assert b.density_pct == 100 and a.edges_per_ue <= 8+2*C
        ratios.append(dict(key=key, reference=dense, wsr_pct=100*a.mean_wsr/b.mean_wsr,
                           density_drop_pct=100*(1-a.density_pct/b.density_pct),
                           cpu_factor=b.cpu_mean_ms/a.cpu_mean_ms, gpu_factor=b.cuda_mean_ms/a.cuda_mean_ms,
                           cpu_drop_pct=100*(1-a.cpu_mean_ms/b.cpu_mean_ms),
                           gpu_drop_pct=100*(1-a.cuda_mean_ms/b.cuda_mean_ms)))
    store("tables/3c_sparsity.csv", pd.DataFrame(ratios))
    slow = read(OUT/"3c/slow.csv")
    assert len(slow)==30
    require_valid(slow, 1000)
    instant = slow[slow.scenario.eq("instant")].set_index("key").mean_wsr
    slow["retention_fixed_alpha_pct"] = 100*slow.mean_instant/slow.key.map(instant)
    store("tables/3c_cluster.csv", slow)
    batch = read(OUT/"timing/summary.csv")
    batch = batch[(batch.K==30)&(batch.device=="cuda")&~batch.key.isin(["deepfp_deep","rzf"])].copy()
    assert len(batch[~batch.compiled]) == 32
    base = batch[batch.batch.eq(1)&~batch.compiled].set_index("key").ms_rb
    batch["speedup_per_rb"] = batch.key.map(base)/batch.ms_rb
    store("tables/3d_throughput.csv", batch.reset_index(drop=True))
    cost = read(OUT/"3d/cost.csv").set_index("key")
    deep = read(OUT/"3d/quality.csv")
    require_valid(deep, 1000)
    result = cost.join(timings(30))
    for key in result.index:
        data = deep.iloc[0] if key=="deepfp_deep" else table.loc["L10_K30" if key=="ska30" else key]
        result.loc[key, ["mean_wsr", "std_wsr"]] = [data.mean_wsr, data.std_wsr]
    assert result.notna().all().all()
    store("tables/3d_depth.csv", result.reset_index())
    jobs = []
    for key in ("ft", "l4_sparse", "l4_dense", "deepfp_deep"):
        root = OUT/"runs"/key
        meta = read_json(root/"finished.json")
        path = root/("run_1/M50_K30/best.pt" if key=="deepfp_deep" else "best.pt")
        assert sha(path) == meta["sha256"]
        jobs.append(dict(key=key, params=meta["params"], steps=meta["steps"], minutes=meta["minutes"],
                         best_step=meta["best_step"] if key=="deepfp_deep" else meta["best"]["step"],
                         checkpoint=path.relative_to(OUT).as_posix(), sha256=meta["sha256"]))
    assert read_json(OUT/"runs/l4_sparse/config.json")["initial"] == read_json(OUT/"runs/l4_dense/config.json")["initial"]
    store("tables/training.csv", pd.DataFrame(jobs))
    print(len(jobs), "completed jobs,", len(raw), "timings checked")


if __name__ == "__main__":
    main()
