"""Join frozen quality, shape-based cost and the sealed common-PID timings."""
import numpy as np
import pandas as pd
import torch
from scripts.measure.cost_step2 import Arithmetic, row
from scripts.measure.measure_tcom_paper_final import (
    ROOT, S2, S3, MAIN, EXTRA, LAYERS, LINEAR, linear_op, read, read_json, panel,
)

NAMES = dict(zip(MAIN, ("WMMSE-100", "WMMSE-5", "G-R-WMMSE-100", "G-R-WMMSE-10",
    "Centralized P-MMSE", "Global Masked RZF", "Fast RZF", "Bipartite-GAT",
    "DeepFP (8L)", "DeepFP-Deep (12L)", "DeepFP-Large (8L)",
    *(f"SKA-DGU (L={d})" for d in LAYERS)), strict=True))
BATCH = {"L4_K30":"L4","L5_K30":"L5","L10_K30":"ska30","GR100":"gr100",
         "deepfp":"deepfp","deepfp_large":"deepfp_large","gat":"gat","pmmse":"pmmse"}


class LinearArithmetic(Arithmetic):
    # Integer indexing, assignment and boolean logic have zero floating cost.
    skip = Arithmetic.skip | {"scatter_", "clamp_max", "any"}


@torch.inference_mode()
def linear_cost():
    data = panel(30)[:4]
    rows = []
    for key in LINEAR:
        fn = linear_op(key, data, "cpu")
        for i in range(20):
            with LinearArithmetic() as counter:
                fn(i)
            rows.append(row(key, 30, i, counter.counts))
    df = pd.DataFrame(rows)
    assert df.loc[df.key=="pmmse","lu_systems"].eq(30).all()
    assert df.loc[df.key=="global_rzf","lu_systems"].eq(1).all()
    df.to_csv(ROOT/"timing/linear_cost.csv", index=False)
    return df.groupby("key").mean()


def timings():
    spec = read_json(ROOT/"timing/protocol.json")
    t = read(ROOT/"timing/samples.csv")
    assert spec["logical_cpu"]==6 and spec["batch"]==1 and spec["warmup_id"]==0
    assert spec["omp"]==spec["mkl"]==spec["torch_threads"]==spec["interop"]==1
    assert t.logical_cpu.eq(6).all() and t.pid.eq(spec["pid"]).all() and t.run_id.eq(spec["run_id"]).all()
    assert t.ms.gt(0).all() and t.abs_wsr_diff.max()<.01 and len(t)==920
    assert set(t[t.device=="cpu"].key)==set(MAIN+EXTRA)
    assert set(t[t.device=="cuda"].key)==set(MAIN[2:])
    for _, group in t.groupby(["key","device"]):
        assert np.array_equal(group.sample_id, np.arange(20))
    return spec, t.groupby(["key","device"]).ms.agg(["mean","std","median"])


def md(df, pid):
    def timing(r, name):
        if pd.isna(r[name+"_mean_ms"]):
            return "—"
        return (f"{r[name+'_mean_ms']:.2f} ± {r[name+'_std_ms']:.2f}"
                f" ({r[name+'_median_ms']:.2f})")
    lines = ["## Table II · K=30，M=50，N=4",
        "", f"单样本测速 PID {pid}，P-core 6，单线程，预热 1 次，样本 0–19。延迟为均值 ± 标准差（中位数），单位 ms。"
        "WSR 为 1,000 个实现的均值 ± 标准差，单位 bps/Hz。", "",
        "| 方法 | WSR | 相对 WMMSE-100 (%) | 实参数 | MFLOPs / MMACs | CPU | GPU | B=64 ms/RB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in df.to_dict("records"):
        b = r["gpu_b64_ms_rb"]
        lines.append("| "+" | ".join([r["method"], f"{r['mean_wsr']:.2f} ± {r['std_wsr']:.2f}",
                     f"{r['relative_pct']:.2f}", f"{r['effective_params']:,}",
                     f"{r['mflops']:.2f} / {r['mmacs']:.2f}", timing(r,"cpu"), timing(r,"cuda"),
                     "—" if pd.isna(b) else f"{b:.3f}"])+" |")
    lines.extend(["", "两种集中式方法均采用加权功率分配，运算量按 Step 2 口径补算。"
                  "B=64 列复用 Step 3D 的 PID 54872，破折号表示未测。"])
    raw = read(ROOT/"timing/samples.csv")
    deep = raw[raw.key.eq("deepfp_deep") & raw.device.eq("cuda")]
    peak = deep.loc[deep.ms.idxmax()]
    if peak.ms > 2*deep.ms.median():
        lines.append(f"DeepFP-Deep 的 GPU 样本 {peak.sample_id} 耗时 {peak.ms:.2f} ms。统计保留全部 20 次观测。")
    (ROOT/"unified_table_II.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    spec, t = timings()
    old = read(S2/"table_II.csv").set_index("key")
    traj = read(S2/"fig4/pareto.csv").set_index("key")
    linear = read(S3/"3a/summary.csv")
    linear = linear[linear.K.eq(30)&linear.selected].set_index("key")
    deep = read(S3/"tables/3d_depth.csv").set_index("key").loc["deepfp_deep"]
    through = read(S3/"tables/3d_throughput.csv")
    batch = through[through.batch.eq(64)&~through.compiled].set_index("key")
    costs = linear_cost()
    records = []
    for key in MAIN:
        if key in LINEAR:
            q = linear.loc["pmmse_weighted" if key=="pmmse" else "rzf_weighted"]
            cost, params, src = costs.loc[key], 0, "3a/summary.csv"
        elif key=="deepfp_deep":
            q, cost, params, src = deep, deep, int(deep.params), "tables/3d_depth.csv"
        else:
            q = cost = old.loc[key]
            params, src = int(q.effective_params), "table_II.csv"
        res = dict(key=key, method=NAMES[key], K=30, n=1000, mean_wsr=q.mean_wsr, std_wsr=q.std_wsr,
                   relative_pct=q.mean_wsr*100/old.loc["WMMSE100","mean_wsr"], effective_params=params,
                   mflops=cost.flops/1e6, mmacs=cost.macs/1e6, pid=spec["pid"], logical_cpu=6,
                   run_id=spec["run_id"], quality_source=src)
        for device in ("cpu","cuda"):
            if (key,device) in t.index:
                for statistic, val in t.loc[(key,device)].items():
                    res[f"{device}_{statistic}_ms"] = val
        if key in BATCH:
            res.update(gpu_b64_ms_rb=batch.loc[BATCH[key],"ms_rb"], b64_pid=54872)
        records.append(res)
    df = pd.DataFrame(records)
    assert len(df)==18 and df.gpu_b64_ms_rb.count()==8 and df.cuda_mean_ms.count()==16
    df["b64_pid"] = df.b64_pid.astype("Int64")
    df.to_csv(ROOT/"unified_table_II.csv", index=False)
    md(df, spec["pid"])
    points = read(ROOT/"unified_table_II.csv").set_index("key")
    for key in EXTRA:
        points.loc[key,["mean_wsr","cpu_mean_ms","pid"]] = [traj.loc[key,"mean_wsr"],t.loc[(key,"cpu"),"mean"],spec["pid"]]
    points = points.drop(index=[*LINEAR,"rzf"])[["mean_wsr","cpu_mean_ms","pid"]]
    points["pid"] = points.pid.astype(int)
    for key in points.index:
        assert points.loc[key,"cpu_mean_ms"]==t.loc[(key,"cpu"),"mean"]
        if key!="deepfp_deep":
            assert abs(points.loc[key,"mean_wsr"]-traj.loc[key,"mean_wsr"])<1e-8
    points.to_csv(ROOT/"data/fig4.csv")


if __name__=="__main__":
    (ROOT/"data").mkdir(exist_ok=True)
    main()
