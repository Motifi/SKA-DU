"""Audit experiment outputs and build descriptive, paired comparison tables."""
import os
import json
import pandas as pd
import numpy as np

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step2 import (
    JOBS, DEPTH, LOAD, ABLATE, BASES, EXTRA, ORIGINAL, LOCK, OUT, REUSE, S0, S1, SKA, KS,
    name, folder, read, read_json, record, save, sha, relative, freeze_check, PROJECT_ROOT,
)

if __package__:
    from .measure_step2 import ORDER, validate, BY_NAME, solver_spec
else:
    from measure_step2 import ORDER, validate, BY_NAME, solver_spec


def paired(y, x):
    d = np.asarray(y) - np.asarray(x)
    if d.shape != (1000,) or not np.isfinite(d).all():
        raise ValueError("Incomplete paired panel")
    half = 1.9842169515 * d.reshape(100,10).mean(1).std(ddof=1)/10
    return dict(delta=d.mean(), ci95_low=d.mean()-half, ci95_high=d.mean()+half)


def audit_training():
    cfg = read_json(LOCK)
    checked = {}
    for job in JOBS:
        key = name(job)
        src = folder(job)
        evidence = read_json(OUT/f"quality/{key}.json")
        samples = OUT/f"quality/{key}.csv"
        ckpt = src/"best.pt"
        if (sha(samples)!=evidence["samples_sha256"] or sha(ckpt)!=evidence["sha256"]
                or cfg["checkpoints"][key]!=relative(ckpt)):
            raise ValueError(key)
        checked[key] = evidence["sha256"]
        g = read(src/"gradient_norm.csv")
        if (not np.isfinite(g.pre_clip_l2).all() or not np.array_equal(g.step,np.arange(1,6001))
                or read(src/"timing.csv").steps_in_cycle.sum()!=6000):
            raise ValueError("Incomplete training")
        if job not in REUSE:
            if read_json(src/"init.json")["params"] != evidence["params"]:
                raise ValueError("Wrong parameter count")
        if job in ABLATE:
            expected = read_json(OUT/"v_initialization.json")[f"L{job[0]}_K30"]
            if read_json(src/"init.json")["v_sha256"] != expected:
                raise ValueError("V head initialization does not match Full")
    return checked


def tables():
    timing = OUT/"timing"
    spec = read_json(timing/"protocol.json")
    samples = read(timing/"samples.csv")
    validate(samples,spec)
    stats = read(timing/"summary.csv").set_index(["key","device"])
    cost = read(OUT/"cost/summary.csv").set_index("key")
    cost_raw = read(OUT/"cost/samples.csv")
    for key in ORDER:
        mask = cost_raw.key==key
        np.testing.assert_array_equal(cost_raw.loc[mask,"sample_id"],np.arange(20))
        np.testing.assert_allclose(cost_raw.loc[mask,["macs","flops"]].mean(),
                                   cost.loc[key,["macs","flops"]])
    base = read(OUT/"quality/paper_K30.csv")
    rows, scores = {}, {}
    for key in ORDER:
        item = spec["methods"][key]
        k = item["K"]
        if key in BY_NAME:
            info = read_json(OUT/f"quality/{key}.json")
            y = read(OUT/f"quality/{key}.csv")
            if info["sha256"] != item["sha256"]:
                raise ValueError(key)
        else:
            info = dict(item,effective_params=item["params"])
            y = base[base.key==key]
        np.testing.assert_array_equal(y.sample_id,np.arange(1000))
        scores[key] = y.wsr.to_numpy()
        row = dict(**info)
        row.update(n=len(y),mean_wsr=y.wsr.mean(),std_wsr=y.wsr.std(),pid=spec["pid"],
                   run_id=spec["run_id"],logical_cpu=spec["logical_cpu"],
                   macs=cost.loc[key,"macs"],flops=cost.loc[key,"flops"])
        for device in ("cpu","cuda"):
            if device=="cuda" and key.startswith("WMMSE"):
                continue
            z = samples[(samples.key==key)&(samples.device==device)]
            np.testing.assert_allclose(z.abs_wsr_diff,abs(z.wsr.to_numpy()-scores[key][:20]),
                                       rtol=0,atol=1e-10)
            for field,val in (("mean",z.ms.mean()),("std",z.ms.std()),("median",z.ms.median())):
                np.testing.assert_allclose(stats.loc[(key,device),field+"_ms"],val,rtol=0,atol=1e-9)
                row[f"{device}_{field}_ms"] = val
        rows[key] = row
    wmmse = rows["WMMSE100"]
    for item in rows.values():
        if item["K"]==30:
            item.update(retention_wmmse_pct=100*item["mean_wsr"]/wmmse["mean_wsr"],
                        cpu_speedup_vs_wmmse=wmmse["cpu_mean_ms"]/item["cpu_mean_ms"])
    def match(key, basekey):
        a,b = rows[key],rows[basekey]
        delta = dict(reference=basekey,**paired(scores[key],scores[basekey]),
                     delta_params=a["effective_params"]-b["effective_params"])
        for mode in ("cpu","cuda"):
            col = mode+"_mean_ms"
            delta[mode+"_reduction_pct"] = 100*(1-a[col]/b[col])
        return dict(**a,**delta)
    def emit(filename, keys):
        save(pd.DataFrame([rows[key] for key in keys]),OUT/filename)
    emit("table_II.csv",[*BASES,*map(name,DEPTH)])
    emit("fig4/pareto.csv",[*map(name,DEPTH),"deepfp","deepfp_large","gat","rzf",
                            *[key for key in BASES+EXTRA if solver_spec(key)[0]]])
    emit("fig3/training.csv",[f"L10_K{k}" for k in KS])
    emit("all_methods.csv",ORDER)
    ablation = [match(name(job),f"L{job[0]}_K30") for job in
                [REUSE[0],*ABLATE[:-1],REUSE[1],ABLATE[-1]]]
    save(pd.DataFrame(ablation),OUT/"table_III.csv")
    pairs = [("L4_K30","ska"),("L10_K30","L10")]
    pairs += [(f"L{l}_K30",m) for l in (4,5,10) for m in ("deepfp_large","gat","deepfp","GR100")]
    save(pd.DataFrame([match(k,b) for k,b in pairs]),OUT/"comparison.csv")
    return spec


def audit_loads():
    main = read(OUT/"fig3/samples.csv")
    cross = read(OUT/"fig7/samples.csv")
    past = read(paper.OUT/"main/samples.csv")
    old_cross = read(paper.OUT/"fig7/samples.csv")
    results = []
    def vector(df):
        np.testing.assert_array_equal(df.sample_id,np.arange(1000))
        return df.wsr.to_numpy()
    for k in KS:
        new = vector(main[(main.K==k)&(main.key==SKA)])
        prior = vector(past[(past.K==k)&(past.algorithm==paper.LABEL["L10"])])
        results.append(dict(K=k,mode="per_K",train_K=k,mean_wsr=new.mean(),
                            paper_mean=prior.mean(),**paired(new,prior)))
        prior = vector(old_cross[(old_cross.K==k)&(old_cross.algorithm==paper.TRANSFER["fixed"])])
        fixed = vector(cross[(cross.K==k)&(cross.key==SKA)&(cross.train_K==50)])
        results.append(dict(K=k,mode="K50_transfer",train_K=50,mean_wsr=fixed.mean(),
                            paper_mean=prior.mean(),**paired(fixed,prior)))
        for src,alg in ((50,SKA),(30,SKA),(30,"deepfp"),(30,"gat")):
            y = vector(cross[(cross.K==k)&(cross.key==alg)&(cross.train_K==src)])
            ref = vector(main[(main.K==k)&(main.key==alg)])
            if src==k:
                np.testing.assert_array_equal(y,ref)
    save(pd.DataFrame(results),OUT/"fig3/paper_deltas.csv")
    for k in (10,30):
        df = read(OUT/f"fig5/rates_K{k}.csv")
        if len(df)!=5*k*1000 or df.duplicated(["key","sample_id","user_id"]).any():
            raise ValueError("Invalid user panel")
        for key,group in df.groupby("key"):
            y = vector(main[(main.K==k)&(main.key==key)])
            np.testing.assert_allclose((group.alpha*group.rate).to_numpy().reshape(1000,k).sum(1),
                                       y,atol=.01,rtol=0)
    trace = read(OUT/"fig6/validation.csv")
    if not trace.groupby("key").size().eq(31).all() or trace.key.nunique()!=16:
        raise ValueError("Invalid convergence data")


def archive_ood():
    for fig,fields in ((8,["channels","supports","weights"]),(9,["drop","support"])):
        dest = OUT/f"fig{fig}"
        current = read(dest/"inputs.csv").set_index(["panel","x"]).sort_index()
        prior = read(S0/f"evaluation/fig{fig}_inputs.csv").set_index(["panel","x"]).sort_index()
        pd.testing.assert_frame_equal(current[fields],prior[fields])
        metrics = read(dest/"summary.csv")
        old = read(paper.OUT/f"fig{fig}/summary.csv").rename(columns={"sweep":"panel"})
        if fig==9:
            old["x"] = old.x_percent/100
        pivot = old.pivot(index=["panel","x"],columns="algorithm",values="mean_wsr")
        result = metrics.join(pivot,on=["panel","x"],validate="one_to_one")
        np.testing.assert_allclose(result.full_mean,result[paper.LABEL["L10"]],atol=1e-9,rtol=0)
        if result.isna().any().any():
            raise ValueError("Missing R3 reference")
        cols = ["panel","x","sample_id"]
        earlier = read(S0/f"evaluation/fig{fig}_samples.csv").set_index(cols).sort_index()
        current = read(dest/"samples.csv").set_index(cols).sort_index()
        pd.testing.assert_index_equal(earlier.index,current.index)
        np.testing.assert_array_equal(earlier.full_wsr,current.full_wsr)
        joined = current[["wsr"]].assign(step0_wsr=earlier.wsr,delta_vs_step0=current.wsr-earlier.wsr)
        save(joined.reset_index(),dest/"step0_paired.csv")
        changes = []
        for (panel,x),g in joined.groupby(level=["panel","x"]):
            effect = paired(g.wsr,g.step0_wsr)
            changes.append(dict(panel=panel,x=x,step0_mean=g.step0_wsr.mean(),
                                delta_vs_step0=effect["delta"],step0_ci_low=effect["ci95_low"],
                                step0_ci_high=effect["ci95_high"]))
        result = result.merge(pd.DataFrame(changes),on=["panel","x"],validate="one_to_one")
        save(result,dest/"comparison.csv")


def main():
    freeze_check()
    for p, digest in read_json(OUT/"protected.json").items():
        if sha(PROJECT_ROOT/p) != digest:
            raise ValueError(f"Archived input changed: {p}")
    hashes = audit_training()
    spec = tables()
    audit_loads()
    archive_ood()
    cfg = read_json(LOCK)
    cfg.update(checkpoint_sha256=hashes,complete=True,
               baseline_sha256={key:sha(PROJECT_ROOT/path) for key,path in cfg["baseline_checkpoints"].items()},
               main_by_K={str(k):cfg["checkpoints"][f"L10_K{k}"] for k in KS},
               tests={str(k):read_json(OUT/f"inputs/K{k}.json") for k in KS},
               timing_pid=spec["pid"], timing_run=spec["run_id"], logical_cpu=spec["logical_cpu"])
    if cfg != read_json(LOCK):
        pending = OUT/"config.next.json"
        record(cfg,pending)
        os.replace(pending,LOCK)
    files = ["table_II","table_III","all_methods","comparison","fig3/summary","fig3/paper_deltas",
             "fig4/pareto","fig5/quintiles","fig5/percentiles_K10","fig5/percentiles_K30",
             "fig6/validation","fig7/summary","fig8/comparison","fig9/comparison"]
    record({f:json.loads(read(OUT/(f+".csv")).to_json(orient="records",double_precision=15))
            for f in files}, OUT/"summary.json")
    print("Verified all 17 SKA-DGU checkpoints, 5 loads, 69 OOD coordinates and timing process",spec["pid"])


if __name__ == "__main__":
    main()
