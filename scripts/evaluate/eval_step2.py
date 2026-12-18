"""Step 2 per-checkpoint, load-transfer, CDF and paired validation data."""
import argparse
import math
import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.heads import sinr_metric
from cf_mimo.evaluation.step2 import (
    DEPTH, LOAD, ABLATE, JOBS, BASES, EXTRA, ORIGINAL, KS, LOCK, OUT, REUSE, S1, SKA,
    checked, folder, inputs, name, panel, read, read_json, record, relative, save, sha, witness,
)
from cf_mimo.evaluation.supplement import check_and_score, head
from cf_mimo.models.supplement import COMPACT
from cf_mimo.paths import RUNS_ROOT

R3 = paper.OUT
RATES = ("WMMSE100", "GR100", SKA, "deepfp", "gat")
IDS = np.arange(1000)


def reference(key, k):
    if key.startswith(("WMMSE", "GR")):
        prefix, title = ("WMMSE", "WMMSE") if key.startswith("WMMSE") else ("GR", "G-R-WMMSE")
        df = paper.archived()
        df = df[(df.method == title) & (df.budget == int(key[len(prefix):])) & (df.K == k)]
        np.testing.assert_array_equal(df.sample_id, IDS)
        return df.wsr.to_numpy()
    return paper.reference(key, k)


def verify_panel(k):
    data = panel(k)
    hashes = inputs(*data[1:])
    for method in ("L10", "gat", "deepfp") + (("deepfp_large", "rzf", "ska") if k == 30 else ()):
        path = paper.quality(method, k) / "inputs.json"
        meta = read_json(path)
        if any(meta[key] != value for key, value in hashes.items()):
            raise ValueError(path)
    for solver in ("WMMSE", "G-R-WMMSE"):
        path = paper.PREV / f"solvers/{solver}_K{k}/inputs.json"
        if path.exists():
            meta = read_json(path)
            if any(meta[key] != value for key, value in hashes.items()):
                raise ValueError(path)
    record(hashes, OUT / f"inputs/K{k}.json")
    return data


def baseline_archive():
    if paper.selected() != "original":
        raise ValueError("Unexpected paper DeepFP selection")
    rows = []
    for key in BASES + EXTRA + ORIGINAL:
        values = reference(key, 30)
        rows.append(pd.DataFrame(dict(key=key, sample_id=IDS, K=30, map_idx=IDS//10,
                                      fade_idx=IDS%10, wsr=values)))
    df = pd.concat(rows, ignore_index=True)
    table = read(R3 / "table_II.csv").set_index("algorithm")
    for key in BASES + ORIGINAL:
        ref = table.loc[paper.LABEL[key]]
        y = df.loc[df.key == key, "wsr"]
        np.testing.assert_allclose([y.mean(), y.std()], [ref.mean_wsr, ref.std_wsr], rtol=0, atol=1e-9)
    save(df, OUT / "quality/paper_K30.csv")


@torch.inference_mode()
def score(model, data):
    cf, h, s, a = data
    results, rates = [], []
    for i in range(0, 1000, 10):
        hb, sb, ab = (x[i:i+10].cuda() for x in (h, s, a))
        v = head(COMPACT, model, hb * (1/math.sqrt(cf.noise_power)), sb, ab, cf.P_max)
        w, p, leak = check_and_score(cf, hb, sb, ab, v)
        r = torch.log2(1 + sinr_metric(cf, hb, v, sb, ab, cf.noise_power).double())
        torch.testing.assert_close((r * ab.double()).sum(1), w)
        mask = model.last_edge_mask.bool()
        if (sb.bool() & ~mask).any():
            raise ValueError("Serving edge missing")
        results.append(torch.stack([w, p, leak, mask.sum((1,2)), sb.sum((1,2))], 1).cpu().numpy())
        rates.append(r.cpu().numpy())
    df = pd.DataFrame(np.concatenate(results), columns=["wsr", "max_power", "leakage", "edges", "serving"])
    return df.assign(K=cf.K, sample_id=IDS, map_idx=IDS//10, fade_idx=IDS%10), np.concatenate(rates)


def one(job, data):
    key = name(job)
    file = OUT / f"quality/{key}.csv"
    done = file.with_suffix(".json")
    model, meta = checked(job, data[0], "cuda")
    if done.exists():
        saved = read_json(done)
        if meta["sha256"] != saved["sha256"] or sha(file) != saved["samples_sha256"]:
            raise ValueError(key)
        return saved
    df, r = score(model, data)
    if job in REUSE:
        c = read_json(LOCK)["C_STAR"]
        ref = read(S1 / f"quality/L{job[0]}_C{c}/test_C{c}.csv")
        np.testing.assert_array_equal(df.edges, ref.edges)
        np.testing.assert_allclose(df.wsr, ref.wsr, atol=1e-9, rtol=0)
    if job[0] == 10 and job[1] in (10, 30) and job[2] == "full":
        save(pd.DataFrame(r, columns=[f"u{i}" for i in range(job[1])]), OUT / f"quality/{key}_rates.csv")
    save(df.assign(key=key), file)
    meta.update(n=len(df), mean_wsr=df.wsr.mean(), std_wsr=df.wsr.std(), edges_per_ue=df.edges.mean()/job[1],
                max_power=df.max_power.max(), leakage=df.leakage.max(), samples_sha256=sha(file))
    record(meta, done)
    print(key, meta["mean_wsr"], meta["minutes"], flush=True)
    return meta


def load_samples(key, k):
    return read(OUT / f"quality/L10_K{k}.csv").wsr.to_numpy() if key == SKA else reference(key, k)


def grouping(energy):
    order = np.argsort(-energy, axis=1, kind="stable")
    return np.argsort(order, axis=1) // (energy.shape[1]//5) + 1


def rates(k, data):
    done = OUT / f"fig5/complete_K{k}.json"
    tag = sha(folder((10,k,"full"))/"best.pt")
    if done.exists():
        info = read_json(done)
        if info["sha256"] != tag or any(sha(done.parent/p)!=h for p,h in info["files"].items()):
            raise ValueError("CDF provenance mismatch")
        return
    cf, h, s, a = data
    energy = (h.abs().double().square()).sum((1,2)).numpy()
    q = grouping(energy)
    archive = read(R3 / f"fig5/rates_K{k}.csv")
    raw, audits, statistics, curves, groups = [], [], [], [], []
    for key in RATES:
        scores = load_samples(key, k)
        if key == SKA:
            r = read(OUT / f"quality/L10_K{k}_rates.csv").to_numpy()
            source = "step2"
        elif paper.LABEL[key] in archive.algorithm.values:
            block = archive[archive.algorithm == paper.LABEL[key]].sort_values(["sample_id", "user_id"])
            np.testing.assert_array_equal(block.alpha.to_numpy().reshape(1000,k), a.numpy())
            np.testing.assert_array_equal(q, block.quintile.to_numpy().reshape(1000,k))
            r = block.rate.to_numpy().reshape(1000,k)
            source = "R3 fig5"
        elif key == "GR100":
            p = paper.PREV / f"solvers/G-R-WMMSE_K{k}"
            values = []
            for sid in IDS:
                with np.load(p / f"{sid:04d}.npz") as item:
                    values.append(item["rates"])
            r, source = np.stack(values), "archived solver NPZ"
        else:
            # The original K30 Fig.5 saved no per-user array for GAT or DeepFP.
            _, r = paper.score(key, k, *data)
            source = "restored from R3 weights"
        if r.shape != (1000, k) or not np.isfinite(r).all() or r.min() < 0:
            raise ValueError((key, k))
        check = (r * a.numpy().astype(float)).sum(1)
        np.testing.assert_allclose(check, scores, atol=.01, rtol=0)
        audits.append(dict(key=key, K=k, source=source, max_wsr_error=abs(check-scores).max()))
        ids = np.repeat(IDS, k)
        raw.append(pd.DataFrame(dict(K=k, key=key, sample_id=ids, map_idx=ids//10, fade_idx=ids%10,
                                     user_id=np.tile(np.arange(k),1000), alpha=a.numpy().ravel(),
                                     energy=energy.ravel(), quintile=q.ravel(), rate=r.ravel())))
        p05, p10, p50 = np.quantile(r, [.05, .10, .50])
        statistics.append(dict(K=k, key=key, n=r.size, p05=p05, p10=p10, p50=p50, mean=r.mean()))
        curves.append(pd.DataFrame(dict(K=k, key=key, rate=np.sort(r.ravel()), cdf=np.arange(1,r.size+1)/r.size)))
        if key == "WMMSE100":
            base = r
        if k == 30:
            for i in range(1,6):
                mask = q == i
                ref, actual = base[mask].mean(), r[mask].mean()
                groups.append(dict(K=k, quintile=i, key=key, n=int(mask.sum()), wmmse_mean=ref,
                                   mean=actual, retention_pct=100*actual/ref))
    for label, values in (("rates", raw), ("cdf", curves)):
        save(pd.concat(values, ignore_index=True), OUT / f"fig5/{label}_K{k}.csv")
    save(pd.DataFrame(audits), OUT / f"fig5/audit_K{k}.csv")
    save(pd.DataFrame(statistics), OUT / f"fig5/percentiles_K{k}.csv")
    if groups:
        save(pd.DataFrame(groups), OUT / "fig5/quintiles.csv")
    files = list(done.parent.glob(f"*_K{k}.csv"))
    if groups:
        files.append(done.parent/"quintiles.csv")
    record(dict(sha256=tag,files={p.name:sha(p) for p in files}),done)


def distribution(f):
    return f.groupby(["key", "train_K", "K"], sort=False).wsr.agg(
        n="size", mean_wsr="mean", std_wsr="std").reset_index()


def loads():
    paper_raw = read(R3 / "main/samples.csv")
    main, cross = [], []
    for k in KS:
        data = verify_panel(k)
        if k != 30:
            one((10,k,"full"), data)
        for key in RATES:
            y = load_samples(key,k)
            if key != SKA:
                a = paper_raw[(paper_raw.K == k) & (paper_raw.algorithm == paper.LABEL[key])]
                np.testing.assert_allclose(a.wsr, y, atol=1e-9, rtol=0)
            main.append(pd.DataFrame(dict(key=key, sample_id=IDS, map_idx=IDS//10, fade_idx=IDS%10,
                                          K=k, train_K=0 if key in ("WMMSE100","GR100") else k, wsr=y)))
        if k in (10, 30):
            rates(k, data)
        for key, src in ((SKA,50), (SKA,30), ("deepfp",30), ("gat",30)):
            path = OUT / f"fig7/{key}_from{src}_to{k}.csv"
            ckpt = (folder((10,src,"full")) / "best.pt" if key == SKA else
                    RUNS_ROOT.parent / read_json(LOCK)["baseline_checkpoints"][f"{key}_K{src}"])
            if path.exists():
                block = read(path)
            else:
                if k == src:
                    block = pd.DataFrame(dict(sample_id=IDS,map_idx=IDS//10,fade_idx=IDS%10,
                                              wsr=load_samples(key,k)))
                elif key == SKA:
                    model, _ = checked((10,src,"full"), data[0], "cuda")
                    block = score(model, data)[0]
                else:
                    block = paper.score(key,src,*data)[0]
                block = block[["sample_id","map_idx","fade_idx","wsr"]].assign(
                    key=key, train_K=src, K=k, checkpoint_sha256=sha(ckpt))
                save(block,path)
            if (not block.checkpoint_sha256.eq(sha(ckpt)).all() or
                    not np.isfinite(block.wsr).all() or not np.array_equal(block.sample_id, IDS)):
                raise ValueError(path)
            cross.append(block)
            print("Fig7", key, src, k, round(block.wsr.mean(),4), flush=True)
    for group, frames in (("fig3",main), ("fig7",cross)):
        df = pd.concat(frames, ignore_index=True)
        save(df, OUT / group / "samples.csv")
        save(distribution(df), OUT / group / "summary.csv")


def history():
    source = read(R3 / "convergence_v2_K30.csv").dropna(subset=["val_wsr_raw"])
    ref = torch.load(witness(30) / "H_val_scaled.pt", map_location="cpu")
    rows = []
    def add(key, path, old=False):
        if not torch.equal(ref, torch.load(path / "H_val_scaled.pt",map_location="cpu")):
            raise ValueError(path)
        log = read(path / "train_log.csv")
        if log.step.tolist() != [1, *range(200,6001,200)]:
            raise ValueError(key)
        raw = torch.load(path / "best.pt",map_location="cpu",weights_only=False)["args"]
        if old:
            orig = source[source.style_key == key]
            np.testing.assert_array_equal(log.step, orig.step)
            np.testing.assert_allclose(log.val_wsr, orig.val_wsr_raw, atol=.000051, rtol=0)
        rows.append(log[["step","val_wsr"]].assign(key=key, source=relative(path / "train_log.csv"),
                    seed=raw["seed"], batch_size=raw["batch_size"], lr=raw["lr"], val_equal=True))
    for j in DEPTH + ABLATE:
        add(name(j), folder(j))
    for key in ("deepfp", "arm1", "arm2"):
        sub = "deepfp_cf" if key == "deepfp" else key
        add(key, RUNS_ROOT / f"convergence_k30/{sub}/run_1/M50_K30", True)
    save(pd.concat(rows,ignore_index=True), OUT / "fig6/validation.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("depth","loads","ablation"))
    phase = parser.parse_args().phase
    torch.set_num_threads(1)
    if phase == "loads":
        loads()
    else:
        data = verify_panel(30)
        if phase == "depth":
            baseline_archive()
        rows = [one(j, data) for j in (DEPTH if phase=="depth" else ABLATE)]
        if phase == "ablation":
            history()
            for depth in (4, 10):
                digests = {read_json(folder(j)/"init.json")["v_sha256"] for j in ABLATE if j[0]==depth}
                if len(digests) != 1:
                    raise ValueError("Ablation initialization mismatch")
            rows = [read_json(OUT / f"quality/{name(j)}.json") for j in JOBS]
        save(pd.DataFrame(rows), OUT / f"quality/{phase}.csv")


if __name__ == "__main__":
    main()
