"""Independent R3 integrity checks, including complex128 NumPy rescoring of sampled beams."""
import argparse
import hashlib
import math
import random
import sys

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r3 import (
    KS, LABEL, MAIN, OUT, R2, TRANSFER, TRIALS, dataset, fp_dir, inputs, load_net, predict,
    quality, read_json, reference, save, selected, sha,
)
from cf_mimo.evaluation.supplement import check_and_score
from cf_mimo.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts/evaluate"))
import r2_channels as channels


def check_seeds():
    rng = random.Random(42)
    rows = []
    for cycle in range(5):
        ts = [rng.randint(0, 10**9) for _ in range(200)]
        fs = [rng.randint(0, 10**9) for _ in range(200)]
        rows.extend(dict(cycle=cycle + 1, topology=t, fade_base=f) for t, f in zip(ts, fs))
    topologies = {d["topology"] for d in rows}
    fades = {d["fade_base"]+j for d in rows for j in range(40)}
    val_f = {2_000_000 + i*10_000 + j for i in range(100) for j in range(3)}
    assert topologies.isdisjoint(set(range(42, 142)) | set(range(1_000_000, 1_000_100)))
    assert fades.isdisjoint(val_f | set(range(10042, 10142)))
    save(pd.DataFrame(rows), OUT / "deepfp_train_seeds.csv")
    hashes = []
    for tag in TRIALS:
        root = fp_dir(tag, 30)
        val = torch.load(root / "H_val_scaled.pt", map_location="cpu", weights_only=False)
        assert tuple(val.shape) == (300, 50, 4, 30)
        hashes.append(hashlib.sha256(val.numpy().tobytes()).hexdigest())
    assert len(set(hashes)) == 1
    print("300 validation channels:", hashes[0], "no train/validation/test seed overlap")


def provenance():
    rows = []
    tag = selected()
    for k in KS:
        for key in ("L10", "gat", "deepfp"):
            md = read_json(quality(key, k) / "inputs.json")
            path = (fp_dir(tag, k) / "best.pt" if key == "deepfp" else
                    PROJECT_ROOT / "runs/tcom_final_r2" / key / "run_1" / f"M50_K{k}/best.pt")
            if key != "deepfp" or tag == "original":
                assert md["sha256"] == sha(path)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            rows.append(dict(algorithm=LABEL[key], K=k, step=ck["step"], sha256=sha(path),
                path=path.relative_to(PROJECT_ROOT).as_posix(),
                **{name: md[name] for name in ("channels", "supports", "weights")}))
    save(pd.DataFrame(rows), OUT / "provenance.csv")


def numpy_wsr(h, v, a, noise):
    b, m, n, k = h.shape
    g = h.reshape(b, m*n, k).astype(np.complex128).conj().transpose(0, 2, 1) @ (
        v.reshape(b, m*n, k).astype(np.complex128))
    power = np.abs(g)**2
    desired = np.diagonal(power, axis1=1, axis2=2).copy()
    power[:, np.arange(k), np.arange(k)] = 0
    return (np.log2(1 + desired / (power.sum(-1)+noise+1e-20)) * a.astype(float)).sum(-1)


@torch.inference_mode()
def replay():
    rows = []
    all8 = pd.read_csv(OUT / "fig8/samples.csv")
    all7 = pd.read_csv(OUT / "fig7/samples.csv")
    for panel in ["transfer", "rayleigh", "rician", "los", "nominal"]:
        if panel in ("transfer", "nominal"):
            k = 10 if panel == "transfer" else 30
            cf, h, s, a = dataset(k)
            train_k = 50 if panel == "transfer" else k
        else:
            x = 4. if panel == "los" else 9.5
            cf, h, s, a = channels.data(panel, x)
            train_k = k = 30
        for key in ("L10", "gat", "deepfp"):
            model = load_net(key, train_k, "cuda")
            if panel == "transfer":
                name = TRANSFER["fixed" if key == "L10" else key]
                expected = all7[(all7.K == k) & (all7.algorithm == name)].sort_values("sample_id").wsr.to_numpy()
            elif panel == "nominal":
                expected = pd.read_csv(OUT / "main/samples.csv")
                expected = expected[(expected.K == k) & (expected.algorithm == LABEL[key])].wsr.to_numpy()
            else:
                expected = all8[(all8.sweep == panel) & (all8.algorithm == LABEL[key]) &
                                (all8.x == x)].sort_values("sample_id").wsr.to_numpy()
            assert len(expected) == 1000
            for start in (0, 490, 990):
                sl = slice(start, start + 10)
                hb, sb, ab = (t[sl].cuda() for t in (h, s, a))
                v = predict(key, model, hb*(1/math.sqrt(cf.noise_power)), sb, ab, cf, start)
                w, p, l = check_and_score(cf, hb, sb, ab, v)
                dbl = numpy_wsr(h[sl].numpy(), v.cpu().numpy(), a[sl].numpy(), cf.noise_power)
                rows.append(pd.DataFrame(dict(panel=panel, algorithm=LABEL[key], K=k,
                    sample_id=np.arange(start, start+10), stored=expected[sl], replay=w.cpu().numpy(),
                    numpy128=dbl, max_power=p.cpu().numpy(), leakage=l.cpu().numpy())))
    df = pd.concat(rows, ignore_index=True)
    df["abs_replay"] = abs(df.replay - df.stored)
    df["abs_numpy"] = abs(df.replay - df.numpy128)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    assert df.abs_numpy.max() < .05 and df.abs_replay.max() < .01
    save(df, OUT / "independent_audit.csv")
    print(df[["abs_replay", "abs_numpy", "max_power", "leakage"]].max())


def statistics():
    for panel, group in [("main", ["K"]), ("fig7", ["K"]), ("fig8", ["sweep", "x"]),
                         ("fig9", ["panel", "x_percent"])]:
        src = pd.read_csv(OUT / panel / "samples.csv")
        targets = pd.read_csv(OUT / ("compare_wsr.csv" if panel == "main" else f"{panel}/summary.csv"))
        keys = group + ["algorithm"]
        assert not src.duplicated(keys + ["sample_id"]).any()
        assert np.array_equal(src.sample_id, src.map_idx * 10 + src.fade_idx)
        assert src.map_idx.between(0, 99).all() and src.fade_idx.between(0, 9).all()
        assert np.isfinite(src.wsr).all() and src.wsr.min() >= 0
        if "leakage" in src:
            assert src.leakage.max() == 0 and src.max_power.max() < .200002
        dest = targets.set_index(keys)
        assert len(src) == 1000 * len(dest)
        for pos, group_df in src.groupby(keys):
            values = group_df.wsr.to_numpy()
            assert len(values) == 1000
            np.testing.assert_allclose(dest.loc[pos, ["mean_wsr", "std_wsr"]].to_numpy(float),
                                       [values.mean(), values.std(ddof=1)], atol=1e-10, rtol=0)
        print(panel, len(src), "observations", len(targets), "groups")
        if panel == "fig9":
            # Pair within realization before estimating uncertainty across maps.
            paired = src.pivot(index=["panel", "x_percent", "map_idx", "fade_idx"],
                               columns="algorithm", values="wsr")
            delta = paired[LABEL["L10"]] - paired[LABEL["gat"]]
            maps = delta.groupby(level=[0, 1, 2]).mean()
            diag = maps.groupby(level=[0, 1]).agg(["size", "mean", "sem"]).reset_index()
            assert diag["size"].eq(100).all()
            save(diag.rename(columns={"size": "topologies", "mean": "ska_minus_gat",
                                      "sem": "paired_topology_se"}), OUT / "fig9/paired.csv")
    df = pd.read_csv(OUT / "fig5/rates_K30.csv")
    for k, d in df.groupby("quintile"):
        assert len(d) == 12000
        means = d.groupby("algorithm").rate.mean()
        tab = pd.read_csv(OUT / "fig5/quintiles.csv").set_index("quintile")
        np.testing.assert_allclose(100*means[LABEL["L10"]]/means[LABEL["WMMSE100"]],
                                   tab.loc[k, "retention_pct"])
    df = pd.read_csv(OUT / "fig5/rates_K10.csv")
    for key, d in df.groupby("algorithm"):
        assert len(d) == 10000 and d.rate.min() >= 0
        t = pd.read_csv(OUT / "fig5/percentiles.csv").set_index("algorithm")
        np.testing.assert_allclose(np.percentile(d.rate, [5, 10, 50]), t.loc[key, ["p05", "p10", "p50"]])
    for filename, old in [("table_III", "ablation"), ("table_IV", "graph")]:
        frame = pd.read_csv(OUT / f"{filename}.csv")
        base = pd.read_csv(R2 / f"{old}.csv")
        for col in base.select_dtypes("number"):
            np.testing.assert_allclose(frame[col], base[col], equal_nan=True, rtol=0, atol=1e-12)
    for file in OUT.rglob("*.csv"):
        if "DeepFP-CF" in file.read_text(encoding="utf-8"):
            raise ValueError(f"Legacy algorithm label in {file}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds-only", action="store_true")
    args = p.parse_args()
    check_seeds()
    if not args.seeds_only:
        provenance()
        statistics()
        replay()
