"""R3 paired Fig. 8/9 replay. One immutable record per plotted point."""
import hashlib
import math

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation import final_r3 as paper
from cf_mimo.evaluation.step0_gate import GRID, paired_rows, paired_stats
from cf_mimo.evaluation.step2 import OUT, LOCK, checked, read, read_json, record, save, sha
from cf_mimo.evaluation.util import _prepare_weights
from cf_mimo.models.supplement import COMPACT

if __package__:
    from . import r2_channels as chan, r3_robustness as csi
else:
    import r2_channels as chan
    import r3_robustness as csi


def digest(a):
    if isinstance(a, torch.Tensor):
        a = a.cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


def point(fig, key, x, meta, hashes, ref, inference, gr=None):
    root = OUT / f"fig{fig}/points"
    stem = f"{key}_{int(round(x*100)):04d}"
    path, status = root / f"{stem}.csv", root / f"{stem}.json"
    identity = dict(panel=key, x=x, sha256=meta["sha256"], inputs=hashes)
    if status.exists():
        saved = read_json(status)
        if (saved["identity"] != identity or sha(path) != saved["samples_sha256"]):
            raise ValueError(stem)
        df = read(path)
        np.testing.assert_array_equal(df.full_wsr, ref.wsr)
    else:
        df = paired_rows(inference(), ref).assign(panel=key, x=x)
        save(df, path)
    metrics = dict(panel=key, x=x, **paired_stats(df))
    if gr is not None:
        metrics.update(gr100=gr, pct=100*metrics["mean_wsr"]/gr, full_pct=100*metrics["full_mean"]/gr,
                       delta_pp=100*metrics["delta"]/gr)
    record(dict(identity=identity, samples_sha256=sha(path), metrics=metrics), status)
    print(fig, stem, round(metrics["mean_wsr"],4), round(metrics["delta"],4), flush=True)
    return df, metrics, dict(panel=key, x=x, **hashes)


def collate(fig, points):
    frames, stats, audit = zip(*points)
    df = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(stats)
    expected = {k:v for k,v in GRID.items() if (k in chan.TRANS)==(fig == 8)}
    if (summary.groupby("panel").size().to_dict() != expected or
            df.duplicated(["panel","x","sample_id"]).any() or not summary.n.eq(1000).all()):
        raise ValueError("Bad replay grid")
    for label, rows in (("samples",df), ("summary",summary), ("inputs",pd.DataFrame(audit))):
        save(rows, OUT / f"fig{fig}/{label}.csv")


def fig8(model, meta):
    source = paper.OUT / "fig8"
    hashes = read(source / "inputs.csv").set_index(["sweep","x"])
    baseline = read(source / "samples.csv")
    groups = baseline[baseline.algorithm == paper.LABEL["L10"]].groupby(["sweep","x"])
    archive = read(source / "summary.csv").set_index(["sweep","x","algorithm"])
    points = []
    for label, x in chan.POINTS:
        key = (label, x)
        archived = chan.NOMINAL if key == ("los",0.) else key
        cf, h, s, a = chan.data(*key)
        inp = paper.inputs(h,s,a)
        for field in inp:
            if inp[field] != hashes.loc[archived,field]:
                raise ValueError(f"Fig8 {key} {field}")
        gr = archive.loc[(*key,paper.LABEL["GR100"]), "mean_wsr"]
        if sha(chan.path("gr", *archived)) != hashes.loc[archived,"solver_sha256"]:
            raise ValueError("GR reference mismatch")
        ref = groups.get_group(key)
        def infer():
            values = []
            for i in range(0,1000,10):
                hb,sb,ab = (t[i:i+10].cuda() for t in (h,s,a))
                beam = paper.predict(COMPACT, model, hb*(1/math.sqrt(cf.noise_power)),sb,ab,cf,i)
                values.append(torch.stack(paper.check_and_score(cf,hb,sb,ab,beam),1).cpu().numpy())
            return np.concatenate(values)
        block = point(8,label,x,meta,inp,ref,infer,gr)
        if archived == chan.NOMINAL:
            np.testing.assert_array_equal(block[0].wsr,read(OUT/"quality/L10_K30.csv").wsr)
        points.append(block)
    collate(8,points)


def fig9(model, meta, cf, raw):
    root = paper.OUT / "fig9"
    protocol = read_json(root / "networks/protocol.json")
    if (protocol["mask_seed"] != csi.MASK_SEED or protocol["channels"] != digest(raw)
            or protocol["dtype"] != "torch.complex64"):
        raise ValueError("Fig9 protocol mismatch")
    baseline = read(root / "samples.csv")
    groups = baseline[baseline.algorithm==paper.LABEL["L10"]].groupby(["panel","x_percent"])
    true = raw.cuda() * (1/math.sqrt(cf.noise_power))
    support = csi.associate(cf,true,False)
    points = []
    for label, level, est in csi.corruptions(true, support):
        s = csi.associate(cf,est,False) if level else support
        file = csi.point_path(root/"networks",label,level)
        with np.load(file) as stored:
            hashes = dict(channels=digest(raw), archive_npz=sha(file))
            for field, packed in (("drop",csi.packed(est==0)), ("support",csi.packed(s>.5))):
                np.testing.assert_array_equal(packed,stored[field])
                hashes[field] = digest(packed)
                if hashes[field] != digest(stored[field]):
                    raise ValueError(field)
            historic = stored["L10"][:,0]
            # Reconstruct R3's estimator input using its packed mask and true H.
            mask = np.unpackbits(stored["drop"],count=true.numel()).reshape(true.shape)
            original = true.masked_fill(torch.from_numpy(mask).cuda().bool(), 0.)
            hashes.update(estimate=digest(est), alpha_est=digest(_prepare_weights(est)))
            if hashes["estimate"] != digest(original) or hashes["alpha_est"] != digest(_prepare_weights(original)):
                raise ValueError("Estimate reconstruction mismatch")
        for key in (csi.PANELS if not level else (label,)):
            ref = groups.get_group((key,level))
            np.testing.assert_array_equal(ref.wsr,historic)
            def infer():
                return csi.point_metrics(paper,cf,true,est,s,{COMPACT:model},COMPACT)
            points.append(point(9,key,level/100,meta,hashes,ref,infer))
    collate(9,points)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cf,h,s,a = chan.base()
    if paper.inputs(h,s,a) != read_json(LOCK)["test_K30"]:
        raise ValueError("Changed inputs")
    model,meta = checked((10,30,"full"),cf,"cuda")
    fig8(model,meta)
    fig9(model,meta,cf,h)


if __name__ == "__main__":
    main()
