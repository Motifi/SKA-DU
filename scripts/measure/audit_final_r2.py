"""Independent R2 replay from saved checkpoints. Run after training and timing."""
import hashlib
import json
import math
import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.final_r2 import NEW, OLD, OUT, PREV, ROOT, model_root, quality
from cf_mimo.evaluation.supplement import samples, head, load_method, check_and_score
from cf_mimo.models.supplement import R2_VARIANTS
from cf_mimo.paths import RUNS_ROOT
from audit_supplement import reference_wsr


def sha(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def training():
    prev_hash = pd.read_csv(PREV / "validation_audit.csv").groupby("K").validation_hash.first()
    rows, histories = [], []
    for f in ROOT.glob("*/run_1/M50_K*/best.pt"):
        folder = f.parent
        raw = torch.load(f, map_location="cpu", weights_only=False)
        a, k = raw["args"], raw["K"]
        v = a["variant"]
        assert v in R2_VARIANTS and v == folder.parents[1].name
        assert [a[t] for t in ("steps", "seed", "batch_size", "lr", "weight_decay", "max_grad_norm",
                                "deep_supervision", "deep_supervision_weight", "untie_layers",
                                "graph_C_h_mul", "graph_C_eff_mul")] == [6000, 42, 64, .0003, .0001, 1, True, .3, True, 3, 3]
        assert a["n_layers"] == a["graph_refresh_every"] == (4 if v == "gat" else int(v[1:]))
        state = json.loads((folder / "streams.json").read_text())
        prior = RUNS_ROOT / OLD / f"direct/run_1/M50_K{k}/streams.json"
        assert state == json.loads(prior.read_text())
        maps = {m for cycle in state["cycles"] for m in cycle["maps"]}
        assert not maps.intersection(set(range(42, 142)) | set(range(1000000, 1000100)))
        val = torch.load(folder / "H_val_unscaled.pt", weights_only=True, map_location="cpu")
        assert sha(val) == prev_hash[k]
        assert all(torch.isfinite(t).all() for t in raw["model_state_dict"].values())
        g = pd.read_csv(folder / "gradient_norm.csv")
        d = pd.read_csv(folder / "train_log.csv")
        assert np.array_equal(g.step, np.arange(1, 6001))
        assert np.isfinite(g.pre_clip_l2).all() and (g.pre_clip_l2 > 0).all()
        assert np.isfinite(d.values).all() and len(d) == 31 and d.step.iloc[-1] == 6000
        assert abs(d.val_wsr.max() - raw["best_val_wsr"]) < .00006
        assert abs(d[d.step == raw["step"]].val_wsr.item() - raw["best_val_wsr"]) < .00006
        histories.append(d.assign(method=v, K=k))
        norms = g.pre_clip_l2
        curve = d.set_index("step").val_wsr
        rows.append(dict(method=v, K=k, best_step=raw["step"], best_val=raw["best_val_wsr"],
                         val_5000=curve[5000], val_6000=curve[6000], change_last_1000=curve[6000] - curve[5000],
                         change_last_400=curve[6000] - curve[5600], grad_min=norms.min(),
                         grad_median=norms.median(), grad_p99=norms.quantile(.99), grad_max=norms.max(),
                         grad_clip_pct=100*(norms > a["max_grad_norm"]).mean(),
                         grad_first1000_median=norms[:1000].median(), grad_last1000_median=norms[-1000:].median(),
                         n_grad=len(g), validation_sha256=sha(val), sampler=state["sampler_state"],
                         training_topologies=len(maps), heldout_intersection=0,
                         wall_seconds=pd.read_csv(folder / "timing.csv").wall_seconds.sum()))
    assert len(rows) == 11
    audit = pd.DataFrame(rows).sort_values(["K", "method"])
    audit.to_csv(OUT / "training_audit.csv", index=False)
    pd.concat(histories).sort_values(["K", "method", "step"]).to_csv(OUT / "training_curves.csv", index=False)
    print(audit[["K", "method", "best_step", "best_val", "change_last_1000", "grad_max"]].to_string(index=False))


@torch.inference_mode()
def replay():
    frame = pd.read_csv(OUT / "samples.csv")
    summary = pd.read_csv(OUT / "summary.csv")
    rows, compare = [], []
    for k, group in frame.groupby("K"):
        cf, h, s, a = samples(int(k))
        for (key, n), data in group.groupby(["method", "budget"]):
            data = data.sort_values("sample_id")
            row = summary[(summary.K == k) & (summary.method == key) & (summary.budget == n)].iloc[0]
            assert np.array_equal(data.sample_id, np.arange(1000))
            assert np.isclose(data.wsr.mean(), row.mean_wsr, atol=1e-11, rtol=0)
            assert np.isclose(data.wsr.std(), row.std_wsr, atol=1e-11, rtol=0)
            if key not in NEW:
                continue
            info = json.loads((quality(key, k) / "inputs.json").read_text())
            assert [sha(z) for z in (h, s, a)] == [info[j] for j in ("channels", "supports", "weights")]
            model, ckpt = load_method(key, cf, model_root(key), "cuda")
            assert ckpt["sha256"] == info["sha256"]
            wsr, replayed = [], []
            for start in range(0, len(h), 10):
                sl = slice(start, start + 10)
                hb, sb, ab = h[sl].cuda(), s[sl].cuda(), a[sl].cuda()
                v = head(key, model, hb * (1 / math.sqrt(cf.noise_power)), sb, ab, cf.P_max)
                w, _, _ = check_and_score(cf, hb, sb, ab, v)
                replayed.extend(w.cpu().numpy())
                wsr.extend(reference_wsr(h[sl].numpy(), v.cpu().numpy(), a[sl].numpy(), cf.noise_power))
            err = np.abs(data.wsr.values - wsr)
            diff = np.abs(data.wsr.values - replayed)
            assert diff.max() < .005 and err.mean() < .003, (key, k, err.max(), diff.max())
            compare.append(pd.DataFrame(dict(method=key, K=k, sample_id=np.arange(1000),
                                             archived=data.wsr.values, replay=replayed, numpy128=wsr)))
            rows.append(dict(method=key, K=k, n=len(data), max_replay_delta=diff.max(),
                             numpy128_mae=err.mean(), numpy128_max_abs_delta=err.max()))
    assert len(rows) == 14 and len(frame) == 74000 and len(summary) == 74
    pd.DataFrame(rows).to_csv(OUT / "replay_audit.csv", index=False)
    pd.concat(compare, ignore_index=True).to_csv(OUT / "replay_samples.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    sweeps = pd.read_csv(OUT / "fig8/samples.csv")
    stats = pd.read_csv(OUT / "fig8/summary.csv")
    assert len(sweeps) == 47000 and len(stats) == 47
    for (sweep, x), d in sweeps.groupby(["sweep", "x"]):
        test = stats[(stats.sweep == sweep) & (stats.x == x)].iloc[0]
        assert np.array_equal(d.sample_id, np.arange(1000))
        for m in ("ska", "deepfp", "gr100"):
            assert d[m+"_power"].max() <= .200002 and d[m+"_leakage"].abs().max() == 0
            for metric, value in [("mean", d[m].mean()), ("std", d[m].std(ddof=1)),
                                  ("pct", 100*d[m].mean()/d.gr100.mean())]:
                assert abs(test[m+"_"+metric] - value) < 1e-10


if __name__ == "__main__":
    torch.set_num_threads(1)
    training()
    replay()
