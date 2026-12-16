"""Read-only R2 inputs, validated checkpoints, and canonical TCOM labels."""
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.checkpoints import build_deepfp_cf
from cf_mimo.evaluation.config import EvalConfig
from cf_mimo.evaluation.datasets import generate_test_set
from cf_mimo.evaluation.final_r2 import OUT as R2, PREV, model_root, quality
from cf_mimo.evaluation.heads import sinr_metric
from cf_mimo.evaluation.supplement import check_and_score, head, load_method, samples
from cf_mimo.models.deepfp_journal import JournalDeepFP, gaussian_start
from cf_mimo.paths import RESULTS_ROOT, RUNS_ROOT
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B

OUT = RESULTS_ROOT / "tcom_final_r3"
TRAIN = RUNS_ROOT / "tcom_final_r3"
KS = (10, 20, 30, 40, 50)
LABEL = {"WMMSE5": "WMMSE (5 iters)", "WMMSE100": "WMMSE (100 iters)",
         "GR100": "G-R-WMMSE (100 iters)", "GR10": "G-R-WMMSE (10 iters)",
         "L10": "SKA-DU (L=10)", "ska": "SKA-DU (L=4)", "gat": "Bipartite-GAT",
         "deepfp": "DeepFP", "deepfp_large": "DeepFP-Large", "rzf": "Fast RZF (V^(0))"}
MAIN = ("WMMSE100", "L10", "GR100", "deepfp", "gat")
TRANSFER = {"WMMSE100": "WMMSE (100 iters), per-K",
            "L10": "SKA-DU (L=10, trained per K)",
            "fixed": "SKA-DU (L=10, trained at K=50)",
            "deepfp": "DeepFP (trained at K=50)", "gat": "Bipartite-GAT (trained at K=50)"}
TRIALS = ("original", "aligned", "journal")
MIN_GAIN = 1.5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(df, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def inputs(h, s, a):
    return {key: hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
            for key, t in zip(("channels", "supports", "weights"), (h, s, a))}


def dataset(k):
    cf, h, s, a = samples(k)
    meta = read_json(quality("L10", k) / "inputs.json")
    assert all(meta[key] == val for key, val in inputs(h, s, a).items())
    return cf, h, s, a


def select(scores):
    if set(scores) != set(TRIALS) or not np.isfinite(list(scores.values())).all():
        raise ValueError("All three complete validation runs are required")
    best = max(TRIALS, key=scores.get)
    return best if scores[best] - scores["original"] >= MIN_GAIN else "original"


def selected():
    data = read_json(OUT / "decision.json")
    if data["selected"] != select(data["validation"]):
        raise ValueError("Invalid validation decision")
    return data["selected"]


def fp_dir(tag, k, large=False):
    if tag == "original":
        root = RUNS_ROOT / ("tcom_supplement_20261208/deepfp_large" if large else "deepfp_cf")
    elif tag in TRIALS:
        root = TRAIN / (tag + ("_large" if large else ""))
    else:
        raise ValueError(tag)
    return root / "run_1" / f"M50_K{k}"


def fp_checkpoint(tag, k, large=False):
    d = fp_dir(tag, k, large)
    best = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    last = torch.load(d / "latest.pt", map_location="cpu", weights_only=False)
    args = best["args"]
    assert (best["K"], last["K"], args["steps"], last["step"], args["batch_size"],
            args["cf_layers"], args["cf_hidden"], args["seed"]) == (
                k, k, 6000, 6000, 64, 8, 130 if large else 64, 42)
    assert last["best_val_wsr"] == best["best_val_wsr"]
    assert args["cf_init_mode"] == dict(original="mrt", aligned="rzf", journal="gaussian")[tag]
    if tag == "original":
        key = "deepfp_large" if large else "deepfp"
        assert sha(d / "best.pt") == read_json(quality(key, k) / "inputs.json")["sha256"]
    return best


@lru_cache(maxsize=24)
def load_net(key, k, device, trial=None):
    # Construct using training K. Graph operations read test K from the input shape.
    cf, _ = generate_test_set(EvalConfig(K_list=[k]), k, 0)
    if key not in ("deepfp", "deepfp_large"):
        model, item = load_method(key, cf, model_root(key), device)
        if item["sha256"] != read_json(quality(key, k) / "inputs.json")["sha256"]:
            raise ValueError("Checkpoint changed since R2")
        return model
    tag = trial or selected()
    ck = fp_checkpoint(tag, k, key == "deepfp_large")
    args = ck["args"]
    if tag == "journal":
        model = JournalDeepFP(cf.N, 8, args["cf_hidden"]).to(device)
    else:
        model = build_deepfp_cf(cf, args, device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval()


def predict(key, model, h_scaled, s, alpha, cf, start):
    if isinstance(model, JournalDeepFP):
        # Matched starts across corruptions, batch sizes and channel transforms.
        rng = torch.Generator(device=h_scaled.device)
        v0 = torch.cat([gaussian_start(h_scaled[j:j+1], s[j:j+1], cf.P_max,
                                      rng.manual_seed(3_000_042 + start + j))
                        for j in range(len(h_scaled))])
        v = model(h_scaled, s, cf.P_max, alpha, v0)
        return _per_ap_leq_norm_B(_mask_by_S_B(v, s), cf.P_max)
    return head(key, model, h_scaled, s, alpha, cf.P_max)


@torch.inference_mode()
def score(key, train_k, cf, h, s, a, trial=None, device="cuda"):
    """Keep the R2 batch size, physical rate head and all zero-rate users."""
    model = load_net(key, train_k, device, trial)
    rows, rates = [], []
    for start in range(0, len(h), 10):
        hb, sb, ab = [t[start:start+10].to(device) for t in (h, s, a)]
        v = predict(key, model, hb * (1/math.sqrt(cf.noise_power)), sb, ab, cf, start)
        w, power, leak = check_and_score(cf, hb, sb, ab, v)
        r = torch.log2(1 + sinr_metric(cf, hb, v, sb, ab, cf.noise_power).double())
        torch.testing.assert_close((r * ab.double()).sum(1), w)
        rates.append(r.cpu().numpy())
        rows.append(torch.stack([w, power, leak], 1).cpu().numpy())
    ids = np.arange(len(h))
    df = pd.DataFrame(np.concatenate(rows), columns=["wsr", "max_power", "leakage"])
    df = df.assign(algorithm=LABEL[key], K=cf.K, train_K=train_k, sample_id=ids,
                   map_idx=ids//10, fade_idx=ids%10)
    return df, np.concatenate(rates)


@lru_cache(maxsize=1)
def archived():
    return pd.read_csv(R2 / "samples.csv", float_precision="round_trip")


def reference(key, k):
    table = archived()
    name, budget = {"WMMSE100": ("WMMSE", 100), "GR100": ("G-R-WMMSE", 100)}.get(key, (key, 0))
    rows = table[(table.method == name) & (table.K == k) & (table.budget == budget)]
    rows = rows.sort_values("sample_id")
    assert np.array_equal(rows.sample_id, np.arange(1000))
    return rows.wsr.to_numpy()
