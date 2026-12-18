"""Replay frozen TCOM v2 models, recording early exits and GAT graph sensitivity."""
import argparse
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step2 import checked
from cf_mimo.evaluation.step3 import OUT, S2, baseline, panel, ska, source
from cf_mimo.evaluation.supplement import head, check_and_score
from cf_mimo.models import blackbox_gnn
from cf_mimo.physics import _mask_by_S_B, _per_ap_leq_norm_B


def replay(data, model, key, layers=(), graph_reference=None):
    cf, h, s, a = data[:4]
    outputs = []
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(0, len(h), 10):
        hb, sb, ab = (x[i:i+10].cuda() for x in (h, s, a))
        x = hb * (1 / math.sqrt(cf.noise_power))
        v = head(key, model, x, sb, ab, cf.P_max)
        mask = model.last_edge_mask
        if graph_reference is not None:
            other = graph_reference._select_edge_mask(x, model.last_v0, sb, None, .01, 1, 1, 1)
            torch.testing.assert_close(mask, other)
        scores = {}
        for layer in layers:
            vi = _per_ap_leq_norm_B(_mask_by_S_B(model.last_layer_vs[layer-1], sb), cf.P_max)
            scores[f"L{layer}"] = check_and_score(cf, hb, sb, ab, vi)[0]
        scores["wsr"] = check_and_score(cf, hb, sb, ab, v)[0]
        scores["edges"] = mask.sum((1, 2))
        outputs.append(torch.stack(list(scores.values()), dim=1))
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    df = pd.DataFrame(torch.cat(outputs).cpu().numpy(), columns=list(scores))
    df["sample_id"] = np.arange(len(h))
    return df, seconds


@torch.inference_mode()
def main(out):
    print(torch.__version__, torch.cuda.get_device_name())
    small = panel(30)
    exits = {}
    for arm, weight in [("full", .3), ("no_ds", 0.)]:
        model, info = checked((10, 30, arm), small[0], "cuda")
        assert model.deep_supervision_weight == weight
        if arm == "full":
            print(model.v_sub_nets[0])
        print(info)
        df, seconds = replay(small, model, "ska_dgu", (1, 2, 4, 6, 8, 10))
        ref = pd.read_csv(S2 / f"quality/{info['key']}.csv")
        print(arm, seconds, "max difference", abs(df.wsr - ref.wsr).max())
        np.testing.assert_array_equal(df.sample_id, ref.sample_id)
        np.testing.assert_array_equal(df.edges, ref.edges)
        np.testing.assert_array_equal(df.L10, df.wsr)
        np.testing.assert_allclose(df.wsr, ref.wsr, atol=1e-3, rtol=0)
        df.to_csv(out / f"exits_{arm}.csv", index=False, mode="x")
        exits[arm] = df.filter(regex="^L").mean()
    summary = pd.DataFrame(exits)
    summary["delta"] = summary.full - summary.no_ds
    print(summary)
    summary.to_csv(out / "exits.csv", mode="x")

    rows = []
    for k in (30, 60, 50):
        data = small if k == 30 else panel(k)
        cf = data[0]
        train_k = min(k, 50)
        model = baseline("gat", train_k, "cuda")
        ck = source(f"gat_K{train_k}")
        raw = torch.load(ck, map_location="cpu", weights_only=False)
        print(ck, raw["step"], {x: raw["args"][x] for x in
                              ("seed", "AP_limit", "graph_C_h_mul", "graph_C_eff_mul")})
        assert model.AP_limit == 8 and blackbox_gnn.GRAPH_BRANCH_MULT == 3
        timing = pd.read_csv(ck.parent / "timing.csv")
        print("training seconds", timing.wall_seconds.sum())
        ref_model = ska(cf, 10, train_k, "cuda")
        for c in (24, 8):
            with patch.object(blackbox_gnn, "GRAPH_BRANCH_MULT", c // 8):
                df, seconds = replay(data, model, "gat")
                if k != 50:
                    scenario = "instant" if k == 30 else "M100"
                    target = "gat" if c == 24 else f"ska{train_k}"
                    ref = pd.read_csv(OUT / f"3c/samples/{scenario}_{target}.csv")
                    np.testing.assert_array_equal(df.sample_id, ref.sample_id)
                    np.testing.assert_allclose(df.edges, ref.edges_per_ue * k, atol=1e-8, rtol=0)
                    if c == 24:
                        print("GAT max difference", abs(df.wsr - ref.wsr).max())
                        np.testing.assert_allclose(df.wsr, ref.wsr, atol=1e-3, rtol=0)
                if c == 8:
                    checked_df, _ = replay(data, model, "gat", graph_reference=ref_model)
                    np.testing.assert_array_equal(df.edges, checked_df.edges)
            df.to_csv(out / f"gat_K{k}_C{c}.csv", index=False, mode="x")
            rows.append(dict(M=cf.M, K=k, train_K=train_k, C=c, n=len(df), wsr=df.wsr.mean(),
                             std=df.wsr.std(), edges=df.edges.mean()/k, seconds=seconds,
                             density=100*df.edges.mean()/(k*cf.M)))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(out / "gat.csv", index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    main(folder)
