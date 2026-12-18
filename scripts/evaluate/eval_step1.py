"""Evaluate each completed model and store every sample before the next job."""
import argparse
import math

import numpy as np
import pandas as pd
import torch

from cf_mimo.evaluation.step1 import (
    GRID, OUT, RULES, S0, SWEEP, checked_data, load_checked, read, read_json, sha, tag, write_csv, write_json,
)
from cf_mimo.evaluation.supplement import check_and_score, head
from cf_mimo.models.supplement import COMPACT


@torch.inference_mode()
def score(model, cf, h, s, a):
    values = []
    for i in range(0, len(h), 10):
        hb, sb, ab = (x[i:i+10].cuda() for x in (h, s, a))
        model.sample_offset = i
        v = head(COMPACT, model, hb * (1 / math.sqrt(cf.noise_power)), sb, ab, cf.P_max)
        w, power, leakage = check_and_score(cf, hb, sb, ab, v)
        mask = model.last_edge_mask.bool()
        if (sb.bool() & ~mask).any() or (model.graph_budget == 0 and not torch.equal(mask, sb.bool())):
            raise ValueError("Service support violation")
        if model.graph_budget == cf.M and model.graph_rule == "dual" and not mask.all():
            raise ValueError("Incomplete dense graph")
        values.append(torch.stack([w, power, leakage, mask.sum((1, 2)), sb.sum((1, 2))], 1).cpu().numpy())
    ids = np.arange(len(h))
    rows = pd.DataFrame(np.concatenate(values), columns=["wsr", "max_power", "leakage", "edges", "serving"])
    return rows.assign(sample_id=ids, map_idx=ids//10, fade_idx=ids%10,
                       edges_per_ue=rows.edges/cf.K, density_pct=rows.edges*(100/(cf.K * cf.M)))


def save_panel(model, data, meta, c):
    name = meta["name"]
    path = OUT / "quality" / name / f"test_C{c}"
    file = path.with_suffix(".csv")
    done = path.with_suffix(".json")
    if done.exists():
        saved = read_json(done)
        if saved["sha256"] != meta["sha256"] or sha(file) != saved["csv_sha256"]:
            raise ValueError("Saved result changed")
        return saved
    model.set_graph_budget(c)
    rows = score(model, *data)
    if meta["source"] == "step0":
        reference = read(S0 / "evaluation/nominal.csv")
        np.testing.assert_allclose(rows.wsr, reference.wsr, atol=.01, rtol=0)
    rows = rows.assign(name=name, train_C=meta["C"], test_C=c, rule=meta["rule"], depth=meta["depth"])
    if file.exists():
        pd.testing.assert_frame_equal(read(file), rows, atol=1e-8, rtol=0)
    else:
        write_csv(file, rows)
    result = dict(**meta, test_C=c, n=len(rows), mean_wsr=rows.wsr.mean(), std_wsr=rows.wsr.std(),
                  edges_per_ue=rows.edges_per_ue.mean(), total_edges=int(rows.edges.sum()),
                  density_pct=rows.density_pct.mean(), serving_per_ue=rows.serving.mean()/30,
                  max_power=rows.max_power.max(), leakage=rows.leakage.max(), csv_sha256=sha(file))
    write_json(done, result)
    print(name, c, result["mean_wsr"], result["std_wsr"], result["edges_per_ue"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depth", type=int)
    p.add_argument("budget", type=int)
    p.add_argument("rule", nargs="?", default="dual", choices=("dual", *RULES))
    job = p.parse_args()
    torch.set_num_threads(1)
    data = checked_data()
    model, meta = load_checked(data[0], job.depth, job.budget, job.rule, "cuda")
    save_panel(model, data, meta, job.budget)
    if job.depth == 4 and job.budget in SWEEP and job.rule == "dual":
        for c in GRID:
            if c != job.budget:
                save_panel(model, data, meta, c)
    done = OUT / "quality" / tag(job.depth, job.budget, job.rule) / "complete.json"
    if not done.exists():
        write_json(done, meta)


if __name__ == "__main__":
    main()
