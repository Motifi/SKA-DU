"""Freeze the 1A decision and calibrate 1B using graph counts only."""
import math

import pandas as pd
import torch

from cf_mimo.evaluation.step1 import (
    GRID, OUT, RULES, checked_data, load_checked, read_json, selection, tag, write_json,
)
from cf_mimo.models.supplement import branch_score, user_priorities


def calibrate(score, serving, total_edges, seed):
    """Solve for an integer Top-q plus a reproducible fraction of Top-(q+1) UEs."""
    b, m, k = score.shape
    need = total_edges - int(serving.sum())
    if not 0 <= need <= serving.numel() - int(serving.sum()):
        raise ValueError("Infeasible target")
    order = score.topk(m, dim=1).indices
    counts = (~serving.gather(1, order)).sum((0, 2)).cumsum(0)
    q = min(int((counts <= need).sum()), m - 1)
    extra = need - (int(counts[q-1]) if q else 0)
    inc = ~serving.gather(1, order[:, q:q+1]).squeeze(1)
    priority = user_priorities(0, b, k, score.device, seed)
    threshold = int(priority[inc].kthvalue(extra).values) + 1 if extra else 0
    mix = int((priority < threshold).sum())
    return dict(base=q, threshold=threshold, extra_users=mix, users=b*k,
                mean_budget=q + mix / (b*k), additional_edges=extra)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    table = pd.DataFrame([read_json(OUT / f"quality/{tag(4, c)}/test_C{c}.json") for c in GRID])
    decision = selection(table)
    c = decision["candidate"]
    target = int(table.loc[table.C == c, "total_edges"].item())
    choice = OUT / "selection.json"
    if not choice.exists():
        write_json(choice, decision)
    if read_json(choice) != decision:
        raise ValueError("Frozen 1A decision changed")
    print("1A selection", decision, flush=True)
    cf, h, s, _ = checked_data()
    model, _ = load_checked(cf, 4, c, "dual", "cuda")
    serving = s.cuda().bool()
    blocks = {r: [] for r in RULES}
    for start in range(0, len(h), 10):
        sl = slice(start, start + 10)
        hb = h[sl].cuda() * (1 / math.sqrt(cf.noise_power))
        v = model._make_init(hb, s[sl].cuda(), model.init_mode)
        for rule in RULES:
            blocks[rule].append(branch_score(rule, hb, v, serving[sl], start, 42))
    rules = {}
    for rule in RULES:
        rules[rule] = calibrate(torch.cat(blocks[rule]), serving, target, 42)
    plan = dict(candidate=c, target_edges=target, per_ue=target/30000, seed=42, rules=rules,
                calibration="K30 graph counts only, deterministic adjacent Top-q mixture")
    print("1B allocation", plan, flush=True)
    write_json(OUT / "matching.json", plan)


if __name__ == "__main__":
    main()
