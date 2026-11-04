# -*- coding: utf-8 -*-
"""
P2 follow-up: WHY does the budget-matched joint rule fail to beat the
single-score rules?  Measure how much the three rules' edge sets overlap.

Background (compare/p2_analyze.py, b_k = 24 non-serving edges/UE, K = 30,
100 topologies x 10 fadings, 3 training seeds, budget matching asserted on
every checkpoint):

    joint_matched 110.9829   vs channel      110.9641 : +0.0188  CI [-0.0026, +0.0402]
    joint_matched 110.9829   vs interference 110.9442 : +0.0387  CI [+0.0147, +0.0626]
    channel       110.9641   vs interference 110.9442 : +0.0199  CI [-0.0061, +0.0455]

    training-seed spread: +-0.2901 / +-0.2202 / +-0.2512

The deltas are ~10x smaller than the seed spread.  Two explanations:

  (a) the two scores are largely redundant, so the "joint" rule is not a
      different design -- a real, reportable negative result; or
  (b) a defect makes the three arms select the same edges, so the comparison
      is vacuous and the numbers mean nothing.

This script separates them, and it can do so WITHOUT any checkpoint:

    SparseUnfoldingBeamformer.forward sets  V_graph = self._make_init(H, S_use, self.graph_init)
    for every physics-based mode, i.e. a deterministic function of the CSI.
    The edge masks therefore depend only on (H, S, mode, budget) -- they are a
    property of the scores on the channel distribution, not of training.

What is reported, per (sample, UE):
  - non-serving edge count of each rule.  channel / interference / joint must
    be exactly b_k on every (sample, UE); a deviation voids the P2 comparison.
    The deployed union rule is NOT budget-matched by design and is reported
    separately as a cross-check against P1's measured 26.45 edges/UE.
  - pairwise overlaps |ch & if|, |ch & joint|, |if & joint| and the union
    |ch | if|, as raw counts and as agreement/IoU fractions.
  - Spearman correlation of the two scores over the non-serving pool.

The budget sweep (b_k = 4, 8, 16, 24) is the part that decides what to do
next: if the redundancy is structural (roughly constant agreement), then a
tight-budget version of the P2 training comparison cannot vindicate the joint
rule and does not need to be run.  If agreement collapses at small b_k, then
the joint rule has room to differ and a tight-budget training comparison is
the right follow-up experiment.

Usage:
  python scripts/evaluate/p2_mask_overlap.py --runs-dir . --out-dir docs/experiments/p2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from cf_mimo.paths import PROJECT_ROOT as _ROOT

from cf_mimo.evaluation import (          # noqa: E402
    EvalConfig, build_multi_map_test_set, load_sparse_unfolding, make_base_cfg,
    _get_noise_power,
)

# Any P2 arm works as the config donor: the masks depend on (H, S, mode, b_k)
# only, so the donor's own graph_edge_mode / graph_single_score is irrelevant.
DEFAULT_DONOR = "runs/p2_chan_s42"


def resolve_run_dir(run_root: Path, tag: str, K: int, M: int) -> Path:
    tag_dir = run_root / tag
    direct = tag_dir / f"M{M}_K{K}"
    if direct.exists():
        return direct
    for pat in (f"run_*/M{M}_K{K}", f"**/M{M}_K{K}"):
        cands = sorted(tag_dir.glob(pat))
        if cands:
            return cands[-1]
    return direct


@torch.no_grad()
def rank_among_allowed(score: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Ranks of `score` over the `allowed` set along dim=1 (0 = strongest).

    Same construction as the selection rules themselves (argsort, so ties are
    broken by AP index), which is what makes the Spearman figure describe the
    scores the rules actually rank.
    """
    B, M, K = score.shape
    dev = score.device
    ar = torch.arange(M, device=dev).view(1, M, 1).expand(B, M, K)
    s = score.masked_fill(~allowed, float("-inf"))
    order = torch.argsort(s, dim=1, descending=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, ar)
    return r.to(torch.float64)


def spearman_among_allowed(a: torch.Tensor, b: torch.Tensor,
                           allowed: torch.Tensor) -> torch.Tensor:
    """Per-(batch, UE) Spearman rho of two scores over the allowed set."""
    ra = rank_among_allowed(a, allowed)
    rb = rank_among_allowed(b, allowed)
    m = allowed
    n = m.sum(dim=1).to(torch.float64)
    zero = torch.zeros_like(ra)
    ra_m = torch.where(m, ra, zero)
    rb_m = torch.where(m, rb, zero)
    ma = ra_m.sum(1) / n.clamp_min(1)
    mb = rb_m.sum(1) / n.clamp_min(1)
    da = torch.where(m, ra - ma.unsqueeze(1), zero)
    db = torch.where(m, rb - mb.unsqueeze(1), zero)
    cov = (da * db).sum(1)
    va = (da * da).sum(1)
    vb = (db * db).sum(1)
    rho = cov / torch.sqrt(va * vb).clamp_min(1e-12)
    return torch.where(n >= 3, rho, torch.full_like(rho, float("nan")))


def topo_bootstrap(per_topo: np.ndarray, boot: int, rng) -> tuple[float, float, float]:
    n = per_topo.shape[0]
    draws = per_topo[rng.integers(0, n, size=(boot, n))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(draws.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default=".")
    ap.add_argument("--out-dir", type=str, default="docs/experiments/p2")
    ap.add_argument("--donor", type=str, default=DEFAULT_DONOR)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--num-maps", type=int, default=100)
    ap.add_argument("--test-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="0 = all samples")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--budgets", type=int, nargs="+", default=[4, 8, 16, 24])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    run_root = Path(args.runs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cfg = EvalConfig(num_maps=args.num_maps, test_size=args.test_size, seed=args.seed)
    K = args.K
    cf_ref, H_unscaled, S_cpu = build_multi_map_test_set(cfg, K)
    noise = _get_noise_power(cf_ref)
    H_scaled = (H_unscaled * (1.0 / math.sqrt(noise))).to(torch.complex64)
    S_all = S_cpu.to(torch.float32)
    B = H_scaled.shape[0]
    if args.limit and args.limit < B:
        H_scaled, S_all = H_scaled[:args.limit], S_all[:args.limit]
        B = args.limit
    topo_of = np.repeat(np.arange(args.num_maps), args.test_size)[:B]

    donor_dir = resolve_run_dir(run_root, args.donor, K, cfg.M)
    base_cfg = make_base_cfg(cfg, K)
    model = load_sparse_unfolding(donor_dir, base_cfg, device)
    if model is None:
        raise SystemExit(f"no checkpoint under {donor_dir} -- cannot borrow config")
    model.eval()

    s_cfg = model.s_cfg
    c_h_mul = int(s_cfg.get("graph_C_h_mul", 3))
    c_eff_mul = int(s_cfg.get("graph_C_eff_mul", 3))
    s_thr = float(s_cfg.get("graph_s_thr", 0.01))
    mul0 = model._layer_budget_mul(0)

    print(f"device={device}  K={K}  samples={B}  topologies={len(np.unique(topo_of))}")
    print(f"donor config: {donor_dir}")
    print(f"  init_mode={model.init_mode}  graph_init={model.graph_init}  "
          f"AP_limit={model.AP_limit}")
    print(f"  deployed rule: C_h_mul={c_h_mul} C_eff_mul={c_eff_mul} "
          f"s_thr={s_thr} layer_mul(0)={mul0}")
    print(f"  NOTE masks depend only on (H,S,mode,budget): V_graph = "
          f"_make_init(H,S,graph_init) is weight-independent\n")

    budgets = sorted(set(int(b) for b in args.budgets))
    acc = {b: {k: [] for k in
               ("ch_n", "if_n", "jt_n", "dep_n", "ov_cf", "ov_cj", "ov_fj",
                "un_cf", "rho", "jt_eq_ch")} for b in budgets}

    for i in range(0, B, args.batch):
        hb = H_scaled[i:i + args.batch].to(device)
        S_use = S_all[i:i + args.batch].to(device)
        serving = S_use > s_thr
        V = model._make_init(hb, S_use, model.graph_init)
        sc = model._physics_branch_scores(hb, V)
        allowed = ~serving
        rho = spearman_among_allowed(sc["channel"], sc["interference"], allowed)
        dep = model._dynamic_edge_mask(hb, V, S_use,
                                       C_h_mul=c_h_mul * mul0,
                                       C_eff_mul=c_eff_mul * mul0,
                                       s_thr=s_thr)
        dep_n = (dep & allowed).sum(dim=1).float()

        for b in budgets:
            m_ch = model._ranked_nonserving_mask(sc["channel"], serving, b)
            m_if = model._ranked_nonserving_mask(sc["interference"], serving, b)
            m_jt = model._physics_joint_matched_mask(hb, V, S_use, b)
            c = m_ch & allowed
            f = m_if & allowed
            j = m_jt & allowed
            a = acc[b]
            a["ch_n"].append((c).sum(1).float().cpu().numpy())
            a["if_n"].append((f).sum(1).float().cpu().numpy())
            a["jt_n"].append((j).sum(1).float().cpu().numpy())
            a["dep_n"].append(dep_n.cpu().numpy())
            a["ov_cf"].append((c & f).sum(1).float().cpu().numpy())
            a["ov_cj"].append((c & j).sum(1).float().cpu().numpy())
            a["ov_fj"].append((f & j).sum(1).float().cpu().numpy())
            a["un_cf"].append((c | f).sum(1).float().cpu().numpy())
            a["jt_eq_ch"].append(((c & j).sum(1) == b).float().cpu().numpy())
            a["rho"].append(rho.cpu().numpy())

    rng = np.random.default_rng(args.seed)
    report = {"K": K, "samples": B, "num_topologies": int(len(np.unique(topo_of))),
              "test_size": args.test_size, "donor": str(donor_dir),
              "init_mode": str(model.init_mode), "graph_init": str(model.graph_init),
              "deployed": {"C_h_mul": c_h_mul, "C_eff_mul": c_eff_mul,
                           "s_thr": s_thr, "layer_mul0": float(mul0)},
              "budgets": {}}
    per_topo = {}
    for b in budgets:
        a = {k: np.concatenate(v, axis=0) for k, v in acc[b].items()}
        n_ue = a["ch_n"].size
        eq = np.all(a["ch_n"] == b) and np.all(a["if_n"] == b) and np.all(a["jt_n"] == b)
        entry = {
            "counts": {k: {"mean": float(a[k].mean()), "min": float(a[k].min()),
                           "max": float(a[k].max())}
                       for k in ("ch_n", "if_n", "jt_n", "dep_n")},
            "budget_exact_for_all_arms": bool(eq),
            "overlap_mean": {k: float(a[k].mean()) for k in ("ov_cf", "ov_cj", "ov_fj", "un_cf")},
            "agreement_frac": {k: float(a[k].mean() / b) for k in ("ov_cf", "ov_cj", "ov_fj")},
            "union_frac": float(a["un_cf"].mean() / b),
            "iou": {"cf": float(a["ov_cf"].sum() / a["un_cf"].sum()),
                    "cj": float(a["ov_cj"].sum() / (2 * b - a["ov_cj"]).sum()),
                    "fj": float(a["ov_fj"].sum() / (2 * b - a["ov_fj"]).sum())},
            "joint_equals_channel_frac": float(a["jt_eq_ch"].mean()),
            "rho": {"mean": float(np.nanmean(a["rho"])),
                    "median": float(np.nanmedian(a["rho"])),
                    "p05": float(np.nanpercentile(a["rho"], 5)),
                    "p95": float(np.nanpercentile(a["rho"], 95))},
            "n_ue_instances": int(n_ue),
        }
        # topology-level bootstrap on the agreement fraction
        pt = np.array([a["ov_cf"][topo_of == t].mean() / b
                       for t in np.unique(topo_of)])
        lo, hi, sd = topo_bootstrap(pt, args.boot, rng)
        entry["agreement_cf_ci"] = [lo, hi]
        entry["agreement_cf_se"] = sd
        per_topo[b] = pt
        report["budgets"][str(b)] = entry

    report["deployed_nonserving_mean"] = float(
        np.concatenate(acc[budgets[0]]["dep_n"], axis=0).mean())

    out_json = out_dir / f"p2_mask_overlap_K{K}.json"
    with out_json.open("w") as f:
        json.dump(report, f, indent=2)

    # ------------------------------- report -------------------------------
    print("=== budget matching of the three P2 arms (must be exact) ===")
    for b in budgets:
        e = report["budgets"][str(b)]
        flag = "PASS" if e["budget_exact_for_all_arms"] else "*** FAIL ***"
        print(f"  b_k={b:3d}  [{flag}]  ch={e['counts']['ch_n']['mean']:.2f} "
              f"if={e['counts']['if_n']['mean']:.2f} jt={e['counts']['jt_n']['mean']:.2f}")

    print("\n=== how much do the three rules actually differ? ===")
    print(f"  {'b_k':>4} {'|ch&if|':>8} {'|ch&jt|':>8} {'|if&jt|':>8} "
          f"{'|ch|if|':>8} {'agree%':>7} {'IoU_cf':>7} {'jt==ch%':>8} {'rho':>6}")
    for b in budgets:
        e = report["budgets"][str(b)]
        o = e["overlap_mean"]
        print(f"  {b:4d} {o['ov_cf']:8.2f} {o['ov_cj']:8.2f} {o['ov_fj']:8.2f} "
              f"{o['un_cf']:8.2f} {100*e['agreement_frac']['ov_cf']:7.1f} "
              f"{e['iou']['cf']:7.3f} {100*e['joint_equals_channel_frac']:8.1f} "
              f"{e['rho']['mean']:6.3f}")

    print("\n=== deployed union rule (NOT budget-matched; P1 measured 26.45 "
          "edges/UE total) ===")
    print(f"  mean non-serving edges/UE = {report['deployed_nonserving_mean']:.2f}")

    agree24 = report["budgets"][str(budgets[-1])]["agreement_frac"]["ov_cf"]
    agree_small = report["budgets"][str(budgets[0])]["agreement_frac"]["ov_cf"]
    print("\n=== verdict ===")
    print(f"  channel/interference agreement: {100*agree_small:.1f}% at b_k={budgets[0]}, "
          f"{100*agree24:.1f}% at b_k={budgets[-1]}")
    trend = agree_small - agree24
    if trend > 0.10:
        print("  -> redundancy RELAXES at tight budgets: a tight-budget training "
              "comparison would be informative.")
    else:
        print("  -> redundancy is STRUCTURAL (agreement barely moves with budget): "
              "the joint rule is not a different design at these operating points, "
              "and a tight-budget retraining of the three arms is not justified.")
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
