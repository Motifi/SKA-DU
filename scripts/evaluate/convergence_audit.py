# -*- coding: utf-8 -*-
"""R6: is the surviving run converged, or still improving when training stopped?

Reads ``train_log.csv`` (TRAIN_LOG_HEADER) from one or more run dirs and
reports, per (run, K):

  * final / best validation WSR and the step at which the best was reached,
  * the relative improvement over the last 20% of training,
  * a linear fit of val_wsr over the last 20% (wsr per 1k steps),
  * a verdict: ``plateaued`` if the last-20% improvement is < 0.5% AND the
    fitted slope is < 0.5 WSR / 1000 steps, else ``still-improving``.

Also writes a normalised training-curve CSV + PNG so the audit claim can be
checked by eye.

Usage:
  python scripts/evaluate/convergence_audit.py \
      --runs runs/as_dugnn_v2/run_1 runs/deepfp_cf/run_1 \
      --K 30 --out compare/results/convergence
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cf_mimo.paths import PROJECT_ROOT, resolve_run_arg


def _find_log(run_dir: Path, K: int) -> Path | None:
    cand = run_dir / f"M50_K{K}" / "train_log.csv"
    if cand.exists():
        return cand
    hits = sorted(run_dir.glob(f"*/train_log.csv"))
    for h in hits:
        if f"_K{K}" in h.parent.name:
            return h
    return None


def _audit(df: pd.DataFrame) -> dict:
    df = df.dropna(subset=["val_wsr"]).copy()
    if df.empty:
        return {}
    step = df["step"].to_numpy(float)
    val = df["val_wsr"].to_numpy(float)
    n = len(df)
    tail = max(2, int(round(0.2 * n)))
    v0, v1 = val[-tail], val[-1]
    rel = (v1 - v0) / max(abs(v0), 1e-9)
    # slope of val_wsr vs step over the tail, per 1000 steps
    x = step[-tail:] - step[-tail]
    slope = float(np.polyfit(x, val[-tail:], 1)[0] * 1000.0) if tail > 2 and x[-1] > 0 else 0.0
    best_i = int(np.argmax(val))
    verdict = "plateaued" if (abs(rel) < 5e-3 and abs(slope) < 0.5) else "still-improving"
    return {
        "n_points": n,
        "steps": int(step[-1]),
        "val_first": float(val[0]),
        "val_last": float(v1),
        "val_best": float(val[best_i]),
        "best_step": int(step[best_i]),
        "best_in_last_5pct": bool(best_i >= int(0.95 * n)),
        "tail_rel_improvement": float(rel),
        "tail_slope_wsr_per_1k": slope,
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--out", type=str, default="compare/results/convergence")
    args = ap.parse_args()

    out_dir = Path(PROJECT_ROOT) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, curves = [], []
    for r in args.runs:
        rd = resolve_run_arg(r)
        log = _find_log(rd, args.K)
        if log is None:
            print(f"[skip] no train_log.csv for K={args.K} under {rd}")
            continue
        df = pd.read_csv(log)
        a = _audit(df)
        if not a:
            continue
        a.update({"run": str(r), "K": args.K, "log": str(log)})
        rows.append(a)
        for _, rec in df.dropna(subset=["val_wsr"]).iterrows():
            curves.append({"run": Path(r).name + "/" + Path(r).parent.name,
                           "step": rec["step"], "val_wsr": rec["val_wsr"]})

    if not rows:
        raise SystemExit("nothing to audit")

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"convergence_K{args.K}.csv", index=False)
    print(out.to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c = pd.DataFrame(curves)
        if not c.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, g in c.groupby("run"):
                ax.plot(g["step"], g["val_wsr"], label=name)
            ax.set_xlabel("training step")
            ax.set_ylabel(f"validation WSR (K={args.K})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out_dir / f"convergence_K{args.K}.png", dpi=160)
            plt.close(fig)
            print(f"wrote {out_dir / f'convergence_K{args.K}.png'}")
    except Exception as e:  # pragma: no cover - plotting is best effort
        print(f"[warn] plotting skipped: {e}")


if __name__ == "__main__":
    main()
