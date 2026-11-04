# -*- coding: utf-8 -*-
"""The paper's performance-cost trade-off figure, built only from traceable data.

WHAT THE POINTS MEAN -- the two curve types must never be conflated:

  MAIN curve (solid): every point is a model TRAINED at that budget, from
  ``scripts/evaluate/p3_analyze.py``.  Only this curve supports "at budget C
  the method attains X".

  SENSITIVITY curve (dashed): ONE model whose budget is overridden at
  evaluation time, from ``scripts/evaluate/p3_budget_sweep.py``.  That script
  writes CSV (via ``csv.DictWriter``) whatever the --out name suggests;
  ``read_table()`` decides by CONTENT, not by extension.

WHY K!=30 POINTS ARE NOT PLOTTED BY DEFAULT: WSR is a SUM over users, so a
K=10 point and a K=30 point on one WSR axis say nothing about each other.
``--allow-other-K`` switches the y-axis to WSR PER USER, the only comparable
form.

LABEL PLACEMENT: at K=30 the three budgets differ in latency by only ~0.1 ms,
so per-point labels collide.  Panel (b) therefore labels only the two extreme
budgets, with offsets chosen to clear the error bars and the legend; the middle
budget is identified by the table.  Panel (a) staggers its labels along the line.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cf_mimo.viz import apply_ieee_style

K30 = 30

# House palette (see cf_mimo.viz.style ALG_STYLES) so the series colours agree
# with the other figures in the paper.
S_MAIN = dict(marker="o", ls="--", color="#d62728", lw=1.5, ms=4)
S_DENSE = dict(marker="s", ls="-", color="#1f77b4", lw=1.5, ms=4)
S_SERV = dict(marker="^", ls="-.", color="#2ca02c", lw=1.5, ms=4)
S_SENS = dict(marker="x", ls="--", color="0.45", lw=1.2, ms=4)


def read_table(path: Path):
    """Read a table by CONTENT, not by extension (see the module docstring)."""
    text = path.read_text().lstrip()
    if text.startswith("{") or text.startswith("["):
        return json.loads(text)
    out = []
    for r in csv.DictReader(text.splitlines()):
        conv = {}
        for k, v in r.items():
            try:
                conv[k] = float(v)
            except (TypeError, ValueError):
                conv[k] = v
        out.append(conv)
    return out


def _agg(vals):
    """Return (mean, standard deviation) of the non-None values."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.fmean(vals), statistics.stdev(vals)


def load_points(path: Path):
    """Return the trade-off JSON and its per-(K, budget) aggregated points."""
    data = json.loads(path.read_text())
    groups = defaultdict(list)
    for r in data.get("rows", []):
        groups[(int(r["K"]), int(r["C"]))].append(r)
    points = {}
    for (K, C), rs in groups.items():
        wsr, wsr_sd = _agg([r.get("mean_wsr") for r in rs])
        edges, _ = _agg([r.get("mean_edges_per_ue") for r in rs])
        lat, lat_sd = _agg([r.get("latency_mean_ms") for r in rs])
        points[(K, C)] = {
            "K": K, "C": C, "n": len(rs),
            "wsr": wsr, "wsr_sd": wsr_sd,
            "edges": edges, "lat": lat, "lat_sd": lat_sd,
        }
    return data, points


def main() -> None:
    """Render the edge-budget and latency trade-off panels and print the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tradeoff-json", type=str, required=True)
    ap.add_argument("--sweep-json", type=str, default=None)
    ap.add_argument("--out", type=str, default="plots/results/p3_tradeoff_protocol")
    ap.add_argument("--allow-other-K", action="store_true")
    args = ap.parse_args()

    data, pts = load_points(Path(args.tradeoff_json))
    print(f"curve_type: {data.get('curve_type', '<absent>')}")
    if data.get("missing"):
        print(f"[warn] {len(data['missing'])} point(s) missing")
        for m in data["missing"]:
            print(f"   {m}")

    sweep = None
    if args.sweep_json and Path(args.sweep_json).exists():
        sweep = read_table(Path(args.sweep_json))
        if isinstance(sweep, dict):
            sweep = sweep.get("rows", [])
        print(f"sensitivity sweep: {len(sweep)} row(s)")

    sweep_k30 = sorted([p for k, p in pts.items() if k[0] == K30 and k[1] in (8, 16, 24)],
                       key=lambda p: p["edges"] or 0)
    dense = next((p for k, p in pts.items() if k[0] == K30 and k[1] >= 50), None)
    serv = next((p for k, p in pts.items() if k[0] == K30 and k[1] <= 5), None)
    other_all = sorted([p for k, p in pts.items() if k[0] != K30], key=lambda p: p["K"])
    other_K = other_all if args.allow_other_K else []

    normalize = bool(other_K)
    ylab = "WSR per user (bps/Hz)" if normalize else "WSR (bps/Hz)"

    if not sweep_k30:
        raise SystemExit("no K=30 budget-sweep points found -- nothing to plot")

    if other_all and not args.allow_other_K:
        print("[note] K!=30 points NOT plotted (WSR is a sum over users):")
        for p in other_all:
            print(f"   K={p['K']:3d} C={p['C']:3d} edges/UE={p['edges']:.2f} "
                  f"WSR={p['wsr']:.4f} WSR/user={p['wsr']/p['K']:.4f} lat={p['lat']}")

    def Y(p):
        """Return the WSR value plotted for point ``p`` (per-user when normalized)."""
        return p["wsr"] / (p["K"] if normalize else 1.0)

    def YSD(p):
        """Return the WSR standard deviation plotted for point ``p``."""
        return (p["wsr_sd"] or 0.0) / (p["K"] if normalize else 1.0)

    print("\nretrained K=30 sweep:")
    for p in sweep_k30:
        print(f"  C={p['C']:3d}  edges={p['edges']:.2f}  WSR={p['wsr']:.4f} "
              f"(sd {p['wsr_sd']:.4f}, n={p['n']})  lat={p['lat']:.4f}")
    for p in [dense, serv] + other_K:
        if p:
            print(f"  K={p['K']:3d} C={p['C']:3d}  edges={p['edges']:.2f}  "
                  f"WSR={p['wsr']:.4f}  lat={p['lat']:.4f}")

    have_lat = all(p["lat"] is not None for p in sweep_k30)
    if not have_lat:
        print("\n[warn] latency column empty -- single-panel figure")

    apply_ieee_style()

    n_panels = 2 if have_lat else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 3.33))
    if n_panels == 1:
        axes = [axes]
    ax_a = axes[0]
    ax_b = axes[1] if n_panels == 2 else None

    # Panel (a): WSR versus message-passing edges per UE.
    ax_a.errorbar([p["edges"] for p in sweep_k30], [Y(p) for p in sweep_k30],
                  yerr=[YSD(p) for p in sweep_k30], capsize=2,
                  label=r"SKA-DU, retrained ($C=8/16/24$)", **S_MAIN)
    offs = {8: (4, -9), 16: (-4, 6), 24: (4, 5)}
    for p in sweep_k30:
        dx, dy = offs.get(p["C"], (4, 5))
        ax_a.annotate(r"$C=%d$" % p["C"], (p["edges"], Y(p)),
                      textcoords="offset points", xytext=(dx, dy),
                      fontsize=8, color=S_MAIN["color"],
                      ha="left" if dx > 0 else "right")
    if dense:
        ax_a.errorbar([dense["edges"]], [Y(dense)], yerr=[YSD(dense)], capsize=2,
                      label="Dense unfolding", **S_DENSE)
        ax_a.annotate("dense", (dense["edges"], Y(dense)),
                      textcoords="offset points", xytext=(-22, -10),
                      fontsize=8, color=S_DENSE["color"])
    if serv:
        ax_a.errorbar([serv["edges"]], [Y(serv)], yerr=[YSD(serv)], capsize=2,
                      label="Serving only", **S_SERV)
    for i, p in enumerate(other_K):
        ax_a.errorbar([p["edges"]], [Y(p)], yerr=[YSD(p)], capsize=2,
                      marker="D", ls="", color="#9467bd", ms=4,
                      label=(r"$K=%d$, $C=24$" % p["K"]) if i == 0 else None)

    ref = next((p for p in sweep_k30 if p["C"] == 24), None)
    if ref:
        ax_a.axhline(Y(ref), ls=":", lw=1.0, color="0.35",
                     label=r"$K=30$, $C=24$ level")

    if sweep:
        sw = sorted([r for r in sweep if r.get("mean_edges_per_ue")],
                    key=lambda r: r["mean_edges_per_ue"])
        if sw:
            ax_a.plot([r["mean_edges_per_ue"] for r in sw],
                      [r["mean_wsr"] / (K30 if normalize else 1.0) for r in sw],
                      label="budget overridden at eval", **S_SENS)
            tr = next((r for r in sw if r.get("is_trained_budget") in (True, "True")), None)
            if tr:
                ax_a.plot([tr["mean_edges_per_ue"]],
                          [tr["mean_wsr"] / (K30 if normalize else 1.0)],
                          marker="x", ms=7, color="0.25", ls="")

    ax_a.set_xlabel("Message-passing edges per UE")
    ax_a.set_ylabel(ylab)
    # Legend below the data block, clear of the serving-only point.
    ax_a.legend(loc="lower right", framealpha=0.95, handlelength=1.6,
                borderpad=0.3, labelspacing=0.25)

    # Panel (b): WSR versus latency.
    if ax_b is not None:
        lat_pts = sorted([p for p in sweep_k30 if p["lat"] is not None],
                         key=lambda p: p["lat"])
        ax_b.errorbar([p["lat"] for p in lat_pts], [Y(p) for p in lat_pts],
                      yerr=[YSD(p) for p in lat_pts],
                      xerr=[p["lat_sd"] or 0.0 for p in lat_pts], capsize=2,
                      label="SKA-DU, retrained", **S_MAIN)
        # The budgets differ by ~0.1 ms in latency, so labelling every point
        # collides.  Label the two extremes only; the middle one is in the
        # table.  Offsets fan outward to clear the error bars.
        if lat_pts:
            lo, hi = lat_pts[0], lat_pts[-1]
            ax_b.annotate(r"$C=%d$" % lo["C"], (lo["lat"], Y(lo)),
                          textcoords="offset points", xytext=(6, -13),
                          fontsize=8, color=S_MAIN["color"], ha="left")
            ax_b.annotate(r"$C=%d$" % hi["C"], (hi["lat"], Y(hi)),
                          textcoords="offset points", xytext=(-6, 8),
                          fontsize=8, color=S_MAIN["color"], ha="right")
        if dense and dense["lat"] is not None:
            ax_b.errorbar([dense["lat"]], [Y(dense)], marker="s", ls="",
                          color=S_DENSE["color"], ms=4, label="Dense unfolding")
            ax_b.annotate("dense", (dense["lat"], Y(dense)),
                          textcoords="offset points", xytext=(6, -4),
                          fontsize=8, color=S_DENSE["color"])
        if serv and serv["lat"] is not None:
            ax_b.errorbar([serv["lat"]], [Y(serv)], marker="^", ls="",
                          color=S_SERV["color"], ms=4, label="Serving only")
        for i, p in enumerate(other_K):
            if p["lat"] is None:
                continue
            ax_b.errorbar([p["lat"]], [Y(p)], marker="D", ls="", color="#9467bd",
                          ms=4, label=(r"$K=%d$, $C=24$" % p["K"]) if i == 0 else None)
        ax_b.set_xlabel("CPU latency per sample (ms)")
        ax_b.set_ylabel(ylab)
        ax_b.legend(loc="lower right", framealpha=0.95, handlelength=1.6,
                    borderpad=0.3, labelspacing=0.25)

    fig.tight_layout(pad=0.4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=300)
        print(f"wrote {out.with_suffix(ext)}")

    tp = data.get("timing_protocol") or {}
    print(f"\ntiming protocol: batch={tp.get('batch_size')} threads={tp.get('threads')} "
          f"warmup={tp.get('warmup')} timed={tp.get('timed')}")


if __name__ == "__main__":
    main()
