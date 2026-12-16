"""Paths, experiment matrix and frozen depth decision for TCOM R2."""
from cf_mimo.evaluation.supplement import R2_GRAPH
from cf_mimo.models.supplement import ABLATIONS, R2_VARIANTS
from cf_mimo.paths import RESULTS_ROOT, RUNS_ROOT

OLD = "tcom_supplement_20261208"
BATCH = "tcom_final_r2"
PREV, OUT = RESULTS_ROOT / OLD, RESULTS_ROOT / BATCH
ROOT = RUNS_ROOT / BATCH
DEPTH = {"L1": 1, "L2": 2, "ska": 4, "L6": 6, "L8": 8, "L10": 10}
GRID = (1, 2, 3, 5, 10, 20, 50, 100)
OTHER = ("deepfp", "deepfp_large", "gat", "rzf", "mrt")
GRAPH = dict(sorted(R2_GRAPH.items(), key=lambda kv: kv[1]))
PARETO = (*DEPTH, *OTHER, "WMMSE", "G-R-WMMSE")
TIMED = (*DEPTH, *OTHER, *ABLATIONS, *(k for k in GRAPH if k != "ska"))
NEW = (*R2_VARIANTS, "C4", "C12", "C16")


def model_root(key):
    return ROOT if key in R2_VARIANTS else RUNS_ROOT / OLD


def quality(key, k=30):
    return (OUT if key in NEW else PREV) / "quality" / f"{key}_K{k}"


def frontier(df):
    if df[["cpu_mean_ms", "mean_wsr"]].isna().any().any() or not (df.cpu_mean_ms > 0).all():
        raise ValueError("Incomplete operating points")
    return [
        not ((df.cpu_mean_ms <= r.cpu_mean_ms) & (df.mean_wsr >= r.mean_wsr)
             & ((df.cpu_mean_ms < r.cpu_mean_ms) | (df.mean_wsr > r.mean_wsr))).any()
        for r in df.itertuples()
    ]


def choose_depth(df):
    d = df.set_index("method")
    delta = float(d.loc["L10", "mean_wsr"] - d.loc["L8", "mean_wsr"])
    both = bool(d.loc["L10", "nondominated"] and d.loc["L8", "nondominated"])
    return dict(delta=delta, both_nondominated=both, threshold=1.5,
                L_best=10 if delta >= 1.5 and both else 8)
