# -*- coding: utf-8 -*-
"""IEEE figure style, per-algorithm colours/markers and the ALIASES map.

``ALIASES`` is the single source of truth for algorithm naming: every CSV column
name, every plot label and every registry label is mapped through it. Adding a
new spelling of an existing method means adding one entry here, nowhere else.
"""

import matplotlib.pyplot as plt

# Main-text comparison lineup: WMMSE (100 iters reference, when present),
# WMMSE (5 iters), DeepFP-CF, and SKA-DU.
# Order matters: SKA_DU is last so the proposed method draws on top.
MAIN_FIGURE_ALGOS = ("WMMSE_100", "WMMSE", "DEEPFP_CF", "ADAPTIVE_UNFOLDING", "SKA_DU")

# Full lineup used by the plotting scripts' ``--all-algorithms`` flag.
FULL_ALGORITHM_ORDER = ("LOCAL_MMSE", "MRT", "RZF",
                        "DEEPFP_CF", "WMMSE", "G_R_WMMSE_10", "G_R_WMMSE", "WMMSE_100", "ADAPTIVE_UNFOLDING", "SKA_DU")

ALG_STYLES = {
    # --- proposed method ----------------------------------------------------
    # Vermillion: the one reserved accent.  Solid line (the only solid curve in
    # the paper's figures) so it draws as the foreground even in grayscale.
    "SKA_DU": {
        "marker": "o",
        "linestyle": "-",
        "color": "#D55E00",
        "label": "SKA-DU",
    },
    "ADAPTIVE_UNFOLDING": {
        "marker": "o", "linestyle": "--", "color": "#CC79A7",
        "label": "Sparse unfolding",
    },
    "DENSE_UNFOLDING": {
        "marker": "s",
        "linestyle": "-",
        "color": "#1f77b4",
        "label": "Dense graph unfolding (historical)",
    },
    "SERVING_ONLY_UNFOLDING": {
        "marker": "^", "linestyle": "--", "color": "#2ca02c",
        "label": "Serving-only unfolding (historical)",
    },
    # --- learned baseline ---------------------------------------------------
    "DEEPFP_CF": {
        "marker": "s",
        "linestyle": (0, (5, 1.8)),
        "color": "#009E73",
        "label": "DeepFP-CF",
    },
    # --- classical solvers --------------------------------------------------
    # WMMSE at two iteration budgets is ONE algorithm, so it gets one neutral
    # ramp (near-black -> mid grey), not two unrelated hues.  It also keeps the
    # converged solver visually outside the categorical set: it is the
    # reference, not a competing method.
    "WMMSE": {
        "marker": "D",
        "linestyle": ":",
        "color": "#6B6B6B",
        # Displayed with the iteration count because the plotted curve is the
        # 5-iteration operating point (compare/results/wmmse_at5_detailed),
        # not the converged solver: at 100 iterations WMMSE sits ~30 bps/Hz
        # higher.  The bare name "WMMSE" would misrepresent which run it is.
        "label": "WMMSE (5 iters)",
    },
    "WMMSE_100": {
        "marker": "^",
        "linestyle": "--",
        "color": "#2B2B2B",
        "label": "WMMSE (100 iters)",
    },
    # G-R-WMMSE is a different algorithm (parallel across APs), so it leaves
    # the neutral ramp and takes the blue slot.
    "G_R_WMMSE": {
        "marker": "P",
        "linestyle": "-.",
        "color": "#0072B2",
        "label": "G-R-WMMSE (100 iters)",
    },
    # Same algorithm at a smaller budget: a lighter step of the same blue.
    "G_R_WMMSE_10": {
        "marker": "v",
        "linestyle": ":",
        "color": "#56B4E9",
        "label": "G-R-WMMSE (10 iters)",
    },
    # --- out of the paper's lineup (kept for --all-algorithms) --------------
    "MRT": {
        "marker": "v",
        "linestyle": "--",
        "color": "#ff7f0e",
        "label": "MRT",
    },
    "RZF": {
        "marker": "P",
        "linestyle": "-.",
        "color": "#8c564b",
        "label": "RZF",
    },
    "LOCAL_MMSE": {
        "marker": "X",
        "linestyle": "-",
        "color": "#17becf",
        "label": "Local MMSE",
    },
}

ALIASES = {
    # Exact input aliases. Bare DUGNN/SDUGNN are context-dependent and are
    # intentionally not mapped here. Historical dense-profile tables map
    # DUGNN locally, where the producer identifies the architecture.
    "Sparse unfolding": "ADAPTIVE_UNFOLDING",
    "Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "TopK Association + Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "Top-K Association + Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "TopK + Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "Top-K + Sparse Unfolding": "ADAPTIVE_UNFOLDING",
    "topk_sparse_unfolding": "ADAPTIVE_UNFOLDING",
    "SPARSE_UNFOLDING": "ADAPTIVE_UNFOLDING",
    "SparseUnfoldingBeamformer": "ADAPTIVE_UNFOLDING",
    "ServingOnlyUnfolding": "SERVING_ONLY_UNFOLDING",
    "DenseGraphUnfolding": "DENSE_UNFOLDING",
    "AS_DUGNN": "ADAPTIVE_UNFOLDING",
    "AS-DUGNN": "ADAPTIVE_UNFOLDING",
    "AS-DUGNN v2": "ADAPTIVE_UNFOLDING",
    "AS-DUGNN v2 (Ours)": "ADAPTIVE_UNFOLDING",
    "SKA-DU": "SKA_DU",
    "SKA-DU (Ours)": "SKA_DU",
    "TopK Association + SKA-DU": "SKA_DU",
    "Top-K Association + SKA-DU": "SKA_DU",
    "TopK Association + AS-DUGNN": "ADAPTIVE_UNFOLDING",
    "Top-K Association + AS-DUGNN": "ADAPTIVE_UNFOLDING",
    "TopK + AS-DUGNN": "ADAPTIVE_UNFOLDING",
    "Top-K + AS-DUGNN": "ADAPTIVE_UNFOLDING",
    "ATI-SDUGNN": "ADAPTIVE_UNFOLDING",
    "ATI-DUSGNN": "ADAPTIVE_UNFOLDING",
    "DUSGNN": "SERVING_ONLY_UNFOLDING",
    "DenseDUGNN": "DENSE_UNFOLDING",
    "AT-DUGNN": "DENSE_UNFOLDING",

    # --- DeepFP-CF (external learning baseline) -----------------------------
    "DeepFP-CF": "DEEPFP_CF",
    "TopK Association + DeepFP-CF": "DEEPFP_CF",
    "Top-K Association + DeepFP-CF": "DEEPFP_CF",
    "TopK + DeepFP-CF": "DEEPFP_CF",
    "Top-K + DeepFP-CF": "DEEPFP_CF",
    "topk_deepfp_cf": "DEEPFP_CF",

    # --- WMMSE (Shi et al. instantiated on cell-free JT) --------------------
    "WMMSE": "WMMSE",
    "LA-WMMSE": "WMMSE",
    "TopK Association + WMMSE": "WMMSE",
    "Top-K Association + WMMSE": "WMMSE",
    "TopK + WMMSE": "WMMSE",
    "Top-K + WMMSE": "WMMSE",
    "Matching + WMMSE": "WMMSE",
    "Matching+WMMSE": "WMMSE",
    "FixedS_WMMSE": "WMMSE",
    "WMMSE_fixedS": "WMMSE",
    "JT-WMMSE": "WMMSE",
    "TopK Association + JT-WMMSE": "WMMSE",
    "Top-K Association + JT-WMMSE": "WMMSE",
    "topk_wmmse": "WMMSE",
    # Explicit iteration budgets must remain distinct during normalization.
    # Unqualified historical labels retain their existing interpretation.
    "WMMSE@5": "WMMSE",
    "WMMSE (5 iters)": "WMMSE",
    "WMMSE@100": "WMMSE_100",
    "WMMSE_100": "WMMSE_100",
    "WMMSE (100 iters)": "WMMSE_100",
    "TopK Association + WMMSE@5": "WMMSE",
    "TopK Association + WMMSE@100": "WMMSE_100",

    # --- G-R-WMMSE ----------------------------------------------------------
    # A DIFFERENT algorithm from JT-WMMSE: keep it separate so the two curves
    # are never silently merged into one WMMSE line.
    "G-R-WMMSE": "G_R_WMMSE",
    "G-R-WMMSE@100": "G_R_WMMSE",
    "G-R-WMMSE (100 iters)": "G_R_WMMSE",
    "G-R-WMMSE@10": "G_R_WMMSE_10",
    "G-R-WMMSE (10 iters)": "G_R_WMMSE_10",
    "TopK Association + G-R-WMMSE@100": "G_R_WMMSE",
    "TopK Association + G-R-WMMSE@10": "G_R_WMMSE_10",
    "GR-WMMSE": "G_R_WMMSE",
    "G_R_WMMSE": "G_R_WMMSE",
    "TopK Association + G-R-WMMSE": "G_R_WMMSE",
    "Top-K Association + G-R-WMMSE": "G_R_WMMSE",
    "TopK + G-R-WMMSE": "G_R_WMMSE",
    "Top-K + G-R-WMMSE": "G_R_WMMSE",
    "topk_grwmmse": "G_R_WMMSE",

    # --- MRT ----------------------------------------------------------------
    "MRT": "MRT",
    "TopK Association + MRT": "MRT",
    "Top-K Association + MRT": "MRT",
    "TopK + MRT": "MRT",
    "Top-K + MRT": "MRT",
    "CB": "MRT",
    "MR": "MRT",
    "topk_mrt": "MRT",

    # --- RZF ----------------------------------------------------------------
    "RZF": "RZF",
    "TopK Association + RZF": "RZF",
    "Top-K Association + RZF": "RZF",
    "TopK + RZF": "RZF",
    "Top-K + RZF": "RZF",
    "topk_rzf": "RZF",

    # --- Local MMSE ---------------------------------------------------------
    "local MMSE": "LOCAL_MMSE",
    "Local MMSE": "LOCAL_MMSE",
    "LOCAL_MMSE": "LOCAL_MMSE",
    "fixed local MMSE": "LOCAL_MMSE",
    "Fixed local MMSE": "LOCAL_MMSE",
    "TopK Association + local MMSE": "LOCAL_MMSE",
    "Top-K Association + local MMSE": "LOCAL_MMSE",
    "TopK + local MMSE": "LOCAL_MMSE",
    "Top-K + local MMSE": "LOCAL_MMSE",
    "topk_local_mmse": "LOCAL_MMSE",

    # --- registry keys ------------------------------------------------------
    "topk_dugnn": "ADAPTIVE_UNFOLDING",
    "topk_ska_du": "SKA_DU",
}


def get_style(alg_name):
    """Return the marker/linestyle/colour/label dict for one algorithm name."""
    key = ALIASES.get(alg_name, alg_name)
    return ALG_STYLES.get(
        key,
        {"marker": ".", "color": "black", "linestyle": "-", "label": alg_name},
    )


def apply_ieee_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
        "axes.grid": True,
        "grid.alpha": 0.4,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })
