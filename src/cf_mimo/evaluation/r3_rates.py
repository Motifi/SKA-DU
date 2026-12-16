"""R3 per-user rate summaries for the K=10 and K=30 comparisons.

The R3 protocol fixes 1,000 samples laid out as 100 maps x 10 fades, with
``sample_id = 10 * map_idx + fade_idx``.  :func:`summarize` consumes the
unweighted per-user rates, the per-sample user weights ``alpha`` and the
independently scored per-sample WSR (``sum(alpha * rate)``) for every method,
and returns three DataFrames:

``raw``
    Long table with one row per algorithm, sample and user.  Users are ranked
    inside each sample by ascending ``alpha`` with a stable sort and split into
    five equal-count quintiles: 1 is the strongest user (lowest alpha) and 5
    the weakest (highest alpha).
``stats``
    K=10: one row per algorithm with pooled per-user rate percentiles
    (p05/p10/p50, linear interpolation).  Zero rates are kept.  K=30: one row
    per quintile with the mean WMMSE and SKA-DU rates and the SKA-DU
    retention percentage of the WMMSE mean.
``audit``
    One row per algorithm with the maximum and mean absolute difference
    between ``sum(alpha * rate)`` and the supplied reference WSR.

The evaluated methods are fixed.  K=10 requires WMMSE (100 iterations),
G-R-WMMSE (100 iterations), SKA-DU (L=10), DeepFP and Bipartite-GAT; K=30
requires WMMSE (100 iterations) and SKA-DU (L=10).  Iteration budgets and
depth belong to the recorded runs; they cannot be recovered from rate arrays
and are therefore documented here rather than re-validated.

The function is pure NumPy/pandas: it does not write files, train, or run
inference, and it does not mutate its inputs.  Invalid input raises
``ValueError``.  Reference WSR agreement is enforced with ``atol=0.01`` and
``rtol=0``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

N_SAMPLES = 1000
FADES_PER_MAP = 10
N_MAPS = N_SAMPLES // FADES_PER_MAP
N_QUINTILES = 5
WSR_ATOL = 0.01
WSR_RTOL = 0.0
PERCENTILES = (0.05, 0.10, 0.50)

K10_METHODS = ("WMMSE", "G-R-WMMSE", "SKA-DU", "DeepFP", "Bipartite-GAT")
K30_METHODS = ("WMMSE", "SKA-DU")
REQUIRED_METHODS = {10: K10_METHODS, 30: K30_METHODS}

RAW_COLUMNS = (
    "K",
    "algorithm",
    "sample_id",
    "map_idx",
    "fade_idx",
    "user_id",
    "alpha",
    "rate",
    "quintile",
)
K10_STATS_COLUMNS = ("K", "algorithm", "n", "p05", "p10", "p50")
K30_STATS_COLUMNS = ("K", "quintile", "n", "wmmse_mean", "ska_mean", "retention_pct")
AUDIT_COLUMNS = ("K", "algorithm", "max_wsr_error", "mean_abs_wsr_error")


def _check_k(k):
    """Return *k* as a plain int, rejecting anything other than 10 or 30."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be 10 or 30, got {k!r}")
    k = int(k)
    if k not in REQUIRED_METHODS:
        raise ValueError(f"k must be 10 or 30, got {k}")
    return k


def _check_methods(rates, k):
    """Validate the algorithm keys and return them in protocol order."""
    if not isinstance(rates, Mapping):
        raise ValueError("rates must be a mapping from algorithm name to an array")
    keys = tuple(rates)
    if any(not isinstance(name, str) for name in keys):
        raise ValueError("rates keys must be strings")
    required = REQUIRED_METHODS[k]
    missing = [name for name in required if name not in rates]
    extra = sorted(set(keys) - set(required))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        raise ValueError(
            f"k={k} rates must contain exactly {list(required)}: " + "; ".join(details)
        )
    return required


def _as_array(value, shape, name, *, nonnegative):
    """Convert *value* to a finite float64 array of exactly *shape*."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real-valued numeric array") from exc
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and (array < 0).any():
        raise ValueError(f"{name} must be non-negative")
    return array


def _validated_rates(rates, methods, k):
    """Return float64 rate arrays in protocol order."""
    shape = (N_SAMPLES, k)
    return {
        name: _as_array(rates[name], shape, f"rates[{name!r}]", nonnegative=True)
        for name in methods
    }


def _validated_reference(reference, methods):
    """Return per-sample reference WSR arrays in protocol order."""
    if not isinstance(reference, Mapping):
        raise ValueError("reference must be a mapping from algorithm name to per-sample WSR")
    keys = tuple(reference)
    if any(not isinstance(name, str) for name in keys):
        raise ValueError("reference keys must be strings")
    missing = [name for name in methods if name not in reference]
    extra = sorted(set(keys) - set(methods))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        raise ValueError(
            "reference must contain exactly the same algorithms as rates: "
            + "; ".join(details)
        )
    return {
        name: _as_array(
            reference[name], (N_SAMPLES,), f"reference[{name!r}]", nonnegative=True
        )
        for name in methods
    }


def _wsr_errors(alpha, rates, references, methods):
    """Check every method's WSR against its reference and return per-sample errors."""
    errors = {}
    for name in methods:
        wsr = (alpha * rates[name]).sum(axis=1)
        if not np.isfinite(wsr).all():
            raise ValueError(f"rates[{name!r}] * alpha produced a non-finite WSR")
        difference = wsr - references[name]
        if not np.allclose(
            wsr, references[name], rtol=WSR_RTOL, atol=WSR_ATOL
        ):
            sample = int(np.abs(difference).argmax())
            raise ValueError(
                f"reference WSR mismatch for {name!r} at sample {sample}: "
                f"sum(alpha * rate)={wsr[sample]:.6f}, "
                f"reference={references[name][sample]:.6f} "
                f"(atol={WSR_ATOL}, rtol={WSR_RTOL})"
            )
        errors[name] = difference
    return errors


def _quintiles(alpha, k):
    """Assign within-sample alpha quintiles (1 = lowest alpha = strongest)."""
    group_size = k // N_QUINTILES
    order = np.argsort(alpha, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1)
    return ranks // group_size + 1


def _raw_table(methods, alpha, rates, quintile, k):
    """Build the algorithm/sample/user long table."""
    sample_ids = np.arange(N_SAMPLES, dtype=np.int64)
    per_algorithm = N_SAMPLES * k
    flat_alpha = np.tile(alpha.reshape(-1), len(methods))
    return pd.DataFrame(
        {
            "K": np.full(len(methods) * per_algorithm, k, dtype=np.int64),
            "algorithm": np.repeat(np.asarray(methods, dtype=object), per_algorithm),
            "sample_id": np.tile(np.repeat(sample_ids, k), len(methods)),
            "map_idx": np.tile(np.repeat(sample_ids // FADES_PER_MAP, k), len(methods)),
            "fade_idx": np.tile(np.repeat(sample_ids % FADES_PER_MAP, k), len(methods)),
            "user_id": np.tile(np.arange(k, dtype=np.int64), N_SAMPLES * len(methods)),
            "alpha": flat_alpha,
            "rate": np.concatenate([rates[name].reshape(-1) for name in methods]),
            "quintile": np.tile(quintile.reshape(-1), len(methods)),
        },
        columns=list(RAW_COLUMNS),
    )


def _k10_stats(methods, rates, k):
    """Pooled per-user rate percentiles, one row per algorithm."""
    rows = []
    for name in methods:
        # Keeping every value (including exact zeros) is part of the protocol.
        values = rates[name].reshape(-1)
        p05, p10, p50 = np.quantile(values, PERCENTILES, method="linear")
        rows.append(
            {
                "K": k,
                "algorithm": name,
                "n": int(values.size),
                "p05": float(p05),
                "p10": float(p10),
                "p50": float(p50),
            }
        )
    return pd.DataFrame(rows, columns=list(K10_STATS_COLUMNS))


def _k30_stats(rates, quintile, k):
    """Mean WMMSE/SKA-DU rates and SKA-DU retention, one row per quintile."""
    wmmse = rates["WMMSE"].reshape(-1)
    ska = rates["SKA-DU"].reshape(-1)
    flat_quintile = quintile.reshape(-1)
    rows = []
    for index in range(1, N_QUINTILES + 1):
        mask = flat_quintile == index
        n = int(mask.sum())
        if n == 0:
            raise ValueError(f"quintile {index} is empty")
        wmmse_mean = float(wmmse[mask].mean())
        ska_mean = float(ska[mask].mean())
        if not wmmse_mean > 0:
            raise ValueError(
                f"WMMSE mean rate must be positive in quintile {index} "
                "to define the SKA-DU retention percentage"
            )
        rows.append(
            {
                "K": k,
                "quintile": index,
                "n": n,
                "wmmse_mean": wmmse_mean,
                "ska_mean": ska_mean,
                "retention_pct": 100.0 * ska_mean / wmmse_mean,
            }
        )
    return pd.DataFrame(rows, columns=list(K30_STATS_COLUMNS))


def _audit(methods, errors, k):
    """Per-algorithm maximum and mean absolute reference-WSR error."""
    rows = []
    for name in methods:
        absolute = np.abs(errors[name])
        rows.append(
            {
                "K": k,
                "algorithm": name,
                "max_wsr_error": float(absolute.max()),
                "mean_abs_wsr_error": float(absolute.mean()),
            }
        )
    return pd.DataFrame(rows, columns=list(AUDIT_COLUMNS))


def summarize(rates, alpha, reference, k):
    """Build the R3 raw, statistics and WSR-audit DataFrames.

    Parameters
    ----------
    rates : mapping[str, numpy.ndarray]
        Unweighted per-user rates, each value of shape ``(1000, k)``.
    alpha : numpy.ndarray
        Per-sample user weights of shape ``(1000, k)``.  They are shared by all
        algorithms and define the within-sample quintiles.
    reference : mapping[str, numpy.ndarray]
        Independently scored per-sample WSR for the same algorithms, each value
        of shape ``(1000,)``.
    k : int
        Number of users, either 10 or 30.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        ``raw``, ``stats`` and ``audit``, each with a ``K`` column.  See the
        module docstring for their columns.

    Raises
    ------
    ValueError
        If ``k`` is not 10 or 30, a required/extra algorithm is present, a
        shape is wrong, a value is non-finite or negative, or a reference WSR
        differs from ``sum(alpha * rate)`` by more than 0.01.
    """
    k = _check_k(k)
    methods = _check_methods(rates, k)
    rates = _validated_rates(rates, methods, k)
    alpha = _as_array(alpha, (N_SAMPLES, k), "alpha", nonnegative=True)
    reference = _validated_reference(reference, methods)
    errors = _wsr_errors(alpha, rates, reference, methods)
    quintile = _quintiles(alpha, k)

    raw = _raw_table(methods, alpha, rates, quintile, k)
    stats = _k10_stats(methods, rates, k) if k == 10 else _k30_stats(rates, quintile, k)
    audit = _audit(methods, errors, k)
    return raw, stats, audit
