"""
Merge module - binning algorithms for feature engineering

This module provides various binning methods including:
- StepMerge: Equal-width binning
- QuantileMerge: Quantile-based binning
- KMeansMerge: KMeans clustering based binning
- DTMerge: Decision tree based binning
- ChiMerge: Chi-square statistic based binning (Rust implementation)
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.cluster import KMeans

from .utils import fillna, bin_by_splits, to_ndarray, clip
from .utils import (
    is_aggregated_target,
    normalize_target,
    target_weights,
    expand_data,
    expand_full,
)
from .utils.decorator import support_dataframe

# Import Rust implementation of ChiMerge
_chi_merge_rust = None
_chi_merge_rust_f64 = None
_chi_merge_rust_i32 = None
_chi_merge_rust_i64 = None

try:
    import toad_core
    # Access functions from toad_core.merge submodule
    _chi_merge_rust = toad_core.merge.chi_merge
    _chi_merge_rust_f64 = toad_core.merge.chi_merge_f64
    _chi_merge_rust_i32 = toad_core.merge.chi_merge_i32
    _chi_merge_rust_i64 = toad_core.merge.chi_merge_i64
except ImportError as e:
    import warnings
    warnings.warn(
        f"Rust chi_merge not available: {e}. "
        "Build with: maturin develop",
        ImportWarning,
    )


DEFAULT_BINS = 10


def _validate_constraint_mode(constraint_mode, n_bins=None, min_samples=None):
    if constraint_mode not in ('any', 'all'):
        raise ValueError("`constraint_mode` must be either 'any' or 'all'")

    if constraint_mode == 'all' and n_bins is None and min_samples is None:
        raise ValueError(
            "`constraint_mode='all'` requires `n_bins` and/or `min_samples`; "
            "`min_threshold` is ignored in this mode"
        )

    return constraint_mode


def StepMerge(feature, nan=None, n_bins=None, clip_v=None, clip_std=None, clip_q=None):
    """Merge by step

    Args:
        feature (array-like)
        nan (number): value will be used to fill nan
        n_bins (int): n groups that will be merged into
        clip_v (number | tuple): min/max value of clipping
        clip_std (number | tuple): min/max std of clipping
        clip_q (number | tuple): min/max quantile of clipping
    Returns:
        array: split points of feature
    """
    if n_bins is None:
        n_bins = DEFAULT_BINS

    if nan is not None:
        feature = fillna(feature, by=nan)

    feature = clip(feature, value=clip_v, std=clip_std, quantile=clip_q)

    max_val = np.nanmax(feature)
    min_val = np.nanmin(feature)

    step = (max_val - min_val) / n_bins
    return np.arange(min_val, max_val, step)[1:]


def _weighted_quantile(values, q, weights):
    """quantile of `values` weighted by `weights`

    For unit weights the result is identical to `np.quantile(values, q)`
    with the default `linear` interpolation.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    mask = np.isfinite(values) & (weights > 0)
    values = values[mask]
    weights = weights[mask]

    order = np.argsort(values, kind='mergesort')
    values = values[order]
    weights = weights[order]

    w_sum = weights.sum()
    if w_sum == 0:
        return np.quantile(values, q)

    # virtual positions of `np.quantile(..., method='linear')`
    pos = (np.cumsum(weights) - weights[0]) / (w_sum - weights[0])

    return np.interp(q, pos, values)


def QuantileMerge(feature, target=None, nan=-1, n_bins=None, q=None, weights=None):
    """Merge by quantile

    Args:
        feature (array-like)
        target (array-like): 0/1 target or aggregated `(Y1, Y2)` target.
            For the aggregated form the quantiles are weighted by `Y1`,
            so the splits are the same as on the un-aggregated data.
        nan (number): value will be used to fill nan
        n_bins (int): n groups that will be merged into
        q (array-like): list of percentage split points
        weights (array-like): explicit sample weights, overrides `target`

    Returns:
        array: split points of feature
    """
    if n_bins is None and q is None:
        n_bins = DEFAULT_BINS

    if q is None:
        step = 1 / n_bins
        q = np.arange(0, 1, step)

    feature = fillna(feature, by=nan)

    if weights is None:
        weights = target_weights(target)

    if weights is None:
        splits = np.quantile(feature, q)
    else:
        splits = _weighted_quantile(feature, q, weights)

    return np.unique(splits)[1:]


def KMeansMerge(feature, target=None, nan=-1, n_bins=None, random_state=1):
    """Merge by KMeans

    Args:
        feature (array-like)
        target (array-like): target will be used to fit kmeans model
        nan (number): value will be used to fill nan
        n_bins (int): n groups that will be merged into
        random_state (int): random state will be used for kmeans model

    Returns:
        array: split points of feature
    """
    if n_bins is None:
        n_bins = DEFAULT_BINS

    feature = fillna(feature, by=nan)

    model = KMeans(
        n_clusters=n_bins,
        random_state=random_state
    )

    if is_aggregated_target(target):
        # each aggregated row is weighted by its sample count `Y1`
        total, _ = normalize_target(target)
        model.fit(feature.reshape((-1, 1)), None, sample_weight=total)
    else:
        model.fit(feature.reshape((-1, 1)), target)

    centers = np.sort(model.cluster_centers_.reshape(-1))

    l = len(centers) - 1
    splits = np.zeros(l)
    for i in range(l):
        splits[i] = (centers[i] + centers[i+1]) / 2

    return splits


# ---------------------------------------------------------------------------
# ChiMerge - pure numpy port of the Rust kernel
#
# The Rust `chi_merge_generic` takes `target: &[i32]` and therefore has no
# notion of sample weights: an aggregated `(Y1, Y2)` target can only be fed
# to it after expanding it back to per-sample rows. The numpy port below
# builds the very same contingency table directly from `(good, bad)` counts,
# so the aggregated case needs **no expansion at all**.
#
# For un-weighted data every entry of the contingency table is an exact
# integer, hence the result is bit-identical to the Rust kernel (the chi
# terms are accumulated in the same `j`-outer / `k`-inner order).
# ---------------------------------------------------------------------------

#: matching tolerance used by the Rust kernel when collecting the pairs that
#: share the smallest chi-square
_CHI_EPS = np.finfo(np.float64).eps


def chi_merge_numpy(feature, target, n_bins=None, min_samples=None,
                    min_threshold=None, nan=-1, balance=True,
                    constraint_mode='any'):
    """Chi-Merge in numpy

    Supports both the plain ``0/1`` target and the aggregated ``(Y1, Y2)``
    target; the latter is counted straight into the contingency table
    instead of being expanded to per-sample rows.

    Args:
        feature (array-like)
        target (array-like): 0/1 target, or aggregated `(Y1, Y2)` target
        n_bins (int): bins will be merged into
        min_samples (number): min samples in each group, a value < 1 is
            treated as a percentage of the sample count (`sum(Y1)`)
        min_threshold (number): min threshold of chi-square
        nan (number): value to replace NaN
        balance (bool): balance chi-square by the size of the pair
        constraint_mode (str): 'any' keeps the legacy stop behavior, 'all'
            requires every hard constraint to be satisfied at once

    Returns:
        array: array of split points
    """
    _validate_constraint_mode(
        constraint_mode,
        n_bins=n_bins,
        min_samples=min_samples,
    )

    if n_bins is None and min_samples is None and min_threshold is None:
        n_bins = DEFAULT_BINS

    raw = to_ndarray(feature)
    original_dtype = raw.dtype

    f = raw.astype(np.float64)
    if f.size and np.isnan(f).any():
        f = np.where(np.isnan(f), float(nan), f)

    f_unique = np.unique(f) if f.size else np.array([], dtype=np.float64)
    if not f_unique.size:
        return np.array([], dtype=original_dtype)

    # row index of every sample inside `f_unique`
    f_idx = np.searchsorted(f_unique, f)

    # `(total, bad)` unifies the two target forms:
    #   one-dimensional 0/1 -> total = 1,          bad = y
    #   aggregated (Y1, Y2) -> total = Y1,         bad = Y2
    total, bad = normalize_target(target)
    good = total - bad

    n_samples = float(total.sum())
    if n_samples <= 0:
        return np.array([], dtype=original_dtype)

    # target classes that actually occur, ordered as they would be after
    # expanding the target back to per-sample rows
    columns = []
    if float(good.sum()) > 0:
        columns.append(good)
    if float(bad.sum()) > 0:
        columns.append(bad)

    counts = np.zeros((len(f_unique), len(columns)), dtype=np.float64)
    for j, col in enumerate(columns):
        counts[:, j] = np.bincount(
            f_idx, weights=np.asarray(col, dtype=np.float64),
            minlength=len(f_unique),
        )

    if min_samples is not None:
        if min_samples < 1:
            min_samples_val = n_samples * min_samples
        else:
            min_samples_val = float(min_samples)
    else:
        min_samples_val = None

    splits = _chi_merge_counts(
        f_unique, counts,
        n_bins=n_bins,
        min_samples=min_samples_val,
        min_threshold=min_threshold,
        balance=balance,
        constraint_mode=constraint_mode,
    )

    if np.issubdtype(original_dtype, np.integer):
        return splits.astype(original_dtype)

    return splits


def _chi_should_break(counts, n_bins, min_samples, constraint_mode):
    """stop condition, ported 1:1 from the Rust `should_break`"""
    if constraint_mode == 'any':
        if n_bins is not None and counts.shape[0] <= n_bins:
            return True

        if min_samples is not None and float(counts.sum(axis=1).min()) > min_samples:
            return True

        return False

    has_hard = False
    satisfied = True

    if n_bins is not None:
        has_hard = True
        satisfied = satisfied and counts.shape[0] <= n_bins

    if min_samples is not None:
        has_hard = True
        satisfied = satisfied and float(counts.sum(axis=1).min()) >= min_samples

    return has_hard and satisfied


def _chi_pair_statistic(counts, balance):
    """chi-square of every adjacent pair, shape `(m - 1,)`

    The terms are accumulated in the same order as the Rust kernel
    (`j` outer, `k` inner) so that the floating point stays identical.
    """
    lower = counts[:-1]
    upper = counts[1:]

    rows = np.stack([lower.sum(axis=1), upper.sum(axis=1)], axis=1)
    cols = lower + upper
    total = rows.sum(axis=1)

    # the Rust kernel skips pairs whose total count is zero
    valid = total > 0
    safe_total = np.where(valid, total, 1.0)

    m, c = lower.shape
    chi = np.zeros(m, dtype=np.float64)

    for j in range(2):
        obs = lower if j == 0 else upper
        rowsum = rows[:, j]

        for k in range(c):
            e = rowsum * cols[:, k] / safe_total
            nz = e != 0

            term = np.zeros(m, dtype=np.float64)
            term[nz] = (obs[nz, k] - e[nz]) ** 2 / e[nz]

            chi = chi + term

    chi[~valid] = np.inf

    if balance:
        chi = chi * np.where(valid, total, 1.0)

    return chi


def _chi_apply_merge(counts, chi_ix):
    """merge row `ix + 1` into row `ix` for every index in `chi_ix`"""
    merged = counts.copy()

    last_ix = chi_ix[0]
    retain_ix = chi_ix[0]

    # contiguous runs collapse into their head, matching the Rust behaviour
    for ix in chi_ix:
        if ix - last_ix > 1:
            retain_ix = ix

        merged[retain_ix] += merged[ix + 1]
        last_ix = ix

    drop = np.zeros(counts.shape[0], dtype=bool)
    drop[chi_ix + 1] = True
    keep = np.nonzero(~drop)[0]

    return keep, merged[keep]


def _chi_merge_counts(f_unique, counts, n_bins=None, min_samples=None,
                      min_threshold=None, balance=True,
                      constraint_mode='any'):
    """iteratively merge the adjacent pair with the smallest chi-square"""
    f_unique = np.asarray(f_unique)

    while True:
        if _chi_should_break(counts, n_bins, min_samples, constraint_mode):
            break

        if counts.shape[0] <= 1:
            break

        chi = _chi_pair_statistic(counts, balance)

        if not np.isfinite(chi).any():
            break

        chi_min = float(chi[np.isfinite(chi)].min())

        # legacy mode keeps `min_threshold` as an independent stop condition
        if constraint_mode == 'any' and min_threshold is not None:
            if chi_min > min_threshold:
                break

        # the Rust kernel keeps every pair within `f64::EPSILON` of the minimum
        chi_ix = np.nonzero(np.abs(chi - chi_min) < _CHI_EPS)[0]
        if not chi_ix.size:
            break

        keep_rows, counts = _chi_apply_merge(counts, chi_ix)
        f_unique = f_unique[keep_rows]

    if f_unique.size > 1:
        return f_unique[1:]

    return f_unique[:0]


def DTMerge(feature, target, nan=-1, n_bins=None, min_samples=1, **kwargs):
    """Merge by Decision Tree

    Args:
        feature (array-like)
        target (array-like): target will be used to fit decision tree
        nan (number): value will be used to fill nan
        n_bins (int): n groups that will be merged into
        min_samples (int): min number of samples in each leaf nodes

    Returns:
        array: array of split points
    """
    if n_bins is None and min_samples == 1:
        n_bins = DEFAULT_BINS

    feature = fillna(feature, by=nan)

    tree = DecisionTreeClassifier(
        min_samples_leaf=min_samples,
        max_leaf_nodes=n_bins,
        **kwargs,
    )

    if is_aggregated_target(target):
        # `(Y1, Y2)` -> split each row into a bad row and a good row with weights,
        # so `min_samples` is counted by sample counts (`Y1`), not by row counts
        X_fit, y_fit, weight = expand_data(feature, target, mode='weight')
        tree.fit(X_fit.reshape((-1, 1)), y_fit, sample_weight=weight)
    else:
        tree.fit(feature.reshape((-1, 1)), target)

    thresholds = tree.tree_.threshold
    thresholds = thresholds[thresholds != _tree.TREE_UNDEFINED]
    return np.sort(thresholds)


# ChiMerge is imported from Rust implementation above
# If not available, provide a fallback
if _chi_merge_rust is None:
    def _ChiMergeBase(feature, target, n_bins=None, min_samples=None,
                min_threshold=None, nan=-1, balance=True,
                constraint_mode='any'):
        """Chi-Merge (Python fallback)

        Note: This is a fallback implementation. For better performance,
        ensure the Rust extension is properly built.

        Args:
            feature (array-like): feature to be merged
            target (array-like): a array of target classes
            n_bins (int): n bins will be merged into
            min_samples (number): min sample in each group, if float, it will be the percentage of samples
            min_threshold (number): min threshold of chi-square
            constraint_mode (str): 'any' keeps legacy stop behavior, 'all'
                requires all provided hard constraints to be satisfied

        Returns:
            array: array of split points
        """
        _validate_constraint_mode(
            constraint_mode,
            n_bins=n_bins,
            min_samples=min_samples,
        )
        return chi_merge_numpy(
            feature, target,
            n_bins=n_bins,
            min_samples=min_samples,
            min_threshold=min_threshold,
            nan=nan,
            balance=balance,
            constraint_mode=constraint_mode,
        )
else:
    # Wrap Rust implementation with type conversion
    def _ChiMergeBase(feature, target, n_bins=None, min_samples=None,
                min_threshold=None, nan=-1, balance=True,
                constraint_mode='any'):
        """Chi-Merge using Rust implementation

        Args:
            feature (array-like): feature to be merged
            target (array-like): a array of target classes
            n_bins (int): n bins will be merged into
            min_samples (number): min sample in each group, if float, it will be the percentage of samples
            min_threshold (number): min threshold of chi-square
            nan (number): value to replace NaN
            balance (bool): whether to balance chi-square by group size
            constraint_mode (str): 'any' keeps legacy stop behavior, 'all'
                requires all provided hard constraints to be satisfied

        Returns:
            array: array of split points
        """
        _validate_constraint_mode(
            constraint_mode,
            n_bins=n_bins,
            min_samples=min_samples,
        )

        # Convert to numpy arrays without forcing dtype conversion
        feature_arr = to_ndarray(feature)
        target_arr = to_ndarray(target).astype(np.int32)

        # Choose the appropriate Rust function based on input dtype
        if _chi_merge_rust_f64 is not None and np.issubdtype(feature_arr.dtype, np.floating):
            # Use f64 version for floating point data
            return _chi_merge_rust_f64(
                feature_arr.astype(np.float64), target_arr,
                n_bins=n_bins,
                min_samples=min_samples,
                min_threshold=min_threshold,
                nan=float(nan),
                balance=balance,
                constraint_mode=constraint_mode
            )
        elif _chi_merge_rust_i32 is not None and np.issubdtype(feature_arr.dtype, np.integer) and feature_arr.dtype in [np.int32]:
            # Use i32 version for int32 data
            return _chi_merge_rust_i32(
                feature_arr.astype(np.int32), target_arr,
                n_bins=n_bins,
                min_samples=min_samples,
                min_threshold=min_threshold,
                nan=int(nan),
                balance=balance,
                constraint_mode=constraint_mode
            )
        elif _chi_merge_rust_i64 is not None and np.issubdtype(feature_arr.dtype, np.integer):
            # Use i64 version for integer data (default for integers)
            return _chi_merge_rust_i64(
                feature_arr.astype(np.int64), target_arr,
                n_bins=n_bins,
                min_samples=min_samples,
                min_threshold=min_threshold,
                nan=int(nan),
                balance=balance,
                constraint_mode=constraint_mode
            )
        else:
            # Fallback to original implementation for compatibility
            feature_arr = feature_arr.astype(np.float64)
            target_arr = target_arr.astype(np.int32)
            return _chi_merge_rust(
                feature_arr, target_arr,
                n_bins=n_bins,
                min_samples=min_samples,
                min_threshold=min_threshold,
                nan=nan,
                balance=balance,
                constraint_mode=constraint_mode
            )


def ChiMerge(feature, target, n_bins=None, min_samples=None,
             min_threshold=None, nan=-1, balance=True,
             constraint_mode='any'):
    """Chi-Merge (supports 0/1 and aggregated `(Y1, Y2)` target)

    Args:
        feature (array-like)
        target (array-like): 0/1 target, or aggregated `(Y1, Y2)` target
        n_bins (int)
        min_samples (number): counts of samples per group, by sample count
        min_threshold (number)
        nan (number)
        balance (bool)
        constraint_mode (str)

    Returns:
        array: array of split points
    """
    if not is_aggregated_target(target):
        return _ChiMergeBase(
            feature, target,
            n_bins=n_bins, min_samples=min_samples,
            min_threshold=min_threshold, nan=nan,
            balance=balance, constraint_mode=constraint_mode,
        )

    # Rust `chi_merge` has no sample-weight argument, so an aggregated target
    # must go through the numpy port: it counts `(Y1 - Y2, Y2)` straight into
    # the contingency table, giving the same splits as the expanded data while
    # never materialising it.
    return chi_merge_numpy(
        feature, target,
        n_bins=n_bins, min_samples=min_samples,
        min_threshold=min_threshold, nan=nan,
        balance=balance, constraint_mode=constraint_mode,
    )


@support_dataframe(require_target=False)
def merge(feature, target=None, method='dt', return_splits=False, **kwargs):
    """merge feature into groups

    Args:
        feature (array-like)
        target (array-like)
        method (str): 'dt', 'chi', 'quantile', 'step', 'kmeans' - the strategy to be used to merge feature
        return_splits (bool): if needs to return splits
        n_bins (int): n groups that will be merged into


    Returns:
        array: a array of merged label with the same size of feature
        array: list of split points
    """
    method = method.lower()
    assert method in ['dt', 'chi', 'quantile', 'step', 'kmeans'], \
        "`method` must be in ['dt', 'chi', 'quantile', 'step', 'kmeans']"

    feature = to_ndarray(feature)
    method = method.lower()

    if method == 'dt':
        splits = DTMerge(feature, target, **kwargs)
    elif method == 'chi':
        splits = ChiMerge(feature, target, **kwargs)
    elif method == 'quantile':
        splits = QuantileMerge(feature, target=target, **kwargs)
    elif method == 'step':
        splits = StepMerge(feature, **kwargs)
    elif method == 'kmeans':
        splits = KMeansMerge(feature, target=target, **kwargs)
    else:
        splits = np.empty(shape=(0,))

    if len(splits):
        bins = bin_by_splits(feature, splits)
    else:
        bins = np.zeros(len(feature))

    if return_splits:
        return bins, splits

    return bins
