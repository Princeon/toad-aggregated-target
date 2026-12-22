from joblib import Parallel, delayed

import numpy as np
import pandas as pd

from scipy import stats
from .metrics import KS, AUC, F1, PSI

from .utils import (
    np_count,
    np_unique,
    to_ndarray,
    feature_splits,
    is_continuous,
    inter_feature,
    split_target,
    is_aggregated_target,
    normalize_target,
    target_badrate,
    resolve_target_columns,
)

from .utils.decorator import Decorator, support_dataframe

STATS_EMPTY = np.nan


def _gini_from_counts(good, bad):
    """gini by counts of good / bad

    Args:
        good (number): counts of good (`0`) samples
        bad (number): counts of bad (`1`) samples
    """
    size = good + bad
    if size == 0:
        return STATS_EMPTY

    return 1 - (good / size) ** 2 - (bad / size) ** 2


def gini(target):
    """get gini index of a feature

    Args:
        target (array-like): list of target that will be calculate gini,
            it can be a 0/1 array or an aggregated `(Y1, Y2)` array

    Returns:
        number: gini value
    """
    if is_aggregated_target(target):
        total, bad = normalize_target(target)
        return _gini_from_counts(float((total - bad).sum()), float(bad.sum()))

    target = to_ndarray(target)
    v, c = np.unique(target, return_counts = True)

    return 1 - ((c / target.size) ** 2).sum()

def _gini_cond(feature, target):
    """private conditional gini function

    Args:
        feature (numpy.ndarray)
        target (numpy.ndarray)

    Returns:
        number: conditional gini value
    """
    total, bad = normalize_target(target)
    size = total.sum()

    value = 0
    for v, c in zip(*np_unique(feature, return_counts = True)):
        mask = feature == v
        sub_bad = bad[mask].sum()
        sub_total = total[mask].sum()
        value += sub_total / size * _gini_from_counts(sub_total - sub_bad, sub_bad)

    return value

@support_dataframe
def gini_cond(feature, target):
    """get conditional gini index of a feature

    Args:
        feature (array-like)
        target (array-like)

    Returns:
        number: conditional gini value. If feature is continuous, it will return the best gini value when the feature bins into two groups
    """
    if not is_continuous(feature):
        return _gini_cond(feature, target)

    # find best split for continuous data
    splits = feature_splits(feature, target)
    best = 999

    for f in inter_feature(feature, splits):
        v = _gini_cond(f, target)
        if v < best:
            best = v
    return best

def _entropy_from_counts(good, bad):
    """information entropy by counts of good / bad

    Args:
        good (number): counts of good (`0`) samples
        bad (number): counts of bad (`1`) samples
    """
    size = good + bad
    if size == 0:
        return STATS_EMPTY

    prob = np.array([good, bad]) / size
    return stats.entropy(prob)


def entropy(target):
    """get infomation entropy of a feature

    Args:
        target (array-like): it can be a 0/1 array or an aggregated `(Y1, Y2)` array

    Returns:
        number: information entropy
    """
    if is_aggregated_target(target):
        total, bad = normalize_target(target)
        return _entropy_from_counts(float((total - bad).sum()), float(bad.sum()))

    target = to_ndarray(target)
    uni, counts = np.unique(target, return_counts = True)
    prob = counts / len(target)
    entropy = stats.entropy(prob)
    return entropy

def _entropy_cond(feature, target):
    """private conditional entropy func

    Args:
        feature (numpy.ndarray)
        target (numpy.ndarray)

    Returns:
        number: conditional information entropy
    """
    total, bad = normalize_target(target)
    size = total.sum()

    value = 0
    for v, c in zip(*np_unique(feature, return_counts = True)):
        mask = feature == v
        sub_bad = bad[mask].sum()
        sub_total = total[mask].sum()
        value += sub_total / size * _entropy_from_counts(sub_total - sub_bad, sub_bad)

    return value

@support_dataframe
def entropy_cond(feature, target):
    """get conditional entropy of a feature

    Args:
        feature (array-like)
        target (array-like)

    Returns:
        number: conditional information entropy. If feature is continuous, it will return the best entropy when the feature bins into two groups
    """
    feature = to_ndarray(feature)
    target = to_ndarray(target)

    if not is_continuous(feature):
        return _entropy_cond(feature, target)

    # find best split for continuous data
    splits = feature_splits(feature, target)
    best = 0
    for f in inter_feature(feature, splits):
        v = _entropy_cond(f, target)
        if v > best:
            best = v
    return best


def probability(target, mask = None):
    """get probability of target by mask

    Args:
        target (array-like): 0/1 target, or aggregated `(Y1, Y2)` target
        mask (array-like): bool mask of samples in one group

    Returns:
        number: `y_prob` - probability of bad in the group / all bad
        number: `n_prob` - probability of good in the group / all good
    """
    if mask is None:
        return 1, 1

    total, bad = normalize_target(target)
    good = total - bad

    # keep `1` as default when the class is empty, same as `np_count(..., default = 1)`
    counts_0 = max(good.sum(), 1)
    counts_1 = max(bad.sum(), 1)

    sub_0 = max(good[mask].sum(), 1)
    sub_1 = max(bad[mask].sum(), 1)

    y_prob = sub_1 / counts_1
    n_prob = sub_0 / counts_0

    return y_prob, n_prob


def WOE(y_prob, n_prob):
    """get WOE of a group

    Args:
        y_prob: the probability of grouped y in total y
        n_prob: the probability of grouped n in total n

    Returns:
        number: woe value
    """
    return np.log(y_prob / n_prob)


def _IV(feature, target):
    """private information value func

    Args:
        feature (array-like)
        target (array-like)

    Returns:
        number: IV
        Series: IV of each groups
    """
    feature = to_ndarray(feature)
    target = to_ndarray(target)

    iv = {}

    for v in np.unique(feature):
        y_prob, n_prob = probability(target, mask = (feature == v))

        iv[v] = (y_prob - n_prob) * WOE(y_prob, n_prob)

    iv = pd.Series(iv)
    return iv.sum(), iv


@support_dataframe
def IV(feature, target, return_sub = False, **kwargs):
    """get the IV of a feature

    Args:
        feature (array-like)
        target (array-like)
        return_sub (bool): if need return IV of each groups
        n_bins (int): n groups that the feature will bin into
        method (str): the strategy to be used to merge feature, default is 'dt'
        **kwargs (): other options for merge function
    """
    if is_continuous(feature):
        from .merge import merge
        feature = merge(feature, target, **kwargs)

    iv, sub = _IV(feature, target)

    if return_sub:
        return iv, sub
    
    return iv


def badrate(target):
    """calculate badrate

    Args:
        target (array-like): target array which `1` is bad.
            It also supports the aggregated `(Y1, Y2)` form, in which case
            `badrate = sum(Y2) / sum(Y1)`

    Returns:
        float
    """
    if is_aggregated_target(target):
        return target_badrate(target)

    return np.sum(target) / len(target)


def VIF(frame):
    """calculate vif

    Args:
        frame (ndarray|DataFrame)

    Returns:
        Series
    """
    index = None
    if isinstance(frame, pd.DataFrame):
        index = frame.columns
        frame = frame.values
    
    from sklearn.linear_model import LinearRegression

    model = LinearRegression(fit_intercept = False)

    l = frame.shape[1]
    vif = np.zeros(l)

    for i in range(l):
        X = frame[:, np.arange(l) != i]
        y = frame[:, i]
        model.fit(X, y)

        pre_y = model.predict(X)

        vif[i] = np.sum(y ** 2) / np.sum((pre_y - y) ** 2)
    
    return pd.Series(vif, index = index)



class indicator(Decorator):
    """indicator decorator
    """
    # indicator name
    name = 'indicator'
    need_merge = False
    dtype = None

    def wrapper(self, *args, **kwargs):
        return self.call(*args, **kwargs)

# default indicators
INDICATORS = {
    'iv': indicator(name = 'iv', need_merge = True)(IV),
    'gini': indicator(name = 'gini')(gini_cond),
    'entropy': indicator(name = 'entropy')(entropy_cond),
    'auc': indicator(name = 'auc', dtype = np.number)(AUC),
    'ks': indicator(name = 'ks', dtype = np.number)(KS),
    'unique': indicator(name = 'unique')(lambda x, *arg: len(np_unique(x))),
}


def column_quality(feature, target, name = 'feature', indicators = [], need_merge = False, **kwargs):
    """calculate quality of a feature

    Args:
        feature (array-like)
        target (array-like)
        name (str): feature's name that will be setted in the returned Series
        indicators (list): list of indicator functions
        need_merge (bool): if need merge feature

    Returns:
        Series: a list of quality with the feature's name
    """
    feature = to_ndarray(feature)
    target = to_ndarray(target)

    if not np.issubdtype(feature.dtype, np.number):
        feature = feature.astype(str)

    # get bin feature
    bin_feature = feature
    if need_merge and is_continuous(feature):
        from .merge import merge
        bin_feature = merge(feature, target, **kwargs)

    res = {}  
    for func in indicators:
        # filter by dtype
        if func.dtype is not None and not isinstance(feature.dtype, func.dtype):
            res[func.name] = STATS_EMPTY
            continue

        # if function need use bin feature
        if func.need_merge:
            res[func.name] = func(bin_feature, target)
            continue
        
        res[func.name] = func(feature, target)

    row = pd.Series(res)

    row.name = name
    return row


def quality(dataframe, target = 'target', cpu_cores = 0, iv_only = False, indicators = ['iv', 'gini', 'entropy', 'unique'], **kwargs):
    """get quality of features in data

    Args:
        dataframe (DataFrame): dataframe that will be calculate quality
        target (str): the target's name in dataframe
        iv_only (bool): `deprecated`. if only calculate IV
        indicators (list): indictors will be calc, it can be customized indictor functions, default is ['iv', 'gini', 'entropy', 'unique']
        cpu_cores (int): the maximun number of CPU cores will be used, `0` means all CPUs will be used, 
            `-1` means all CPUs but one will be used.

    Returns:
        DataFrame: quality of features with the features' name as row name
    """
    frame, target = split_target(dataframe, target)

    if iv_only:
        import warnings
        warnings.warn(
            """`iv_only` will be deprecated soon,
                please use `indicators = ['iv']` instead!
            """,
            DeprecationWarning,
        )

        dummy_func = lambda x, t: STATS_EMPTY

        indicators = [
            'iv',
            indicator(name = 'gini')(dummy_func),
            indicator(name = 'entropy')(dummy_func),
            'unique',
        ]
    
    
    need_merge = False
    for i, f in enumerate(indicators):
        # replace str type indicator to function
        if isinstance(f, str):
            assert f in INDICATORS

            indicators[i] = INDICATORS[f]
        
        # update need merge flag
        need_merge |= indicators[i].need_merge
    
    
    if cpu_cores < 1:
        cpu_cores = cpu_cores - 1
    
    
    pool = Parallel(n_jobs = cpu_cores)

    jobs = []
    for name, series in frame.items():
        jobs.append(delayed(column_quality)(
            series,
            target,
            name = name,
            indicators = indicators,
            need_merge = need_merge,
            **kwargs
        ))

    rows = pool(jobs)


    return pd.DataFrame(rows).sort_values(
        by = indicators[0].name,
        ascending = False,
    )


def feature_bin_stats(df_bin, feature, target):
    """calculate the detail info of a feature after bin

    Args:
        df_bin (dataframe has featute and target columns)
        feature (str): name of the binned feature column
        target (str|list|array-like): name of the 0/1 target column, or the
            names of the aggregated `(Y1, Y2)` columns, or the target data itself
    Returns:
        DataFrame: contains good, bad, badrate, prop, y_prop, n_prop, woe, iv
    """
    df_bin, target_cols = resolve_target_columns(df_bin, target)

    if len(target_cols) == 1:
        target_data = df_bin[target_cols[0]]
    else:
        target_data = df_bin[target_cols]

    total, bad = normalize_target(target_data)

    frame = pd.DataFrame({
        feature: to_ndarray(df_bin[feature]),
        'total': total,
        'bad': bad,
    })

    table = frame.groupby(feature, as_index = False).agg(
        total = ('total', 'sum'),
        bad = ('bad', 'sum'),
    ).reset_index(drop = True)

    table['good'] = table['total'] - table['bad']
    table['badrate'] = table['bad'] / table['total']
    table['prop'] = table['total'] / table['total'].sum()
    table['y_prop'] = table['good'] / table['good'].sum()
    table['n_prop'] = table['bad'] / table['bad'].sum()
    table['woe'] = table.apply(lambda x : WOE(x['y_prop'], x['n_prop']),axis=1)
    table['iv'] = table.apply(lambda x : (x['y_prop'] - x['n_prop']) * WOE(x['y_prop'], x['n_prop']), axis=1)
    return table
