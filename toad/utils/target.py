# -*- coding: utf-8 -*-
"""
Aggregated (binomial) target support.
=====================================

历史约定
--------
toad 原生只接受一维的 ``target``，其中 ``1`` = bad（违约），``0`` = good（正常）。

新增约定：``(Y1, Y2)`` 二维形态
-------------------------------
* ``Y1`` = 该行代表的**样本总数**（total / exposure / trials）
* ``Y2`` = 该行中**违约发生的样本数**（bad / successes）

也就是说，每一行是一个 ``Binomial(Y1, Y2)`` 观测。最典型的来源是把「特征组合完全相同」
的多条明细样本 group-by 压成一行。

对外统一抽象
------------
本模块把两种形态统一成两个一维数组 ``(total, bad)``：

===================  ==================  ================
原始形态             total               bad
===================  ==================  ================
一维 0/1 target      ``ones(n)``         ``target``
二维 ``(Y1, Y2)``    ``Y1``              ``Y2``
===================  ==================  ================

下游所有统计量（badrate / IV / WOE / KS / AUC / 分箱约束）都基于 ``(total, bad)`` 计算。
对一维形态，结果与改造前**逐位一致**。

默认假设（可用参数覆盖）
------------------------
1. ``(Y1, Y2)`` 是「按特征组合聚合」的二项压缩表示，行内样本独立同分布。
   若它其实是「同一主体的多期重复观测」（比如同一客户 12 个月里违约 3 次），
   行内样本不独立，IV / 卡方 / LR 的标准误与 p 值会被高估，需要额外的
   over-dispersion 方差修正 —— 本模块只保证**点估计**正确，不做方差修正。
2. ``0 <= Y2 <= Y1``，允许非整数（加权样本 / 概率估计值），但「逐样本展开」路径
   要求整数。
3. 分箱约束（``min_samples`` / ``n_bins``）按**样本总数** ``sum(Y1)`` 计。
   一维形态下 ``sum(Y1) == len(target)``，与旧行为完全一致。
4. 逻辑回归默认走「逐样本展开」（等价于把压缩数据还原成明细），点估计与
   真实 binomial GLM 的 MLE 完全一致；样本量超过 ``MAX_EXPAND_SAMPLES`` 时
   自动降级为「每拆两行 + sample_weight」（点估计仍然精确，但标准误偏乐观）。
"""

import numpy as np
import pandas as pd

from .func import to_ndarray


__all__ = [
    'MAX_EXPAND_SAMPLES',
    'is_aggregated_target',
    'normalize_target',
    'target_weights',
    'target_badrate',
    'expand_target',
    'expand_full',
    'expand_data',
    'resolve_target_columns',
    'target_columns_of',
]


#: 逐样本展开允许的最大样本数，超过则降级为 sample_weight 方案
MAX_EXPAND_SAMPLES = 2_000_000

#: 浮点比较容差
_EPS = 1e-8


def _to_array(target):
    """把 target 转成 ndarray（不动 dtype）"""
    if isinstance(target, (pd.DataFrame, pd.Series, pd.Index)):
        return np.asarray(target.values)

    return np.asarray(target)


def is_aggregated_target(target):
    """判断 target 是否为 ``(Y1, Y2)`` 聚合形态

    Args:
        target (array-like|Series|DataFrame)

    Returns:
        bool: True -> 二维 (Y1, Y2) 形态；False -> 一维 0/1 形态
    """
    if target is None:
        # 允许 `target=None`（如 `KMeansMerge(feature)` 不需要标签时），视为一维形态
        return False

    arr = _to_array(target)

    if arr.ndim == 1:
        return False

    if arr.ndim == 0:
        # 单个标量，视为一条 0/1 观测
        return False

    if arr.ndim == 2:
        # `(n, 1)` is treated as a 1-dim target (a common pandas artifact)
        if arr.shape[1] == 1:
            return False

        if arr.shape[1] != 2:
            raise ValueError(
                'aggregated target must be a `(Y1, Y2)` array with exactly 2 columns, '
                'got shape {}'.format(arr.shape)
            )
        return True

    raise ValueError(
        'target must be 1-dim (0/1) or 2-dim `(Y1, Y2)`, got {}-dim'.format(arr.ndim)
    )


def _validate(total, bad):
    """校验 (total, bad)"""
    if np.any(~np.isfinite(total)) or np.any(~np.isfinite(bad)):
        raise ValueError('target contains NaN or infinite value')

    if np.any(total < -_EPS):
        raise ValueError('`Y1` (total) of target must be >= 0')

    if np.any(bad < -_EPS):
        raise ValueError('`Y2` (bad) of target must be >= 0')

    if np.any(bad > total + _EPS):
        raise ValueError(
            '`Y2` (bad) of target must not be greater than `Y1` (total), '
            'got max(Y2 - Y1) = {}'.format(float(np.max(bad - total)))
        )

    return True


def normalize_target(target, check=True):
    """把 target 统一成 ``(total, bad)`` 两个一维 float 数组

    Args:
        target (array-like|Series|DataFrame): 一维 0/1 target 或二维 ``(Y1, Y2)``
        check (bool): 是否校验取值合法性

    Returns:
        ndarray: total - 每行样本总数
        ndarray: bad - 每行违约样本数
    """
    if is_aggregated_target(target):
        arr = _to_array(target)
        total = arr[:, 0].astype(np.float64)
        bad = arr[:, 1].astype(np.float64)
        if check:
            _validate(total, bad)
        return total, bad

    t = to_ndarray(target)

    # `(n, 1)` is treated as a 1-dim target (a common pandas artifact)
    if t.ndim == 2 and t.shape[1] == 1:
        t = t.ravel()

    try:
        bad = t.astype(np.float64)
    except (TypeError, ValueError):
        bad = (t == 1).astype(np.float64)

    total = np.ones(len(bad), dtype=np.float64)

    if check:
        _validate(total, bad)

    return total, bad


def target_weights(target):
    """sample weights of a target

    Returns:
        ndarray|None: `Y1` (total counts) when the target is an aggregated
            `(Y1, Y2)` array, otherwise `None`
    """
    if target is None:
        return None

    if not is_aggregated_target(target):
        return None

    total, _ = normalize_target(target)
    return total


def target_badrate(target):
    """计算整体违约率 ``sum(bad) / sum(total)``"""
    total, bad = normalize_target(target)

    s = total.sum()
    if s == 0:
        return np.nan

    return bad.sum() / s


def expand_target(target, drop_zero=True):
    """拆成「每个聚合行 2 条」的稀疏表示，配合 ``sample_weight`` 使用

    第 ``i`` 行拆成：

    * ``(y=1, weight=Y2[i])``
    * ``(y=0, weight=Y1[i] - Y2[i])``

    Args:
        target (array-like): 一维 0/1 或二维 ``(Y1, Y2)``
        drop_zero (bool): 是否丢弃 weight 为 0 的行

    Returns:
        ndarray: y - 0/1
        ndarray: weight - 样本权重，一维形态下全为 1
        ndarray: index - 展开后每一行对应原始数据的行号
    """
    total, bad = normalize_target(target)
    n = len(total)

    if not is_aggregated_target(target):
        return bad, np.ones(n, dtype=np.float64), np.arange(n)

    y = np.tile(np.array([1.0, 0.0]), n)
    weight = np.column_stack([bad, total - bad]).reshape(-1)
    index = np.repeat(np.arange(n), 2)

    if drop_zero:
        mask = weight > 0
        y = y[mask]
        weight = weight[mask]
        index = index[mask]

    return y, weight, index


def expand_full(target, max_samples=MAX_EXPAND_SAMPLES):
    """逐样本展开：把 ``(Y1, Y2)`` 还原成明细行

    第 ``i`` 行展开成 ``Y2[i]`` 条 ``y=1`` 和 ``Y1[i] - Y2[i]`` 条 ``y=0``。

    Args:
        target (array-like): 一维 0/1 或二维 ``(Y1, Y2)``
        max_samples (int): 允许展开的最大样本数，超出抛异常

    Returns:
        ndarray: y - 逐样本的 0/1
        ndarray: index - 展开后每一行对应原始数据的行号
    """
    total, bad = normalize_target(target)
    n = len(total)

    if not is_aggregated_target(target):
        return bad, np.arange(n)

    n_samples = total.sum()

    if n_samples > max_samples:
        raise MemoryError(
            'expanding aggregated target needs {:,} samples which exceeds '
            '`max_samples` ({:,}). Please raise `max_samples`, or the code will '
            'fall back to the weighted (2-row) representation.'.format(
                int(n_samples), int(max_samples),
            )
        )

    counts = np.column_stack([bad, total - bad]).reshape(-1)

    if np.any(np.abs(counts - np.round(counts)) > _EPS):
        raise ValueError(
            '`expand_full` requires integer `(Y1, Y2)`, got non-integer counts'
        )

    counts = np.round(counts).astype(np.int64)

    index = np.repeat(np.repeat(np.arange(n), 2), counts)
    y = np.repeat(np.tile(np.array([1.0, 0.0]), n), counts)

    return y, index


def expand_data(X, y, mode='auto', max_samples=MAX_EXPAND_SAMPLES):
    """把 ``(X, y)`` 展开成可以直接喂给 sklearn 的 ``(X, y, sample_weight)``

    Args:
        X (DataFrame|array-like|None): 特征，``None`` 表示只展开 y
        y (array-like): 一维 0/1 或二维 ``(Y1, Y2)``
        mode (str):
            * ``'auto'``   - 样本量放得下就逐样本展开，否则用 sample_weight（默认）
            * ``'repeat'`` - 强制逐样本展开
            * ``'weight'`` - 强制每拆两行 + sample_weight
            * ``'none'``   - 不展开（仅一维形态可用）
        max_samples (int): ``mode='auto'`` 时允许展开的最大样本数

    Returns:
        X_exp: 展开后的特征（``X is None`` 时为 ``None``）
        y_exp: 展开后的 0/1 target
        weight: ``None`` 表示无需 sample_weight；否则是逐行权重
    """
    if mode not in ('auto', 'repeat', 'weight', 'none'):
        raise ValueError("`mode` must be one of 'auto', 'repeat', 'weight', 'none'")

    if mode == 'none':
        return X, y, None

    aggregated = is_aggregated_target(y)

    if not aggregated:
        return X, y, None

    if mode == 'weight':
        y_exp, weight, index = expand_target(y)
    elif mode == 'repeat':
        y_exp, index = expand_full(y, max_samples=max_samples)
        weight = None
    else:
        total, _ = normalize_target(y)
        if total.sum() <= max_samples:
            y_exp, index = expand_full(y, max_samples=max_samples)
            weight = None
        else:
            y_exp, weight, index = expand_target(y)

    if X is None:
        return None, y_exp, weight

    if isinstance(X, pd.DataFrame):
        X_exp = X.iloc[index].reset_index(drop=True)
    else:
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_exp = X_arr[index]
        else:
            X_exp = X_arr[index]

    return X_exp, y_exp, weight


def target_columns_of(target):
    """如果 target 是「列名」形式，返回列名 list；否则返回 ``None``

    Args:
        target (str|list|tuple|Index|array-like)

    Returns:
        list|None: 长度为 1 或 2 的列名列表；非列名形式返回 ``None``
    """
    if isinstance(target, str):
        return [target]

    if isinstance(target, (list, tuple, pd.Index, np.ndarray)):
        names = list(target)
        if len(names) in (1, 2) and all(isinstance(x, str) for x in names):
            return names

    return None


def resolve_target_columns(frame, target, generate_str=None):
    """把 target 参数统一成 frame 中的列名列表（长度 1 或 2）

    支持三种写法：

    * ``target='target'``                       -> ``['target']``
    * ``target=['Y1', 'Y2']``                   -> ``['Y1', 'Y2']``
    * ``target=<DataFrame|2D ndarray>``         -> 新建临时列后返回列名

    Args:
        frame (DataFrame)
        target (str|list|array-like)
        generate_str (callable): 生成临时列名的函数，默认用 uuid4().hex[:8]

    Returns:
        DataFrame: 可能新增了临时列的 frame
        list: 列名列表
    """
    names = target_columns_of(target)

    if names is not None:
        return frame, names

    if generate_str is None:
        import uuid
        generate_str = lambda: uuid.uuid4().hex[:8]

    if isinstance(target, pd.DataFrame):
        values = target.values
    else:
        values = np.asarray(target)

    if values.ndim == 1:
        cols = [generate_str()]
        frame = frame.copy()
        frame[cols[0]] = values
        return frame, cols

    if values.ndim == 2 and values.shape[1] == 2:
        cols = [generate_str(), generate_str()]
        frame = frame.copy()
        frame[cols[0]] = values[:, 0]
        frame[cols[1]] = values[:, 1]
        return frame, cols

    raise ValueError('target must be 1-dim or a 2-dim `(Y1, Y2)` array')
