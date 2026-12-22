# -*- coding: utf-8 -*-
"""
严格的 binomial GLM（logit link），IRLS 求解，只依赖 numpy / scipy。
====================================================================

为什么需要它
------------
``(Y1, Y2)`` 聚合目标场景下，逻辑回归有两条路：

1. **展开 + sample_weight**（``utils.target.expand_data``）
   点估计（系数）与真实 MLE 完全一致，但：

   * ``sample_weight`` 版把 ``N = sum(Y1)`` 个样本压成 ``2n`` 行，
     统计量（标准误 / p 值 / AIC）依赖的样本量口径会失真；
   * ``sklearn.LogisticRegression`` 默认带 L2 正则且不提供标准误。

2. **严格 binomial GLM**（本模块）
   直接对每一行 ``Binomial(Y1_i, Y2_i)`` 建模，
   ``Fisher information = X' W X``，``W = diag(Y1 * p * (1-p))``，
   得到的**标准误、z 值、p 值、似然、AIC/BIC 都是精确的**。

两者在数学上等价：把聚合行展开成明细后做 Bernoulli GLM，与对聚合数据做
binomial GLM，拥有**完全相同的对数似然、得分函数和 Fisher 信息矩阵**，
因此收敛到完全相同的解（本模块的测试对此做了逐位验证）。

本实现刻意不引入 ``statsmodels``，保持 toad 的轻量依赖。

用法
----
::

    from toad.glm import BinomialGLM

    model = BinomialGLM().fit(X_woe, agg[['Y1', 'Y2']])   # binomial 形式
    model = BinomialGLM().fit(X_woe, raw['target'])       # Bernoulli 形式同样支持

    model.summary()          # coef / std_err / z / p_value / 置信区间
    model.predict_proba(X)   # (n, 2)
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from .utils import normalize_target, is_aggregated_target


__all__ = ['BinomialGLM', 'DEFAULT_MAX_ITER', 'COV_TYPES']


#: 支持的协方差估计类型
COV_TYPES = ('nonrobust', 'HC0', 'HC1', 'HC2', 'HC3', 'cluster')

#: IRLS 最大迭代次数
DEFAULT_MAX_ITER = 100

#: 线性预测器的截断范围，防止完全分离时 exp 溢出
_ETA_MAX = 30.0

#: 概率的裁剪下界，保证 log 有定义
_P_EPS = 1e-12


def _sigmoid(eta):
    return expit(np.clip(eta, -_ETA_MAX, _ETA_MAX))


def _loglikelihood(s, m, p):
    """二项对数似然（不含组合数项，与 atatsmodels / sklearn 口径一致）

    Args:
        s (ndarray): successes (bad)
        m (ndarray): trials (total)
        p (ndarray): predicted probability of success
    """
    p = np.clip(p, _P_EPS, 1 - _P_EPS)
    return np.sum(s * np.log(p) + (m - s) * np.log1p(-p))


def _as_matrix(X):
    """把 X 统一成 (DataFrame|None, ndarray, columns)"""
    if isinstance(X, pd.Series):
        X = X.to_frame()

    if isinstance(X, pd.DataFrame):
        return X, X.values.astype(np.float64), list(X.columns)

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    return None, arr, ['x{}'.format(i) for i in range(arr.shape[1])]


class BinomialGLM:
    """binomial GLM with logit link, solved by IRLS (Fisher scoring)

    接口对齐 ``sklearn``，可直接替换 ``LogisticRegression``；
    额外提供 ``summary()`` / ``bse_`` / ``zvalues_`` / ``pvalues_`` / ``llf``
    等统计推断量。

    Args:
        fit_intercept (bool): 是否包含截距项
        max_iter (int): IRLS 最大迭代次数
        tol (float): 收敛阈值（参数增量与对数似然增量）
        cov_type (str): 协方差矩阵估计方式，默认 ``'nonrobust'`` 为常规
            Fisher information 逆矩阵；``'HC0'`` ~ ``'HC3'`` 为三明治稳健估计，
            用于真实数据常见的**过度离散**（over-dispersion）；
            ``'cluster'`` 为按群聚类的稳健估计，需要同时给出 ``groups``
        scale (str|None): 额外的离散度修正，``'X2'`` 用 Pearson 卡方 / 自由度，
            ``'dev'`` 用偏差 / 自由度，``None`` 表示不修正
        groups (array-like): ``cov_type='cluster'`` 时的群标签
    """

    def __init__(self, fit_intercept=True, max_iter=DEFAULT_MAX_ITER, tol=1e-8,
                 cov_type='nonrobust', scale=None, groups=None):
        if cov_type not in COV_TYPES:
            raise ValueError(
                "`cov_type` must be one of {}, got '{}'".format(
                    COV_TYPES, cov_type
                )
            )

        if cov_type == 'cluster' and groups is None:
            raise ValueError(
                "`cov_type='cluster'` requires `groups` to be given"
            )

        if scale not in (None, 'X2', 'dev'):
            raise ValueError(
                "`scale` must be None, 'X2' or 'dev', got '{}'".format(scale)
            )

        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.cov_type = cov_type
        self.scale = scale
        self.groups = groups

    # ------------------------------------------------------------------
    # sklearn-compatible helpers
    # ------------------------------------------------------------------
    def get_params(self, deep=True):
        return {
            'fit_intercept': self.fit_intercept,
            'max_iter': self.max_iter,
            'tol': self.tol,
            'cov_type': self.cov_type,
            'scale': self.scale,
            'groups': self.groups,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, X, y, sample_weight=None):
        """拟合

        Args:
            X (DataFrame|array-like): 特征（一般是 WOE 变换后的矩阵）
            y (array-like): 一维 0/1 target，或聚合 ``(Y1, Y2)`` target
            sample_weight (array-like): 频数权重，会乘进 ``Y1`` / ``Y2``

        Returns:
            BinomialGLM: self
        """
        frame, Xv, columns = _as_matrix(X)
        self._frame = frame
        self.feature_names_ = list(columns)

        total, bad = normalize_target(y)

        m = total.astype(np.float64)
        s = bad.astype(np.float64)

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            m = m * w
            s = s * w

        if len(m) != len(Xv):
            raise ValueError(
                '`X` has {} rows but target has {} rows'.format(len(Xv), len(m))
            )

        if self.groups is not None:
            groups = np.asarray(self.groups).reshape(-1)
            if len(groups) != len(Xv):
                raise ValueError(
                    '`groups` has {} rows but target has {} rows'.format(
                        len(groups), len(m)
                    )
                )
            self._group_codes_ = groups
        else:
            self._group_codes_ = None

        Xv = self._add_intercept(Xv)

        n, k = Xv.shape
        n_trials = float(m.sum())

        if n_trials <= 0:
            raise ValueError('sum of `Y1` (total) must be greater than 0')

        beta = np.zeros(k)
        if self.fit_intercept:
            # 用整体 badrate 初始化截距，比 0 收敛更快
            beta[0] = np.log(max(s.sum(), 0.5) / max(n_trials - s.sum(), 0.5))

        llf = -np.inf
        self.converged_ = False
        self.n_iter_ = 0

        for step in range(self.max_iter):
            eta = Xv @ beta
            p = _sigmoid(eta)
            prob = np.clip(p, _P_EPS, 1 - _P_EPS)

            W = m * prob * (1 - prob)
            hessian = Xv.T @ (Xv * W[:, None])
            gradient = Xv.T @ (s - m * prob)

            hessian = self._regularize(hessian)

            try:
                delta = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(hessian, gradient, rcond=None)[0]

            # step halving: 保证对数似然单调上升（处理完全分离数据时数值不稳）
            step_size = 1.0
            cur_llf = _loglikelihood(s, m, prob)
            for _ in range(30):
                candidate = beta + step_size * delta
                cand_llf = _loglikelihood(s, m, _sigmoid(Xv @ candidate))
                if np.isfinite(cand_llf) and cand_llf >= cur_llf - 1e-10:
                    break
                step_size *= 0.5

            beta_new = beta + step_size * delta
            self.n_iter_ = step + 1

            if not np.all(np.isfinite(beta_new)):
                break

            converged = np.max(np.abs(step_size * delta)) <= self.tol * (
                1 + np.max(np.abs(beta))
            )

            beta = beta_new
            llf = cand_llf

            if converged:
                self.converged_ = True
                break

        # keep the design matrix and trials for the covariance step
        self._Xv_fit = Xv
        self._m_fit = m
        self._s_fit = s

        # 最终一次的 W / H，用于协方差矩阵
        prob = np.clip(_sigmoid(Xv @ beta), _P_EPS, 1 - _P_EPS)
        W = m * prob * (1 - prob)
        hessian = Xv.T @ (Xv * W[:, None])

        cov = np.linalg.pinv(hessian)

        self.params_ = beta
        self.cov_params_ = self._covariance(hessian, prob)

        self.bse_ = np.sqrt(np.maximum(np.diag(self.cov_params_), 0))

        with np.errstate(divide='ignore', invalid='ignore'):
            zvalues = np.where(self.bse_ > 0, beta / self.bse_, np.nan)
        self.zvalues_ = zvalues
        self.pvalues_ = 2 * stats.norm.sf(np.abs(zvalues))
        self.tvalues_ = self.zvalues_

        llf = _loglikelihood(s, m, prob)

        self.llf_ = llf
        self.llf = llf
        self.aic_ = -2 * llf + 2 * k
        self.bic_ = -2 * llf + np.log(n_trials) * k
        self.df_model_ = k - (1 if self.fit_intercept else 0)
        self.df_resid_ = n_trials - k

        self.n_obs_ = n
        self.n_trials_ = n_trials
        self.target_is_aggregated_ = is_aggregated_target(y)

        # sklearn 风格的属性
        if self.fit_intercept:
            self.coef_ = np.atleast_2d(beta[1:])
            self.intercept_ = np.array([beta[0]])
        else:
            self.coef_ = np.atleast_2d(beta)
            self.intercept_ = np.array([0.0])

        self.classes_ = np.array([0, 1])

        return self

    # ------------------------------------------------------------------
    # covariance
    # ------------------------------------------------------------------
    def residuals_score(self):
        """each row's score residual ``u_i = Y2_i - Y1_i * p_i``

        这是 Kronmal / sandwich 估计里的 "meat" 所依赖的量。
        """
        prob = np.clip(
            _sigmoid(self._Xv_fit @ self.params_), _P_EPS, 1 - _P_EPS
        )
        return self._s_fit - self._m_fit * prob

    def _fitted_prob(self):
        return np.clip(
            _sigmoid(self._Xv_fit @ self.params_), _P_EPS, 1 - _P_EPS
        )

    def _pearson_chi2(self, prob):
        """Pearson chi-square, the classic over-dispersion diagnostic"""
        m = self._m_fit
        resid = self._s_fit - m * prob
        var = m * prob * (1 - prob)
        return float(np.sum(resid ** 2 / np.where(var > 0, var, np.inf)))

    def _deviance(self, prob):
        m = self._m_fit
        s = self._s_fit

        with np.errstate(divide='ignore', invalid='ignore'):
            term_bad = np.where(s > 0, s * np.log(s / (m * prob)), 0.0)
            term_good = np.where(
                m - s > 0, (m - s) * np.log((m - s) / (m * (1 - prob))), 0.0
            )

        return float(2 * np.sum(term_bad + term_good))

    def test_overdispersion(self):
        """过度离散检验

        二项模型要求 ``Var(Y2) = Y1 * p * (1-p)``。若数据存在额外变异
        （同一主体的重复观测、群内相关、错误的 aggregation 等），
        Pearson 卡方 / 自由度会明显大于 1。

        Returns:
            dict: ``pearson_chi2`` / ``deviance`` / ``df_resid`` /
                ``dispersion``（Pearson 卡方 / 自由度）/
                ``p_value``（卡方检验 p 值，越小越倾向过度离散）
        """
        prob = self._fitted_prob()

        chi2 = self._pearson_chi2(prob)
        dev = self._deviance(prob)
        df = max(self._Xv_fit.shape[0] - self._Xv_fit.shape[1], 1)

        return {
            'pearson_chi2': chi2,
            'deviance': dev,
            'df_resid': df,
            'dispersion': chi2 / df,
            'p_value': float(stats.chi2.sf(chi2, df)),
        }

    def _meat(self, cov, prob):
        """middle matrix ``B`` of the sandwich ``A^-1 B A^-1``"""
        X = self._Xv_fit
        m = self._m_fit
        u = self._s_fit - m * prob

        # Xu_i = u_i * x_i
        Xu = X * u[:, None]

        if self.cov_type == 'cluster':
            codes, _ = pd.factorize(self._group_codes_, sort=False)
            summed = np.zeros((codes.max() + 1, X.shape[1]), dtype=np.float64)
            np.add.at(summed, codes, Xu)
            return summed.T @ summed

        if self.cov_type == 'HC1':
            n, k = X.shape
            return Xu.T @ Xu * n / max(n - k, 1)

        if self.cov_type in ('HC2', 'HC3'):
            # leverage h_i = w_i * x_i' (X'WX)^-1 x_i
            W = m * prob * (1 - prob)
            h = np.clip(np.einsum('ij,jk,ik->i', X, cov, X) * W, 0, 1 - 1e-12)

            power = 0.5 if self.cov_type == 'HC2' else 1.0
            adj = u / (1 - h) ** power
            Xa = X * adj[:, None]
            return Xa.T @ Xa

        # HC0
        return Xu.T @ Xu

    def _scale_factor(self, prob):
        """extra dispersion correction"""
        if self.scale is None:
            return 1.0

        n = self._Xv_fit.shape[0]
        k = self._Xv_fit.shape[1]
        df = max(n - k, 1)

        if self.scale == 'X2':
            return self._pearson_chi2(prob) / df

        return self._deviance(prob) / df

    def _covariance(self, hessian, prob):
        """Fisher-information covariance, or the sandwich estimator"""
        cov = np.linalg.pinv(hessian)

        if self.cov_type == 'nonrobust':
            return cov * self._scale_factor(prob)

        # symmetric sandwich: A^-1 B A^-1
        meat = self._meat(cov, prob)
        robust = cov @ meat @ cov

        # symmetrise - guards against a tiny asymmetry from floating point
        robust = (robust + robust.T) / 2

        return robust * self._scale_factor(prob)

    def _add_intercept(self, Xv):
        if self.fit_intercept:
            return np.column_stack([np.ones(len(Xv)), Xv])
        return Xv

    @staticmethod
    def _regularize(hessian, eps=1e-10):
        """奇异 Hessian 的兜底"""
        if not np.all(np.isfinite(hessian)):
            return np.eye(hessian.shape[0])

        try:
            if np.linalg.cond(hessian) < 1 / np.finfo(float).eps:
                return hessian
        except np.linalg.LinAlgError:
            pass

        return hessian + np.eye(hessian.shape[0]) * eps

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    def _check_fitted(self, X):
        if not hasattr(self, 'params_'):
            raise RuntimeError('`BinomialGLM` is not fitted yet')

        _, Xv, columns = _as_matrix(X)

        if columns and self.feature_names_ and columns != self.feature_names_:
            # 允许 ndarray 预测，但列数必须一致
            pass

        if len(columns) != len(self.feature_names_):
            raise ValueError(
                '`X` has {} features, but model was fitted with {}'.format(
                    len(columns), len(self.feature_names_)
                )
            )

        return self._add_intercept(Xv)

    def decision_function(self, X):
        return self._check_fitted(X) @ self.params_

    def predict_proba(self, X):
        """预测概率

        Returns:
            2d array: 第 0 列为 P(0)，第 1 列为 P(1)
        """
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    @property
    def _index_names(self):
        names = list(self.feature_names_)
        if self.fit_intercept:
            names = ['intercept'] + names
        return names

    def conf_int(self, alpha=0.05):
        """Wald 置信区间"""
        crit = stats.norm.ppf(1 - alpha / 2)
        return np.column_stack([
            self.params_ - crit * self.bse_,
            self.params_ + crit * self.bse_,
        ])

    def summary(self, alpha=0.05):
        """统计推断表

        Returns:
            DataFrame: index 为变量名，列为 ``coef`` / ``std_err`` /
                ``z`` / ``p_value`` / 置信区间上下界
        """
        ci = self.conf_int(alpha)

        frame = pd.DataFrame(
            {
                'coef': self.params_,
                'std_err': self.bse_,
                'z': self.zvalues_,
                'p_value': self.pvalues_,
                '[{:.1f}%'.format((1 - alpha) * 100): ci[:, 0],
                '{:.1f}%]'.format((1 - alpha) * 100): ci[:, 1],
            },
            index=self._index_names,
        )

        frame.attrs['cov_type'] = self.cov_type
        frame.attrs['scale'] = self.scale

        return frame
