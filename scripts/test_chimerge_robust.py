# -*- coding: utf-8 -*-
"""
Self-test for
  1. the **numpy ChiMerge** that replaces the Rust kernel, and
  2. the **robust covariance** (sandwich) estimators of `BinomialGLM`.

Why this file exists
--------------------
The Rust kernel `chi_merge_generic` takes `target: &[i32]` and has **no**
sample-weight argument, so an aggregated `(Y1, Y2)` target can only reach it
after being expanded back to per-sample rows. The numpy port in
`toad/merge.py` builds the same contingency table straight from counts, so
the aggregated case never materialises the expanded data.

Since the Rust extension cannot be compiled here (no MSVC linker available),
correctness is established against two independent oracles:

* **`rust_chi_merge`** - a literal, scalar-by-scalar transcription of the Rust
  source (`src/merge_generic.rs`), used as an oracle for the un-weighted path.
  The contingency table entries are exact integers there, so the numpy port
  must agree **bit for bit**.
* **Monte Carlo** - repeated sampling gives the empirical standard deviation
  of each coefficient, which is the ground truth a standard error claims to
  estimate. This is what proves the sandwich estimators actually work.

Run:  python scripts/test_chimerge_robust.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

import toad
from toad.glm import BinomialGLM
from toad.merge import chi_merge_numpy
from toad.utils import expand_full


FAILED = []


def check(name, a, b, tol=1e-6):
    """compare two values / arrays with a tolerance"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape:
        ok = False
    else:
        ok = np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)

    if ok:
        print('  [OK]   {:<58}'.format(name))
    else:
        print('  [FAIL] {:<58}'.format(name))
        print('         left  = {}'.format(a))
        print('         right = {}'.format(b))
        FAILED.append(name)

    return ok


def check_exact(name, a, b):
    """require bit-for-bit equality"""
    a = np.asarray(a)
    b = np.asarray(b)

    ok = a.shape == b.shape and bool(np.all(a == b))

    if ok:
        print('  [OK]   {:<58}'.format(name))
    else:
        print('  [FAIL] {:<58}'.format(name))
        print('         left  = {}'.format(a))
        print('         right = {}'.format(b))
        FAILED.append(name)

    return ok


def check_true(name, cond, detail=''):
    ok = bool(cond)
    if ok:
        print('  [OK]   {:<58}'.format(name))
    else:
        print('  [FAIL] {:<58} {}'.format(name, detail))
        FAILED.append(name)

    return ok


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


# ---------------------------------------------------------------------------
# oracle: a literal transcription of the Rust `chi_merge_generic`
# ---------------------------------------------------------------------------
def rust_chi_merge(feature, target, n_bins=None, min_samples=None,
                   min_threshold=None, nan=-1, balance=True,
                   constraint_mode='any'):
    """oracle port of `src/merge_generic.rs::chi_merge_generic`

    Deliberately written with plain Python scalars and triple loops so that it
    shares no code (and no floating point ordering assumptions) with the numpy
    implementation under test.

    Only supports the un-weighted `0/1` target, exactly like the Rust kernel.
    """
    EPS = sys.float_info.epsilon

    if n_bins is None and min_samples is None and min_threshold is None:
        n_bins = 10

    feature = [float(v) for v in feature]
    feature = [float(nan) if v != v else v for v in feature]   # NaN handling

    feature_unique = sorted(set(feature))
    target = [int(v) for v in target]
    target_unique = sorted(set(target))

    len_f = len(feature_unique)
    len_t = len(target_unique)

    grouped = [[0.0] * len_t for _ in range(len_f)]
    for fv, tv in zip(feature, target):
        r = feature_unique.index(fv)
        c = target_unique.index(tv)
        grouped[r][c] += 1.0

    if min_samples is not None:
        if min_samples < 1:
            min_samples_val = len(feature) * min_samples
        else:
            min_samples_val = min_samples
    else:
        min_samples_val = None

    while True:
        # ---- should_break ----
        if constraint_mode == 'any':
            stop = False
            if n_bins is not None and len(grouped) <= n_bins:
                stop = True
            if min_samples_val is not None:
                if min(sum(r) for r in grouped) > min_samples_val:
                    stop = True
            if stop:
                break
        else:
            has_hard = False
            satisfied = True
            if n_bins is not None:
                has_hard = True
                satisfied = satisfied and len(grouped) <= n_bins
            if min_samples_val is not None:
                has_hard = True
                satisfied = satisfied and min(sum(r) for r in grouped) >= min_samples_val
            if has_hard and satisfied:
                break

        l = len(grouped) - 1
        if l == 0:
            break

        chi_min = float('inf')
        chi_ix = []

        for i in range(l):
            couple = [grouped[i], grouped[i + 1]]
            total = 0.0
            for row in couple:
                for v in row:
                    total += v

            if total == 0.0:
                continue

            cols = [couple[0][k] + couple[1][k] for k in range(len_t)]
            rows = [sum(couple[0]), sum(couple[1])]

            chi = 0.0
            for j in range(2):
                for k in range(len_t):
                    e = rows[j] * cols[k] / total
                    if e != 0.0:
                        chi += (couple[j][k] - e) ** 2 / e

            if balance:
                chi *= total

            if abs(chi - chi_min) < EPS:
                chi_ix.append(i)
            elif chi < chi_min:
                chi_min = chi
                chi_ix = [i]

        if constraint_mode == 'any' and min_threshold is not None:
            if chi_min > min_threshold:
                break

        drop_ix = set(ix + 1 for ix in chi_ix)

        last_ix = chi_ix[0]
        retain_ix = chi_ix[0]
        current_retain_ix = chi_ix[0]

        for ix in chi_ix:
            if ix - last_ix > 1:
                current_retain_ix = ix

            for p in range(len_t):
                grouped[current_retain_ix][p] += grouped[ix + 1][p]

            last_ix = ix

        keep = [i for i in range(len(grouped)) if i not in drop_ix]
        grouped = [grouped[i] for i in keep]
        feature_unique = [feature_unique[i] for i in keep]

    if len(feature_unique) > 1:
        return feature_unique[1:]

    return []


# ---------------------------------------------------------------------------
# 1. numpy port vs the Rust oracle
# ---------------------------------------------------------------------------
def section_chi_vs_rust():
    section('1. numpy ChiMerge  vs  Rust oracle (bit-for-bit)')

    rng = np.random.default_rng(11)
    cases = 0

    for trial in range(40):
        n = int(rng.integers(200, 3000))
        kind = trial % 4

        if kind == 0:
            feature = rng.integers(0, 12, n)
        elif kind == 1:
            feature = np.round(rng.normal(0, 5, n), 3)
        elif kind == 2:
            feature = rng.integers(-50, 50, n).astype(np.float64)
        else:
            feature = rng.integers(0, 3, n)

        p = expit(0.8 * (np.asarray(feature, dtype=np.float64) / 10.0) - 0.3)
        target = (rng.random(n) < p).astype(np.int32)

        # constant targets exercise the single-column contingency path
        if trial % 10 == 3:
            target[:] = 1

        variants = [
            dict(n_bins=5),
            dict(n_bins=None, min_samples=0.05),
            dict(n_bins=None, min_samples=None, min_threshold=2.0),
            dict(n_bins=3, min_samples=None, balance=False),
            dict(n_bins=None, min_samples=None, min_threshold=None,
                 constraint_mode='all', n_bins_alias=None),
        ]

        for kw in variants:
            kw = dict(kw)
            kw.pop('n_bins_alias', None)

            # constraint_mode='all' demands a hard constraint
            if kw.get('constraint_mode') == 'all':
                kw['n_bins'] = 4

            got = chi_merge_numpy(feature, target, **kw)
            want = rust_chi_merge(
                np.asarray(feature).tolist(),
                np.asarray(target).tolist(),
                **kw
            )

            got_arr = np.asarray(got, dtype=np.float64)
            want_arr = np.asarray(want, dtype=np.float64)

            if got_arr.shape != want_arr.shape or not np.all(got_arr == want_arr):
                check_exact(
                    'trial {} n={} kw={}'.format(trial, n, kw),
                    want_arr, got_arr,
                )
            cases += 1

    print('  compared {} (dataset, parameter) combinations'.format(cases))
    check_true('all combinations agree bit-for-bit with the Rust oracle',
               len(FAILED) == 0)


# ---------------------------------------------------------------------------
# 2. aggregated target: no expansion needed
# ---------------------------------------------------------------------------
def section_aggregated():
    section('2. aggregated `(Y1, Y2)` bins without expanding the rows')

    rng = np.random.default_rng(23)
    n = 8000

    df = pd.DataFrame({
        'a': rng.integers(0, 12, n),
        'b': rng.integers(0, 6, n),
        'c': rng.integers(0, 4, n),
    })
    p = expit(
        0.35 * df['a'] / 12
        - 0.5 * df['b'] / 6
        + 0.2 * df['c'] / 4
        - 0.6
    )
    df['target'] = (rng.random(n) < p).astype(int)

    keys = ['a', 'b', 'c']
    agg = df.groupby(keys, as_index=False).agg(Y1=('target', 'size'),
                                               Y2=('target', 'sum'))
    print('  raw rows = {}, aggregated rows = {}'.format(n, len(agg)))

    for col in keys:
        for kw in (dict(n_bins=5), dict(n_bins=None, min_samples=0.05),
                   dict(n_bins=None, min_samples=None, min_threshold=3.0)):
            # (a) weighted straight from the aggregated table
            got = chi_merge_numpy(agg[col].values, agg[['Y1', 'Y2']].values, **kw)

            # (b) expand back to per-sample rows, then count un-weighted
            y_full, index = expand_full(agg[['Y1', 'Y2']].values)
            feature_full = agg[col].values[index]
            want = chi_merge_numpy(feature_full, y_full, **kw)

            check_exact(
                '{} {}'.format(col, kw),
                np.asarray(want, dtype=np.float64),
                np.asarray(got, dtype=np.float64),
            )

    # min_samples must be counted in samples (`sum(Y1)`), not in rows
    agg_ms = chi_merge_numpy(agg['a'].values, agg[['Y1', 'Y2']].values,
                             min_samples=0.05)
    y_full, index = expand_full(agg[['Y1', 'Y2']].values)
    full_ms = chi_merge_numpy(agg['a'].values[index], y_full, min_samples=0.05)
    check_exact('min_samples<1 uses sum(Y1) as the base',
                np.asarray(full_ms, dtype=np.float64),
                np.asarray(agg_ms, dtype=np.float64))

    # and through the public API
    combiner = toad.Combiner()
    combiner.fit(agg[keys], agg[['Y1', 'Y2']], method='chi', n_bins=5)
    exported = combiner.export()
    bins = exported.get('bins', exported) if isinstance(exported, dict) else exported
    check_true('Combiner(method="chi") works on the aggregated table',
               len(bins) > 0, str(bins)[:120])


# ---------------------------------------------------------------------------
# 3. performance: expansion avoided
# ---------------------------------------------------------------------------
def section_performance():
    section('3. performance - the aggregated path skips the expansion')

    rng = np.random.default_rng(31)
    rows = 30000

    agg = pd.DataFrame({
        'a': rng.integers(0, 20, rows),
        'b': rng.integers(0, 10, rows),
        'Y1': rng.integers(10, 50, rows),
    })
    agg['Y2'] = np.minimum(agg['Y1'], rng.poisson(agg['Y1'] * 0.3))

    print('  aggregated rows = {}, expanded samples = {}'.format(
        rows, int(agg['Y1'].sum())))

    t0 = time.perf_counter()
    y_full, index = expand_full(agg[['Y1', 'Y2']].values)
    feature_full = agg['a'].values[index]
    t_expand = time.perf_counter() - t0

    t0 = time.perf_counter()
    chi_merge_numpy(feature_full, y_full, n_bins=5)
    t_full = time.perf_counter() - t0

    t0 = time.perf_counter()
    agg_splits = chi_merge_numpy(agg['a'].values, agg[['Y1', 'Y2']].values,
                                 n_bins=5)
    t_agg = time.perf_counter() - t0

    full_splits = chi_merge_numpy(feature_full, y_full, n_bins=5)

    print('  expand      : {:.4f}s'.format(t_expand))
    print('  merge full  : {:.4f}s  ({} rows)'.format(t_full, len(feature_full)))
    print('  merge agg   : {:.4f}s  ({} rows)'.format(t_agg, rows))

    check_exact('same splits', np.asarray(full_splits, dtype=np.float64),
                np.asarray(agg_splits, dtype=np.float64))
    check_true('aggregated merge is faster than expand + merge',
               t_agg < t_expand + t_full,
               '{:.4f} vs {:.4f}'.format(t_agg, t_expand + t_full))


# ---------------------------------------------------------------------------
# 4. sandwich estimator - math
# ---------------------------------------------------------------------------
def section_sandwich_math():
    section('4. sandwich covariance - checked against a loop oracle')

    rng = np.random.default_rng(41)
    n = 3000

    X = pd.DataFrame({
        'a': rng.normal(0, 1, n),
        'b': rng.normal(0, 1, n) * 0.5,
    })
    total = rng.integers(1, 40, n).astype(np.float64)
    p = expit(0.6 * X['a'] - 0.4 * X['b'] - 0.2)
    bad = rng.binomial(total.astype(int), p).astype(np.float64)

    m_agg = BinomialGLM(cov_type='nonrobust').fit(X, np.column_stack([total, bad]))
    m_hc0 = BinomialGLM(cov_type='HC0').fit(X, np.column_stack([total, bad]))
    m_hc1 = BinomialGLM(cov_type='HC1').fit(X, np.column_stack([total, bad]))
    m_hc2 = BinomialGLM(cov_type='HC2').fit(X, np.column_stack([total, bad]))
    m_hc3 = BinomialGLM(cov_type='HC3').fit(X, np.column_stack([total, bad]))
    m_cl = BinomialGLM(cov_type='cluster', groups=np.arange(n)).fit(
        X, np.column_stack([total, bad]))

    # point estimates must not depend on the covariance type
    for m in (m_hc0, m_hc1, m_hc2, m_hc3, m_cl):
        check('params unchanged by cov_type', m.params_, m_agg.params_, tol=1e-10)

    # ---- HC0 oracle ----
    Xv = m_agg._Xv_fit
    u = m_agg.residuals_score()

    B_hc0 = np.zeros((Xv.shape[1], Xv.shape[1]))
    for i in range(len(u)):
        B_hc0 += (u[i] ** 2) * np.outer(Xv[i], Xv[i])

    cov_ref = m_agg.cov_params_ @ B_hc0 @ m_agg.cov_params_
    check('HC0 == loop oracle of X\'diag(u^2)X', m_hc0.cov_params_, cov_ref,
          tol=1e-8)

    # ---- HC1 == HC0 * n / (n - k) ----
    n_obs, k = Xv.shape
    check('HC1 == HC0 * n / (n - k)', m_hc1.cov_params_,
          m_hc0.cov_params_ * n_obs / (n_obs - k), tol=1e-10)

    # ---- one row per cluster collapses to HC0 ----
    check('cluster with one row per group == HC0', m_cl.cov_params_,
          m_hc0.cov_params_, tol=1e-10)

    # ---- HC2 / HC3 oracle ----
    prob = np.clip(expit(Xv @ m_agg.params_), 1e-12, 1 - 1e-12)
    W = m_agg._m_fit * prob * (1 - prob)
    h = np.array([W[i] * float(Xv[i] @ m_agg.cov_params_ @ Xv[i])
                  for i in range(len(W))])
    h = np.clip(h, 0, 1 - 1e-12)

    B_hc2 = np.zeros_like(B_hc0)
    B_hc3 = np.zeros_like(B_hc0)
    for i in range(len(u)):
        B_hc2 += (u[i] ** 2 / (1 - h[i])) * np.outer(Xv[i], Xv[i])
        B_hc3 += (u[i] ** 2 / (1 - h[i]) ** 2) * np.outer(Xv[i], Xv[i])

    cov = m_agg.cov_params_
    check('HC2 == loop oracle', m_hc2.cov_params_, cov @ B_hc2 @ cov, tol=1e-8)
    check('HC3 == loop oracle', m_hc3.cov_params_, cov @ B_hc3 @ cov, tol=1e-8)

    # ---- ordering: leverage corrections inflate the errors ----
    diag0 = np.diag(m_hc0.cov_params_)
    diag2 = np.diag(m_hc2.cov_params_)
    diag3 = np.diag(m_hc3.cov_params_)
    check_true('0 <= HC0 <= HC2 <= HC3 variances',
               np.all(diag0 >= -1e-12)
               and np.all(diag2 >= diag0 - 1e-12)
               and np.all(diag3 >= diag2 - 1e-12))

    # ---- symmetric ----
    for name, m in (('HC0', m_hc0), ('HC2', m_hc2), ('HC3', m_hc3),
                    ('cluster', m_cl)):
        check('{} covariance is symmetric'.format(name),
              m.cov_params_, m.cov_params_.T, tol=0)

    # ---- clustered multi-row groups ----
    groups = np.repeat(np.arange(n // 3), 3)
    m_grp = BinomialGLM(cov_type='cluster', groups=groups).fit(
        X, np.column_stack([total, bad]))

    codes, _ = pd.factorize(groups, sort=False)
    summed = np.zeros((codes.max() + 1, Xv.shape[1]))
    Xu = Xv * u[:, None]
    np.add.at(summed, codes, Xu)
    check('multi-row cluster == loop oracle', m_grp.cov_params_,
          cov @ (summed.T @ summed) @ cov, tol=1e-8)

    # ---- scale corrections ----
    m_x2 = BinomialGLM(cov_type='nonrobust', scale='X2').fit(
        X, np.column_stack([total, bad]))
    disp = m_agg.test_overdispersion()['dispersion']
    check('scale="X2" multiplies by dispersion', m_x2.cov_params_,
          m_agg.cov_params_ * disp, tol=1e-8)

    m_dev = BinomialGLM(cov_type='nonrobust', scale='dev').fit(
        X, np.column_stack([total, bad]))
    check('scale="dev" multiplies by deviance / df', m_dev.cov_params_,
          m_agg.cov_params_ * m_agg.test_overdispersion()['deviance']
          / m_agg.test_overdispersion()['df_resid'], tol=1e-8)

    # ---- parameter validation ----
    for bad_kw, label in (
        (dict(cov_type='nope'), 'unknown cov_type'),
        (dict(cov_type='cluster'), 'cluster without groups'),
        (dict(scale='nope'), 'unknown scale'),
    ):
        try:
            BinomialGLM(**bad_kw)
            check_true('{} is rejected'.format(label), False)
        except ValueError:
            check_true('{} is rejected'.format(label), True)


# ---------------------------------------------------------------------------
# 5. Monte Carlo - the ground truth for a standard error
# ---------------------------------------------------------------------------
def _monte_carlo(sampler, n, true_beta, reps, cov_types, seed):
    """empirical sd of the coefficients vs the mean reported std_err"""
    acc = {c: [] for c in cov_types}
    params = []

    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        X, m, s = sampler(rng, n, true_beta)

        fits = {}
        for c in cov_types:
            kw = {'groups': np.arange(n)} if c == 'cluster' else {}
            fits[c] = BinomialGLM(cov_type=c, **kw).fit(
                pd.DataFrame(X, columns=['x1', 'x2']),
                np.column_stack([m, s]),
            )

        params.append(fits[cov_types[0]].params_)
        for c in cov_types:
            acc[c].append(fits[c].bse_)

    params = np.array(params)
    empirical = params.std(axis=0, ddof=1)

    return empirical, {c: np.mean(np.array(acc[c]), axis=0) for c in cov_types}


def _bernoulli(rng, n, beta):
    X = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    p = expit(beta[0] + X @ beta[1:])
    return X, np.ones(n), rng.binomial(1, p).astype(float)


def _beta_binomial(rng, n, beta, rho=0.35):
    """over-dispersed: every row is a subject with correlated trials"""
    X = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    mu = expit(beta[0] + X @ beta[1:])
    m = rng.integers(10, 60, n).astype(float)

    conc = (1 - rho) / rho
    a = np.clip(mu * conc, 1e-6, None)
    b = np.clip((1 - mu) * conc, 1e-6, None)
    q = rng.beta(a, b)

    return X, m, rng.binomial(m.astype(int), q).astype(float)


def section_monte_carlo():
    section('5. Monte Carlo - standard errors vs the empirical sd')

    beta = np.array([-0.4, 0.8, -0.5])
    reps = 240

    print('\n  -- well-specified Bernoulli (no over-dispersion) --')
    emp, reported = _monte_carlo(
        _bernoulli, 3000, beta, reps,
        ['nonrobust', 'HC0', 'HC1'], seed=101,
    )
    for label, c in (('nonrobust', 'nonrobust'), ('HC0', 'HC0'), ('HC1', 'HC1')):
        err = np.abs(reported[c] - emp) / emp
        print('    {:<10} mean reported = {}'.format(
            label, np.round(reported[c], 5)))
        print('    {:<10} relative error  = {}'.format(label, np.round(err, 4)))

    print('    empirical sd             = {}'.format(np.round(emp, 5)))
    for c in ('nonrobust', 'HC0', 'HC1'):
        check_true('Bernoulli: {} within 20% of the empirical sd'.format(c),
                   np.all(np.abs(reported[c] - emp) / emp < 0.20),
                   str(np.round(np.abs(reported[c] - emp) / emp, 4)))

    print('\n  -- over-dispersed beta-binomial --')
    emp_o, reported_o = _monte_carlo(
        lambda rng, n, b: _beta_binomial(rng, n, b, rho=0.35),
        2500, beta, reps,
        ['nonrobust', 'HC0', 'HC1', 'cluster'], seed=211,
    )
    for c in ('nonrobust', 'HC0', 'HC1', 'cluster'):
        err = np.abs(reported_o[c] - emp_o) / emp_o
        print('    {:<10} mean reported = {}'.format(
            c, np.round(reported_o[c], 5)))
        print('    {:<10} relative error  = {}'.format(c, np.round(err, 4)))

    print('    empirical sd             = {}'.format(np.round(emp_o, 5)))

    err_naive = np.abs(reported_o['nonrobust'] - emp_o) / emp_o
    err_hc0 = np.abs(reported_o['HC0'] - emp_o) / emp_o

    check_true('over-dispersion: plain Fisher information UNDER-estimates',
               np.all(reported_o['nonrobust'] < emp_o),
               'reported {} vs empirical {}'.format(
                   np.round(reported_o['nonrobust'], 5),
                   np.round(emp_o, 5)))
    check_true('over-dispersion: HC0 is closer to truth than nonrobust',
               np.all(err_hc0 < err_naive))
    check_true('over-dispersion: HC0 within 25% of the empirical sd',
               np.all(err_hc0 < 0.25), str(np.round(err_hc0, 4)))
    check_true('over-dispersion: cluster == HC0 for one row per group',
               np.allclose(reported_o['cluster'], reported_o['HC0']))

    # the diagnostic must actually flag it
    rng = np.random.default_rng(999)
    X, m, s = _beta_binomial(rng, 2500, beta, rho=0.35)
    od = BinomialGLM().fit(
        pd.DataFrame(X, columns=['x1', 'x2']), np.column_stack([m, s])
    ).test_overdispersion()

    print('\n    over-dispersion test on the simulated data:')
    print('      pearson chi2 = {:.1f}, df = {}, dispersion = {:.3f}, '
          'p = {:.3g}'.format(
              od['pearson_chi2'], od['df_resid'], od['dispersion'],
              od['p_value']))

    check_true('dispersion is clearly above 1', od['dispersion'] > 1.5,
               'dispersion = {:.3f}'.format(od['dispersion']))
    check_true('the test rejects correctly specified truth',
               od['p_value'] < 1e-6)

    # and stays quiet on well-specified data
    rng = np.random.default_rng(1000)
    X, m, s = _bernoulli(rng, 3000, beta)
    od_ok = BinomialGLM().fit(
        pd.DataFrame(X, columns=['x1', 'x2']), np.column_stack([m, s])
    ).test_overdispersion()
    print('    same test on Bernoulli data: dispersion = {:.3f}, '
          'p = {:.3f}'.format(od_ok['dispersion'], od_ok['p_value']))
    check_true('dispersion stays near 1 for well-specified data',
               0.85 < od_ok['dispersion'] < 1.15,
               'dispersion = {:.3f}'.format(od_ok['dispersion']))


# ---------------------------------------------------------------------------
# 6. ScoreCard wiring
# ---------------------------------------------------------------------------
def section_scorecard():
    section('6. ScoreCard wiring for the robust covariance')

    rng = np.random.default_rng(59)
    n = 6000

    df = pd.DataFrame({
        'a': rng.integers(0, 10, n),
        'b': rng.integers(0, 5, n),
    })
    p = expit(0.3 * df['a'] / 10 - 0.4 * df['b'] / 5 - 0.5)
    df['target'] = (rng.random(n) < p).astype(int)

    keys = ['a', 'b']
    agg = df.groupby(keys, as_index=False).agg(Y1=('target', 'size'),
                                               Y2=('target', 'sum'))
    y_agg = agg[['Y1', 'Y2']]

    combiner = toad.Combiner().fit(agg[keys], y_agg, method='chi', n_bins=4)
    transer = toad.WOETransformer().fit(combiner.transform(agg[keys]), y_agg)
    Xw_agg = transer.transform(combiner.transform(agg[keys]))

    common = dict(combiner=combiner, transer=transer, estimator='glm')
    card = toad.ScoreCard(cov_type='HC0', **common).fit(Xw_agg, y_agg)
    naive = toad.ScoreCard(**common).fit(Xw_agg, y_agg)

    check('ScoreCard(cov_type=HC0) keeps the coefficients',
          card.model.params_, naive.model.params_, tol=1e-10)
    check_true('ScoreCard(cov_type=HC0) differs from the naive errors',
               bool(np.any(np.abs(card.model.bse_ - naive.model.bse_) > 1e-10)))

    summary = card.summary()
    check_true('summary() is produced', len(summary) == 3, str(len(summary)))
    check_true('summary carries cov_type',
               summary.attrs.get('cov_type') == 'HC0')

    od = card.test_overdispersion()
    check_true('test_overdispersion() is forwarded', 'dispersion' in od)

    # `scale='X2'` must inflate the errors by sqrt(dispersion)
    scaled = toad.ScoreCard(cov_type='nonrobust', scale='X2',
                            **common).fit(Xw_agg, y_agg)
    ratio = scaled.model.bse_ / naive.model.bse_
    check('scale="X2" scales bse by sqrt(dispersion)', ratio,
          np.full(len(ratio), np.sqrt(od['dispersion'])), tol=1e-8)

    # the LR path must reject it clearly
    lr_card = toad.ScoreCard(combiner=combiner, transer=transer,
                             estimator='lr').fit(Xw_agg, y_agg)
    try:
        lr_card.summary()
        check_true('summary() on the LR path raises AttributeError', False)
    except AttributeError:
        check_true('summary() on the LR path raises AttributeError', True)


def main():
    section_chi_vs_rust()
    section_aggregated()
    section_performance()
    section_sandwich_math()
    section_monte_carlo()
    section_scorecard()

    print('\n' + '=' * 78)
    if FAILED:
        print('FAILED ({}):'.format(len(FAILED)))
        for name in FAILED:
            print('  - {}'.format(name))
        sys.exit(1)

    print('ALL PASSED')


if __name__ == '__main__':
    main()
