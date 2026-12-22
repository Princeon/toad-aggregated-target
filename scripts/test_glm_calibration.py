# -*- coding: utf-8 -*-
"""
Self-test for the strict binomial GLM and for the calibration of
`ScoreCard.predict_proba` under an aggregated `(Y1, Y2)` target.

Two things are proven here
--------------------------
1. **Strictness of the GLM.** Fitting the binomial form `(Y1, Y2)` directly is
   mathematically identical to expanding it back to per-sample rows and fitting
   a Bernoulli model, so weights, standard errors, z-values, p-values, the
   log-likelihood and AIC/BIC must all match - this is asserted elementwise.
   The Fisher information `X' W X` is additionally cross-checked against a
   numeric Hessian of the log-likelihood.

2. **Calibration of the scorecard.** With an intercept in the model, the score
   equation of the intercept gives the identity
   `sum(Y1 * p) == sum(Y2)`. Every calibration assertion follows from it:
   exposure-weighted predicted bad rate equals the actual bad rate, the
   score -> probability round trip is lossless, and a single-feature
   (saturated) scorecard reproduces per-bin bad rates exactly.

Run:  python scripts/test_glm_calibration.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.special import expit

import toad
from toad.glm import BinomialGLM
from toad.selection import StatsModel, stepwise
from toad.utils import expand_full


FAILED = []


def check(name, a, b, tol=1e-6):
    """compare two values / arrays and print the result"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape:
        ok = False
    else:
        ok = np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)

    if ok:
        print('  [OK]   {:<52}'.format(name))
    else:
        print('  [FAIL] {:<52}'.format(name))
        print('         left  = {}'.format(a))
        print('         right = {}'.format(b))
        FAILED.append(name)

    return ok


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


def numeric_hessian(llf, beta, h=1e-4):
    """central-difference Hessian of `llf` at `beta`"""
    k = len(beta)
    H = np.zeros((k, k))

    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h
            ej[j] = h

            H[i, j] = (
                llf(beta + ei + ej)
                - llf(beta + ei - ej)
                - llf(beta - ei + ej)
                + llf(beta - ei - ej)
            ) / (4 * h * h)

    return H


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
def build_data(n=6000, seed=7):
    rng = np.random.default_rng(seed)

    X = pd.DataFrame({
        'a': rng.integers(0, 10, n),
        'b': rng.integers(0, 5, n),
        'd': rng.normal(size=n).round(1),
        'noise': rng.normal(size=n).round(1),
    })

    logit = 0.55 * X['a'] - 0.9 * (X['b'] == 3) - 0.3 * X['d'] - 1.2
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)

    return X, y


def aggregate(X, y):
    df = X.copy()
    df['_y'] = y

    g = df.groupby(['a', 'b', 'd', 'noise'], as_index=False, dropna=False).agg(
        Y1=('_y', 'size'),
        Y2=('_y', 'sum'),
    )

    return g[['a', 'b', 'd', 'noise']], g[['Y1', 'Y2']]


def unpenalized_lr(X, y):
    """fit a `sklearn` LR without any regularization term

    different sklearn versions switch it off differently, try them in order
    """
    from sklearn.linear_model import LogisticRegression
    import warnings

    candidates = [
        {'C': np.inf},
        {'penalty': None},
        {'penalty': 'none'},
        {'C': 1e10},
    ]

    for kw in candidates:
        try:
            lr = LogisticRegression(tol=1e-11, max_iter=5000, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                lr.fit(X, y)
            return lr
        except (TypeError, ValueError):
            continue

    raise RuntimeError('cannot build an unpenalized LogisticRegression')


def build_card(X, target, cols, **kw):
    """combiner + woe + scorecard"""
    combiner = toad.Combiner().fit(X[cols], target, method='dt', n_bins=5)
    transer = toad.WOETransformer().fit(combiner.transform(X[cols]), target)

    Xw = transer.transform(combiner.transform(X[cols])).replace([np.inf, -np.inf], 0.0)
    card = toad.ScoreCard(combiner=combiner, transer=transer, **kw).fit(Xw, target)

    return card, combiner, transer, Xw


def main():
    X, y = build_data()
    X_agg, y_agg = aggregate(X, y)

    raw = X.copy()
    raw['target'] = y

    agg = X_agg.copy()
    agg['Y1'] = y_agg['Y1'].values
    agg['Y2'] = y_agg['Y2'].values

    target_cols = ['a', 'b', 'd', 'noise']

    print('raw rows       : {:,}'.format(len(raw)))
    print('agg rows       : {:,}'.format(len(agg)))
    print('sum(Y1)        : {:,}'.format(int(agg['Y1'].sum())))
    print('overall badrate: {:.10f}'.format(float(agg['Y2'].sum() / agg['Y1'].sum())))

    Xw_raw = None
    Xw_agg = None

    # -----------------------------------------------------------------------
    section('1. binomial GLM == full-expanded Bernoulli GLM')
    # -----------------------------------------------------------------------
    Xw_pre = None

    combiner = toad.Combiner().fit(raw[target_cols], raw['target'], method='dt', n_bins=5)
    transer = toad.WOETransformer().fit(combiner.transform(raw[target_cols]), raw['target'])

    Xw_raw = transer.transform(combiner.transform(raw[target_cols])).replace([np.inf, -np.inf], 0.0)
    Xw_agg = transer.transform(combiner.transform(agg[target_cols])).replace([np.inf, -np.inf], 0.0)

    m_agg = BinomialGLM().fit(Xw_agg, agg[['Y1', 'Y2']].values)
    m_raw = BinomialGLM().fit(Xw_raw, raw['target'])

    check('params (including intercept)', m_agg.params_, m_raw.params_)
    check('std_err (bse_)', m_agg.bse_, m_raw.bse_)
    check('z values', m_agg.zvalues_, m_raw.zvalues_)
    check('p values', m_agg.pvalues_, m_raw.pvalues_)
    check('log-likelihood', [m_agg.llf], [m_raw.llf])
    check('AIC', [m_agg.aic_], [m_raw.aic_])
    check('BIC', [m_agg.bic_], [m_raw.bic_])

    check('converged', [float(m_agg.converged_)], [1.0])
    check('n_trials == sum(Y1)', [m_agg.n_trials_], [float(agg['Y1'].sum())])

    print('\n  summary of the aggregated fit:')
    print(m_agg.summary().to_string(float_format=lambda v: '{:.6f}'.format(v)))

    # -----------------------------------------------------------------------
    section('2. sanity of the inference')
    # -----------------------------------------------------------------------
    # a strong signal must be significant, a pure noise column must not be
    names = ['intercept'] + target_cols
    res = pd.Series(m_agg.pvalues_, index=names)

    print('  p-values:')
    for k, v in res.items():
        print('    {:<10} {:.4g}'.format(k, v))

    check('p_value(a) < 1e-10', [float(res['a'] < 1e-10)], [1.0])
    check('p_value(noise) > 0.01', [float(res['noise'] > 0.01)], [1.0])

    # no regularization -> the GLM must agree with an unpenalized sklearn LR
    lr_free = unpenalized_lr(Xw_raw, raw['target'])

    check('GLM coef == unpenalized sklearn LR coef', m_raw.params_[1:], lr_free.coef_[0], tol=1e-6)
    check('GLM intercept == sklearn LR intercept', [m_raw.params_[0]], lr_free.intercept_, tol=1e-6)

    # -----------------------------------------------------------------------
    section('3. Fisher information == numeric Hessian')
    # -----------------------------------------------------------------------
    s = agg['Y2'].values.astype(float)
    m = agg['Y1'].values.astype(float)
    Xv = np.column_stack([np.ones(len(Xw_agg)), Xw_agg.values.astype(float)])

    def llf_of(beta):
        p = np.clip(expit(np.clip(Xv @ beta, -30, 30)), 1e-12, 1 - 1e-12)
        return np.sum(s * np.log(p) + (m - s) * np.log1p(-p))

    H_num = numeric_hessian(llf_of, m_agg.params_, h=1e-4)
    fisher = np.linalg.inv(m_agg.cov_params_)

    check('Fisher info == -numeric Hessian of llf', fisher, -H_num, tol=1e-4)

    # expanding the rows must reproduce exactly the same information matrix
    _, index = expand_full(agg[['Y1', 'Y2']].values)
    y_full, _ = expand_full(agg[['Y1', 'Y2']].values)
    Xv_full = Xv[index]
    p_full = expit(Xv_full @ m_agg.params_)
    fisher_full = Xv_full.T @ (Xv_full * (p_full * (1 - p_full))[:, None])

    check('Fisher info == full-expanded info', fisher, fisher_full, tol=1e-8)

    # -----------------------------------------------------------------------
    section('4. ScoreCard predicts probabilities consistently')
    # -----------------------------------------------------------------------
    card_agg = toad.ScoreCard(
        combiner=combiner, transer=transer, estimator='glm',
    ).fit(Xw_agg, agg[['Y1', 'Y2']])

    check('ScoreCard(glm) is a BinomialGLM', [float(isinstance(card_agg.model, BinomialGLM))], [1.0])
    check('ScoreCard coef_ == GLM coef_', card_agg.coef_, m_agg.params_[1:])
    check('ScoreCard intercept_ == GLM intercept_', [card_agg.intercept_], [m_agg.params_[0]])

    proba = card_agg.predict_proba(agg[target_cols])[:, 1]

    # (a) predict_proba must be identical to the underlying GLM prediction
    check('predict_proba == model.predict_proba(X_woe)',
          proba, card_agg.model.predict_proba(Xw_agg)[:, 1])

    # (b) and identical to score -> probability conversion
    check('predict_proba == score_to_proba(predict)',
          proba, card_agg.score_to_proba(card_agg.predict(agg[target_cols])))

    # (c) round trip of the score mapping
    check('proba_to_score . score_to_proba == identity',
          card_agg.proba_to_score(card_agg.score_to_proba(card_agg.predict(agg[target_cols]))),
          card_agg.predict(agg[target_cols]))

    # -----------------------------------------------------------------------
    section('5. calibration under the aggregated target')
    # -----------------------------------------------------------------------
    Y1 = agg['Y1'].values.astype(float)
    Y2 = agg['Y2'].values.astype(float)

    # the score equation of the intercept, exact for a fitted GLM
    check('sum(Y1 * p) == sum(Y2)', [float(np.sum(Y1 * proba))], [float(np.sum(Y2))], tol=1e-8)

    pred_rate = np.sum(Y1 * proba) / Y1.sum()
    real_rate = Y2.sum() / Y1.sum()
    check('weighted predicted badrate == actual badrate', [pred_rate], [real_rate], tol=1e-8)

    # NOTE: only the *global* calibration is an identity of a multi-feature
    # logistic model; the calibration inside one single feature's bins is not
    # required to hold (that would need the model to be saturated in it),
    # the per-bin identity is asserted for a single-feature card in section 6.

    # every aggregated row must predict exactly what its raw rows predict
    raw_p = card_agg.predict_proba(raw[target_cols])[:, 1]
    key_df = raw[target_cols].copy()
    key_df['p'] = raw_p
    merged = agg[target_cols].merge(
        key_df.groupby(target_cols, as_index=False)['p'].first(),
        on=target_cols, how='left',
    )

    check('predict_proba: agg row == its raw rows', proba, merged['p'].values, tol=1e-10)

    report = card_agg.calibration_report(agg[target_cols], agg[['Y1', 'Y2']], n_bins=5)
    print('\n  calibration_report:')
    print(report.to_string(index=False, float_format=lambda v: '{:.6f}'.format(v)))

    check('calibration_report row count', [float(len(report))], [5.0])
    check('calibration_report max |diff| < 0.05', [float(report['diff'].abs().max() < 0.05)], [1.0])

    # -----------------------------------------------------------------------
    section('6. saturated single-feature scorecard reproduces per-bin badrate')
    # -----------------------------------------------------------------------
    single_cols = ['a']
    c1 = toad.Combiner().fit(agg[single_cols], agg[['Y1', 'Y2']], method='step', n_bins=5)
    t1 = toad.WOETransformer().fit(c1.transform(agg[single_cols]), agg[['Y1', 'Y2']])
    Xw1 = t1.transform(c1.transform(agg[single_cols])).replace([np.inf, -np.inf], 0.0)

    card1 = toad.ScoreCard(combiner=c1, transer=t1, estimator='glm').fit(Xw1, agg[['Y1', 'Y2']])
    p1 = card1.predict_proba(agg[single_cols])[:, 1]

    grp1 = pd.DataFrame({
        'bin': c1.transform(agg[single_cols])['a'].values,
        'Y1': Y1,
        'Y2': Y2,
        'p': p1,
    }).groupby('bin').agg(total=('Y1', 'sum'), bad=('Y2', 'sum'), p=('p', 'first'))
    grp1['actual'] = grp1['bad'] / grp1['total']

    print('\n  per-bin comparison:')
    print(grp1.to_string(float_format=lambda v: '{:.6f}'.format(v)))

    check('saturated scorecard: p_bin == badrate_bin', grp1['p'].values, grp1['actual'].values, tol=1e-8)

    # -----------------------------------------------------------------------
    section('7. stepwise with the strict GLM')
    # -----------------------------------------------------------------------
    sel_agg, drop_agg = stepwise(
        agg, ['Y1', 'Y2'], estimator='glm', criterion='aic', return_drop=True,
    )
    sel_raw, drop_raw = stepwise(
        raw, 'target', estimator='glm', criterion='aic', return_drop=True,
    )

    print('  selected (agg) : {}'.format(sorted(sel_agg.columns)))
    print('  selected (raw) : {}'.format(sorted(sel_raw.columns)))
    print('  dropped  (agg) : {}'.format(sorted(drop_agg)))

    check('stepwise(glm) drops the noise column', [float('noise' in drop_agg)], [1.0])
    check('stepwise keeps the strong column', [float('a' in sel_agg.columns)], [1.0])

    sel_agg_cols = sorted(set(sel_agg.columns) - {'Y1', 'Y2'})
    sel_raw_cols = sorted(set(sel_raw.columns) - {'target'})

    print('  features kept (agg) : {}'.format(sel_agg_cols))
    print('  features kept (raw) : {}'.format(sel_raw_cols))

    check('stepwise: agg and raw agree',
          [float(sel_agg_cols == sel_raw_cols)], [1.0])


    # AIC from the GLM must use `sum(Y1)` as the sample size, so comparing the
    # aggregated model with the expanded one gives the very same criterion
    sm_agg = StatsModel(estimator='glm', criterion='aic')
    sm_raw = StatsModel(estimator='glm', criterion='aic')

    r_agg = sm_agg.stats(Xw_agg, agg[['Y1', 'Y2']].values)
    r_raw = sm_raw.stats(Xw_raw, raw['target'])

    check('StatsModel criterion: agg == raw', [float(r_agg['criterion'])], [float(r_raw['criterion'])], tol=1e-6)
    check('StatsModel p_value: agg == raw', r_agg['p_value'].values, r_raw['p_value'].values, tol=1e-8)

    print('\n  StatsModel(glm) output on the aggregated target:')
    print(pd.DataFrame({
        'z_value': r_agg['t_value'],
        'p_value': r_agg['p_value'],
    }).to_string(float_format=lambda v: '{:.6g}'.format(v)))

    # -----------------------------------------------------------------------
    print('\n' + '=' * 78)
    if FAILED:
        print('FAILED ({}):'.format(len(FAILED)))
        for f in FAILED:
            print('  - {}'.format(f))
        raise SystemExit(1)

    print('ALL PASSED')


if __name__ == '__main__':
    main()
