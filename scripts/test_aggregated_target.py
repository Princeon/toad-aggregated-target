# -*- coding: utf-8 -*-
"""
Self-test for the aggregated `(Y1, Y2)` target support.

Core invariant
--------------
If the raw 0/1 data is grouped by identical feature combinations into
`(Y1 = count, Y2 = sum(y))` rows, every statistic computed on the aggregated
data must equal the one computed on the raw data.

Run:  python scripts/test_aggregated_target.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import toad
from toad.utils import is_aggregated_target, normalize_target


FAILED = []


def check(name, a, b, tol=1e-8):
    """compare two values / arrays and print the result"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape:
        ok = False
    else:
        ok = np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)

    if ok:
        print('  [OK]   {:<46}'.format(name))
    else:
        print('  [FAIL] {:<46}  raw={}  agg={}'.format(name, a, b))
        FAILED.append(name)

    return ok


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


# ---------------------------------------------------------------------------
# build the dataset
# ---------------------------------------------------------------------------
def build_data(n=4000, seed=42):
    rng = np.random.default_rng(seed)

    X = pd.DataFrame({
        'a': rng.integers(0, 10, n),
        'b': rng.integers(0, 5, n),
        'c': rng.choice(['x', 'y'], n),
        'd': rng.normal(size=n).round(1),
    })

    logit = 0.55 * X['a'] - 0.9 * (X['b'] == 3) + 0.4 * (X['c'] == 'y') - 0.3 * X['d'] - 1.2
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)

    return X, y


def aggregate(X, y):
    """group by identical feature combinations -> (Y1, Y2)"""
    df = X.copy()
    df['_y'] = y

    # round `d` so that the number of groups stays reasonable
    df['d'] = df['d'].round(1)

    g = df.groupby(['a', 'b', 'c', 'd'], as_index=False, dropna=False).agg(
        Y1=('_y', 'size'),
        Y2=('_y', 'sum'),
    )

    return g[['a', 'b', 'c', 'd']], g[['Y1', 'Y2']]


def main():
    X, y = build_data()
    X_agg, y_agg = aggregate(X, y)

    raw = X.copy()
    raw['target'] = y

    agg = X_agg.copy()
    agg['Y1'] = y_agg['Y1'].values
    agg['Y2'] = y_agg['Y2'].values

    print('raw shape      : {}'.format(raw.shape))
    print('agg shape      : {}'.format(agg.shape))
    print('raw badrate    : {:.10f}'.format(float(np.mean(y))))
    print('sum(Y1)        : {:,}'.format(int(agg['Y1'].sum())))
    print('sum(Y2)        : {:,}'.format(int(agg['Y2'].sum())))

    # -----------------------------------------------------------------------
    section('1. target normalization')
    # -----------------------------------------------------------------------
    total, bad = normalize_target(agg[['Y1', 'Y2']])
    check('total == Y1', total, agg['Y1'].values)
    check('bad == Y2', bad, agg['Y2'].values)

    total1, bad1 = normalize_target(y)
    check('1d target -> total is ones', total1, np.ones(len(y)))
    check('1d target -> bad is target', bad1, y)

    check('is_aggregated_target((Y1,Y2))', [float(is_aggregated_target(agg[['Y1', 'Y2']]))], [1.0])
    check('is_aggregated_target(0/1)', [float(is_aggregated_target(y))], [0.0])

    # -----------------------------------------------------------------------
    section('2. badrate')
    # -----------------------------------------------------------------------
    check('badrate', toad.stats.badrate(y), toad.stats.badrate(agg[['Y1', 'Y2']]))

    # -----------------------------------------------------------------------
    section('3. IV / WOE / feature_bin_stats')
    # -----------------------------------------------------------------------
    for col in ['a', 'b', 'c']:
        check('IV({})'.format(col), toad.IV(raw[col], raw['target']), toad.IV(agg[col], agg[['Y1', 'Y2']]))

    t_raw = toad.WOETransformer().fit(raw['a'], raw['target'])
    t_agg = toad.WOETransformer().fit(agg['a'], agg[['Y1', 'Y2']])
    check('WOETransformer(a) woe', t_raw.rules['a']['woe'], t_agg.rules['a']['woe'])

    s_raw = toad.stats.feature_bin_stats(raw, 'a', 'target')
    s_agg = toad.stats.feature_bin_stats(agg, 'a', ['Y1', 'Y2'])
    check('feature_bin_stats bad', s_raw['bad'].values, s_agg['bad'].values)
    check('feature_bin_stats total', s_raw['total'].values, s_agg['total'].values)
    check('feature_bin_stats woe', s_raw['woe'].values, s_agg['woe'].values)
    check('feature_bin_stats iv', s_raw['iv'].values, s_agg['iv'].values)

    # -----------------------------------------------------------------------
    section('4. gini / entropy')
    # -----------------------------------------------------------------------
    check('gini', toad.stats.gini(y), toad.stats.gini(agg[['Y1', 'Y2']]))
    check('gini_cond(a)', toad.stats.gini_cond(raw['a'], raw['target']), toad.stats.gini_cond(agg['a'], agg[['Y1', 'Y2']]))
    check('entropy', toad.stats.entropy(y), toad.stats.entropy(agg[['Y1', 'Y2']]))
    check('entropy_cond(a)', toad.stats.entropy_cond(raw['a'], raw['target']), toad.stats.entropy_cond(agg['a'], agg[['Y1', 'Y2']]))

    # -----------------------------------------------------------------------
    section('5. binning (Combiner / merge)')
    # -----------------------------------------------------------------------
    for col in ['b', 'd']:
        for method in ['dt', 'quantile', 'step']:
            c_raw = toad.Combiner().fit(raw[[col]], raw['target'], method=method, n_bins=5)
            c_agg = toad.Combiner().fit(agg[[col]], agg[['Y1', 'Y2']], method=method, n_bins=5)
            check('Combiner({}) splits [{}]'.format(col, method), c_raw.rules[col], c_agg.rules[col], tol=1e-6)

    # -----------------------------------------------------------------------
    section('6. metrics (KS / AUC / F1 / KS_bucket)')
    # -----------------------------------------------------------------------
    score = raw['a'].values.astype(float)
    score_agg = agg['a'].values.astype(float)

    check('KS', toad.KS(score, y), toad.KS(score_agg, agg[['Y1', 'Y2']].values))
    check('AUC', toad.metrics.AUC(score, y), toad.metrics.AUC(score_agg, agg[['Y1', 'Y2']].values))

    kb_raw = toad.KS_bucket(score, y, bucket=5)
    kb_agg = toad.KS_bucket(score_agg, agg[['Y1', 'Y2']].values, bucket=5)
    check('KS_bucket bads', kb_raw['bads'].values, kb_agg['bads'].values)
    check('KS_bucket goods', kb_raw['goods'].values, kb_agg['goods'].values)
    check('KS_bucket total', kb_raw['total'].values, kb_agg['total'].values)
    check('KS_bucket ks', kb_raw['ks'].values, kb_agg['ks'].values)

    # -----------------------------------------------------------------------
    section('7. quality()')
    # -----------------------------------------------------------------------
    q_raw = toad.quality(raw, 'target', cpu_cores=1, indicators=['iv', 'gini', 'entropy', 'auc', 'ks', 'unique']).sort_index()
    q_agg = toad.quality(agg, ['Y1', 'Y2'], cpu_cores=1, indicators=['iv', 'gini', 'entropy', 'auc', 'ks', 'unique']).sort_index()

    print(q_raw)
    print(q_agg)

    check('quality iv', q_raw['iv'].values, q_agg['iv'].values)
    check('quality gini', q_raw['gini'].values, q_agg['gini'].values)
    check('quality entropy', q_raw['entropy'].values, q_agg['entropy'].values)
    check('quality auc', q_raw['auc'].values, q_agg['auc'].values)
    check('quality ks', q_raw['ks'].values, q_agg['ks'].values)

    # -----------------------------------------------------------------------
    section('8. ScoreCard end-to-end')
    # -----------------------------------------------------------------------
    # fit the binning / WOE on the raw data to keep both runs comparable
    combiner = toad.Combiner().fit(raw[['a', 'b', 'd']], raw['target'], method='dt', n_bins=5)
    transer = toad.WOETransformer().fit(combiner.transform(raw[['a', 'b', 'd']]), raw['target'])

    Xw_raw = transer.transform(combiner.transform(raw[['a', 'b', 'd']])).replace([np.inf, -np.inf], 0.0)
    Xw_agg = transer.transform(combiner.transform(agg[['a', 'b', 'd']])).replace([np.inf, -np.inf], 0.0)

    # `estimator = 'lr'` keeps the historical `sklearn.LogisticRegression` path
    lr_kw = dict(combiner=combiner, transer=transer, estimator='lr', C=0.1)
    card_raw = toad.ScoreCard(**lr_kw).fit(Xw_raw, raw['target'])
    card_agg = toad.ScoreCard(**lr_kw).fit(Xw_agg, agg[['Y1', 'Y2']])

    check('ScoreCard(lr) coef_', card_raw.coef_, card_agg.coef_, tol=1e-6)
    check('ScoreCard(lr) intercept_', card_raw.intercept_, card_agg.intercept_, tol=1e-6)

    # the strict binomial GLM path must agree as well
    glm_kw = dict(combiner=combiner, transer=transer, estimator='glm')
    card_raw_glm = toad.ScoreCard(**glm_kw).fit(Xw_raw, raw['target'])
    card_agg_glm = toad.ScoreCard(**glm_kw).fit(Xw_agg, agg[['Y1', 'Y2']])

    check('ScoreCard(glm) coef_', card_raw_glm.coef_, card_agg_glm.coef_, tol=1e-6)
    check('ScoreCard(glm) intercept_', card_raw_glm.intercept_, card_agg_glm.intercept_, tol=1e-6)

    # weighted (2-row) representation must give the same point estimates
    card_w = toad.ScoreCard(combiner=combiner, transer=transer, C=0.1).fit(Xw_agg, agg[['Y1', 'Y2']])
    from toad.utils import expand_data
    _, y_w, w_w = expand_data(None, agg[['Y1', 'Y2']].values, mode='weight')
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=0.1).fit(expand_data(Xw_agg, agg[['Y1', 'Y2']].values, mode='weight')[0], y_w, sample_weight=w_w)
    check('weighted LR == repeated LR', card_agg.coef_, lr.coef_[0], tol=1e-6)

    # -----------------------------------------------------------------------
    section('9. validation')
    # -----------------------------------------------------------------------
    for bad_input, desc in [
        (np.array([[10, 11], [5, 3]]), 'Y2 > Y1'),
        (np.array([[10, -1], [5, 3]]), 'Y2 < 0'),
        (np.array([[-1, 1], [5, 3]]), 'Y1 < 0'),
        (np.array([[10, np.nan], [5, 3]]), 'NaN'),
    ]:
        try:
            normalize_target(bad_input)
            print('  [FAIL] {:<46} -> no exception raised'.format(desc))
            FAILED.append('validation: ' + desc)
        except ValueError as e:
            print('  [OK]   {:<46} -> {}'.format(desc, str(e)[:52]))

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
