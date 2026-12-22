# -*- coding: utf-8 -*-
"""
门店「进店率」评分卡 —— 端到端示例
===================================

数据形态::

    store_id, day,
    <门店特征 ...>,
    passersby (过店人数), entrants (进店人数)

把你自己数据接进来的地方只有一处：把 `load_data()` 换成 `pd.read_csv(...)`，
然后对着 `build_target()` 改列名即可。

自带一份模拟数据，首次运行会落盘到同目录的 ``data/store_entry_demo.csv``
（700 门店 × 30 天 = 21,000 行），之后直接读它，保证结果可复现。
想换数据时看它的列结构照着准备即可；``python demo_store_entry_scorecard.py
--regen`` 可强制重新生成。

四个必须先想清楚的设计点
-------------------------

1. **门店 id 不能当特征**。
   它是标识符，不是解释变量。它唯一的正确用途是当 cluster 标签参与稳健标准误。

2. **bad 的语义要对**。
   toad 沿用信贷评分卡约定：`1` = bad，且
   ``Score = offset + factor * log(good_odds)`` —— **分数越高越好**。
   「进店」是好事，若直接令 ``Y2 = 进店人数``，整套语义会反过来，
   高分门店反而成了差店。这里构造::

       Y1 = 过店人数              # trials
       Y2 = 过店人数 - 进店人数   # 「未进店」才是 bad

   于是 **bad = 未进店，分数越高 = 进店率越高 = 门店越好**，
   badrate / IV / KS / AUC / WOE 方向的默认语义全部自然对齐。

3. **必然过度离散，必须用稳健标准误**。
   同一家门店多天的观测不是独立 Bernoulli：位置、招牌、店长给了它一个固定的
   「吸客水平」，实际方差远大于 ``Y1 * p * (1-p)``。
   普通 Fisher information 会把标准误压小十几倍，p 值全线虚高，
   把伪特征选进模型 —— 本脚本第 8 节会当场演示这个误判。

4. **评分锚点要重设**。
   默认 `base_odds=35 / base_score=750` 是信贷口径（坏人极少）。
   这里改成「平均门店 = 600 分，进店 odds 每翻一倍 +50 分」，读起来才有意义。

建模粒度怎么选
--------------
* 有**日变特征**（促销、天气、周末） -> 保留「门店 × 天」粒度，必须按门店 cluster。
* 只有**门店静态特征** -> 聚合到门店粒度更干净，此时一行一个群，cluster 退化成 HC0。
  本脚本第 11 节把两种粒度跑出来对比。
"""

import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import numpy as np
import pandas as pd

import toad
from toad.metrics import AUC                  # 未导出到顶层，需显式引入
from toad.selection import stepwise           # 未导出到顶层，需显式引入
from toad.utils import bin_by_splits


TARGET = ['Y1', 'Y2']           # 构造出来的 (trials, bad)
KEYS = ['store_id', 'day']      # 建模主体
FEATURES = [
    'city_level', 'biz_type', 'is_street', 'area_m2',
    'staff_cnt', 'window_width', 'promo_flag', 'noise_score',
]
#: 只有门店静态特征（不随天变化），第 11 节的门店粒度方案会用
STATIC_FEATURES = [f for f in FEATURES if f != 'promo_flag']


# ---------------------------------------------------------------------------
# 1. 造一份带「门店固定效应」的模拟数据
# ---------------------------------------------------------------------------
#: 默认缓存位置（与脚本同级的 data/ 目录）
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'data', 'store_entry_demo.csv')


def load_data(n_stores=700, n_days=30, seed=20261019,
              cache=DATA_PATH, regen=False):
    """取数据：优先读缓存 CSV，没有才造并落盘

    自带的模拟数据是固定 seed 的，结果完全可复现。之所以还要落盘一份 CSV：

    * 让你能直接打开看原始列结构（`store_id, day, <特征...>, passersby,
      entrants`），照着它准备自己的数据；
    * 换任何代码都不怕数据漂移，两边对得上号。

    Args:
        cache (str|None): 缓存路径；传 None 表示不落盘
        regen (bool): True 则忽略缓存重新生成

    换成你自己的数据::

        df = pd.read_csv('your.csv')     # 或 load_data(cache=None)
    """
    if cache and os.path.exists(cache) and not regen:
        df = pd.read_csv(cache)
        # 缓存的规模与当前请求不一致时重新生成
        if len(df) == n_stores * n_days \
                and df['store_id'].nunique() == n_stores:
            return df

    df = generate_data(n_stores, n_days, seed)

    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        df.to_csv(cache, index=False, encoding='utf-8-sig')

    return df


def generate_data(n_stores=700, n_days=30, seed=20261019):
    """beta-binomial：同一门店的天之间相关 -> 天然过度离散"""
    rng = np.random.default_rng(seed)
    n = n_stores * n_days

    store = pd.DataFrame({
        'store_id': np.arange(n_stores),
        'city_level': rng.choice([1, 2, 3, 4], n_stores, p=[.15, .3, .35, .2]),
        'biz_type': rng.choice(['mall', 'street', 'community', 'transport'],
                               n_stores, p=[.25, .35, .25, .15]),
        'is_street': rng.integers(0, 2, n_stores),
        'area_m2': np.round(rng.gamma(4, 18, n_stores) + 20, 1),
        'staff_cnt': rng.integers(2, 15, n_stores),
        'window_width': np.round(rng.normal(4.0, 1.2, n_stores).clip(1.0), 1),
        # 伪特征：每家店一个固定的随机值，与进店率无关。
        # 它的有效样本量只有「门店数」，但 naive 标准误会把它当成 n_rows，
        # 这正是稳健标准误要抓的东西。
        'noise_score': np.round(rng.normal(0, 1, n_stores), 3),
    })

    z = (
        -2.90                                              # 基线 ~18%
        - 0.35 * (store['city_level'] - 2.5)
        + 0.50 * store['is_street']
        + 0.40 * (store['biz_type'] == 'mall')
        - 0.35 * (store['biz_type'] == 'transport')
        + 0.004 * store['area_m2']
        + 0.040 * store['staff_cnt']
        + 0.100 * store['window_width']
    )
    store['p_base'] = 1 / (1 + np.exp(-z))

    sid = np.repeat(np.arange(n_stores), n_days)
    df = store.iloc[sid].reset_index(drop=True)
    df['day'] = np.tile(np.arange(n_days), n_stores)
    df['promo_flag'] = rng.integers(0, 2, n)               # 日变特征

    df['passersby'] = rng.poisson(
        np.exp(rng.normal(5.6, 0.5, n) + 0.4 * (df['city_level'] <= 2))
    ).clip(20)

    rho = 0.35                                             # 门店内相关强度
    p_store = np.clip(
        store['p_base'].values[sid] * np.exp(0.25 * df['promo_flag'].values),
        1e-4, 1 - 1e-4,
    )
    a = p_store * (1 - rho) / rho
    b = (1 - p_store) * (1 - rho) / rho

    df['entrants'] = np.minimum(
        df['passersby'].values,
        rng.binomial(df['passersby'].values, rng.beta(a, b)),
    )

    return df.drop(columns=['p_base'])


# ---------------------------------------------------------------------------
# 2. WOE 单调化
# ---------------------------------------------------------------------------
def _bin_woe(feature, total, bad, splits):
    """每个箱的 WOE（toad 口径 = ln(bad% / good%)）"""
    bins = bin_by_splits(feature, np.asarray(splits, dtype=np.float64))

    good = np.bincount(bins, weights=total - bad,
                       minlength=len(splits) + 1)
    bads = np.bincount(bins, weights=bad, minlength=len(splits) + 1)

    gp = np.maximum(good / good.sum(), 1e-12)
    bp = np.maximum(bads / bads.sum(), 1e-12)

    return np.log(bp / gp)


def make_monotone(feature, total, bad, splits):
    """贪心合并相邻箱，直到 WOE 单调

    业务评分卡几乎都要求 WOE 单调（否则「面积越大分越高但再大又变低」，
    没法向门店经理解释）。chi-merge 不保证这一点，这里是事后的兜底。
    """
    splits = list(np.asarray(splits, dtype=np.float64))

    while len(splits) > 1:
        woe = _bin_woe(feature, total, bad, splits)
        diffs = np.diff(woe)

        sign = 1 if (diffs > 0).sum() >= (diffs < 0).sum() else -1
        violated = np.nonzero(np.sign(diffs) == -sign)[0]

        if not len(violated):
            break

        # 合并第 i 与第 i+1 箱 == 丢掉第 i 个切点
        splits.pop(int(violated[0]))

    return np.array(splits, dtype=np.float64)


def mono_strength(feature, total, bad, splits):
    """单调性强度：[0,1]，1 = 完全单调"""
    woe = _bin_woe(feature, total, bad, splits)
    if len(woe) <= 2:
        return 1.0

    diffs = np.diff(woe)
    up = (diffs > 0).sum()

    return max(up, len(diffs) - up) / len(diffs)


# ---------------------------------------------------------------------------
# 3. 一次完整的建模流程
# ---------------------------------------------------------------------------
def line(title):
    print('\n' + '=' * 74)
    print(title)
    print('=' * 74)


def build_target(frame):
    """(过店, 进店) -> (Y1 = trials, Y2 = bad = 未进店)"""
    out = frame.copy()
    out['Y1'] = out['passersby']
    out['Y2'] = out['passersby'] - out['entrants']
    return out


def fit_pipeline(train, test, features, cov_type, groups=None, verbose=True):
    """完整跑一遍：chi 分箱 -> WOE 单调化 -> WOE -> stepwise -> ScoreCard

    Returns:
        dict: card / combiner / transer / features
    """
    y_train = train[TARGET].values
    total_t, bad_t = train['Y1'].values, train['Y2'].values

    combiner = toad.Combiner()
    combiner.fit(train[features], y_train, method='chi', n_bins=5)

    # ---- WOE 单调化 -------------------------------------------------------
    # `Combiner.export()` / `combiner[col]` 都是 `{col: splits}` 结构
    for col in features:
        raw = train[col].values
        splits = np.asarray(combiner[col])

        # 字符型（按 WOE 排过序的类别列表）/ 不足 2 个切点的跳过
        if not np.issubdtype(splits.dtype, np.number) or len(splits) < 2:
            continue

        before = mono_strength(raw, total_t, bad_t, splits)
        if before >= 1.0:
            continue

        combiner[col] = make_monotone(raw, total_t, bad_t, splits)
        if verbose:
            after = mono_strength(raw, total_t, bad_t, combiner[col])
            print('  {:<14} 单调性 {:.0%} -> {:.0%}  (箱数 {} -> {})'.format(
                col, before, after, len(splits) + 1, len(combiner[col]) + 1))

    bins = combiner.transform(train[features])
    transer = toad.WOETransformer()
    Xw = pd.DataFrame(
        transer.fit_transform(bins, y_train), columns=features
    )

    # ---- stepwise（聚合 target 下唯一能给出精确 p 值 / AIC 的写法）--------
    frame = Xw.assign(Y1=train['Y1'].values, Y2=train['Y2'].values)
    kept = [c for c in features if c in stepwise(
        frame, target=TARGET, estimator='glm', intercept=True,
        direction='both', criterion='aic', p_enter=0.01, p_remove=0.01,
    ).columns]

    if not kept:
        kept = features

    card = toad.ScoreCard(
        combiner=combiner, transer=transer, estimator='glm',
        cov_type=cov_type, groups=groups,
        pdo=50, rate=2, base_odds=BASE_ODDS, base_score=600,
    ).fit(Xw[kept], y_train)

    return {
        'card': card, 'combiner': combiner, 'transer': transer,
        'features': kept,
    }


def report(name, res, X, y):
    """打印 KS / AUC / dispersion"""
    card = res['card']
    proba = card.predict_proba(X[res['features']])[:, 1]

    ks = toad.KS(proba, y)
    auc = AUC(proba, y)
    od = card.test_overdispersion()

    print('{:<26} KS={:.4f}  AUC={:.4f}  dispersion={:.1f}'.format(
        name, ks, auc, od['dispersion']))

    return ks, auc, od


def main():
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 40)

    df = build_target(load_data())

    # ---- 评分锚点：让「平均门店」得分落在 base_score --------------------
    global BASE_ODDS
    entry_rate = df['entrants'].sum() / df['passersby'].sum()
    BASE_ODDS = entry_rate / (1 - entry_rate)      # good odds of the average

    line('1. 数据概览')
    print('行数 = {:,}   门店数 = {:,}   天数 = {}'.format(
        len(df), df['store_id'].nunique(), df['day'].nunique()))
    print('总过店人数   = {:,}'.format(int(df['passersby'].sum())))
    print('整体进店率   = {:.2%}'.format(entry_rate))
    print('整体未进店率 = {:.2%}   <- 这就是 badrate'.format(1 - entry_rate))
    print('\n评分锚点: 平均门店 = 600 分，进店 odds 每翻一倍 +50 分')

    assert (df['Y2'] >= 0).all() and (df['Y2'] <= df['Y1']).all()

    # ---- 过度离散的直观证据 ---------------------------------------------
    by_store = df.groupby('store_id').agg(n=('Y1', 'sum'), bad=('Y2', 'sum'))
    by_store['entry'] = 1 - by_store['bad'] / by_store['n']
    obs = by_store['entry'].var()
    binom = np.mean(by_store['entry'] * (1 - by_store['entry']) /
                    by_store['n'])
    print('\n门店间进店率的实际方差 = {:.6f}'.format(obs))
    print('纯二项抽样应有的方差   = {:.6f}'.format(binom))
    print('过度离散倍数           = {:.0f}x'.format(obs / binom))

    # ---- 按「门店」切分 train / test（不能按行随机切）-------------------
    rng = np.random.default_rng(42)
    ids = df['store_id'].unique()
    test_ids = set(rng.choice(ids, int(len(ids) * 0.3), replace=False))
    train = df[~df['store_id'].isin(test_ids)].reset_index(drop=True)
    test = df[df['store_id'].isin(test_ids)].reset_index(drop=True)
    print('\ntrain: {:,} 门店 / {:,} 行    test: {:,} 门店 / {:,} 行'.format(
        train['store_id'].nunique(), len(train),
        test['store_id'].nunique(), len(test)))

    # ---- EDA -------------------------------------------------------------
    line('2. 特征 IV（直接吃聚合目标，无需逐人次展开）')
    iv_frame = pd.DataFrame([
        {'feature': f, 'IV': toad.IV(train[f], train[TARGET].values)}
        for f in FEATURES
    ]).sort_values('IV', ascending=False)
    print(iv_frame.to_string(index=False))

    try:
        q = toad.quality(train[FEATURES + TARGET], target=TARGET)
        print('\n' + str(q))
    except Exception as e:                                   # pragma: no cover
        print('\n(toad.quality 受本环境控制台编码限制不可用: {})'.format(e))

    line('3. 建模粒度 A：门店 × 天（保留日变特征 promo_flag）')

    # ---- IV 粗筛：阈值压到 0.005 是故意的，把伪特征留给 stepwise -------
    selected, dropped = toad.select(
        train[FEATURES + TARGET], target=TARGET, empty=0.9, iv=0.005,
        corr=0.7, return_drop=True,
    )
    kept = [c for c in FEATURES
            if c not in list(dropped['iv'])
            and c not in list(dropped['empty'])
            and c not in list(dropped['corr'])]
    print('IV 筛选后候选: {}'.format(kept))
    print('（真实项目建议 iv=0.02；这里放开到 0.005 是为了保留伪特征 '
          'noise_score，看它在第 7 节怎样骗人）')

    line('4. chi 分箱 + WOE 单调化（numpy 版，聚合目标不展开）')
    res_cluster = fit_pipeline(train, test, kept,
                               cov_type='cluster',
                               groups=train['store_id'].values)
    features = res_cluster['features']
    print('\n最终入模特征: {}'.format(features))

    line('5. 过度离散诊断')
    card = res_cluster['card']
    od = card.test_overdispersion()
    print('Pearson 卡方 = {:.0f}   df = {}'.format(
        od['pearson_chi2'], od['df_resid']))
    print('dispersion   = {:.1f}   (完美二项 = 1，> 1.5 就该上稳健标准误)'.format(
        od['dispersion']))
    print('p 值         = {:.3g}'.format(od['p_value']))

    # ---- 常规 vs cluster 标准误 -----------------------------------------
    line('6. 常规标准误 vs cluster 稳健标准误')
    common = dict(combiner=res_cluster['combiner'],
                  transer=res_cluster['transer'], estimator='glm',
                  pdo=50, rate=2, base_odds=BASE_ODDS, base_score=600)
    Xw = res_cluster['transer'].transform(
        res_cluster['combiner'].transform(train[features])
    )
    naive = toad.ScoreCard(**common).fit(Xw, train[TARGET].values)

    print('\n系数完全一致（点估计不受协方差类型影响），最大差异 = {:.2e}'.format(
        np.abs(card.model.params_ - naive.model.params_).max()))

    compare = pd.DataFrame({
        'feature': ['intercept'] + features,
        'coef': card.model.params_,
        'bse_naive': naive.model.bse_,
        'bse_cluster': card.model.bse_,
        'p_naive': naive.model.pvalues_,
        'p_cluster': card.model.pvalues_,
    })
    compare['inflate'] = compare['bse_cluster'] / compare['bse_naive']
    compare['z_cluster'] = compare['coef'] / compare['bse_cluster']

    print('\n=== 常规标准误（骗人：把 21,000 行当独立样本）===')
    print(naive.summary().to_string())
    print('\n=== cluster 稳健标准误（诚实：只有 490 个独立门店）===')
    print(card.summary().to_string())
    print('\n标准误被放大的倍数:')
    print(compare[['feature', 'bse_naive', 'bse_cluster', 'inflate']]
          .to_string(index=False, float_format=lambda v: '{:.4g}'.format(v)))

    line('7. 结论：常规标准误会一路把特征判成显著')
    sig_naive = set(compare.loc[compare['p_naive'] < 0.05, 'feature'])
    sig_clust = set(compare.loc[compare['p_cluster'] < 0.05, 'feature'])
    print('  p < 0.05 的变量')
    print('    常规标准误  : {}'.format(sorted(sig_naive - {'intercept'})))
    print('    cluster     : {}'.format(sorted(sig_clust - {'intercept'})))
    slipped = sorted(sig_naive - sig_clust - {'intercept'})
    print('\n  被误判为显著的: {}'.format(slipped if slipped else '无'))
    if slipped:
        print('  -> {} 在真实数据里完全无害（是造数据时写的随机噪声），'.format(
            slipped[0]))
        print('     常规标准误给了它 p={:.2e}，cluster 修正后 p={:.3f}'.format(
            float(compare.set_index('feature').loc[slipped[0], 'p_naive']),
            float(compare.set_index('feature').loc[slipped[0], 'p_cluster'])))

    line('8. 用 cluster 的 p 值剔掉伪特征，重拟最终卡')
    # stepwise 内部用的是常规标准误，这一步必须自己做
    final = [f for f in features
             if float(compare.set_index('feature').loc[f, 'p_cluster']) < 0.05]
    print('剔除: {}'.format([f for f in features if f not in final]))
    print('最终: {}'.format(final))

    card = toad.ScoreCard(cov_type='cluster',
                          groups=train['store_id'].values, **common)
    card.fit(Xw[final], train[TARGET].values)
    features = final
    res_cluster = dict(card=card, combiner=res_cluster['combiner'],
                       transer=res_cluster['transer'], features=final)

    line('9. 评分卡产出')
    score_train = card.predict(train[features])
    print('训练集分数: mean={:.0f}  p5={:.0f}  p95={:.0f}'.format(
        score_train.mean(), np.percentile(score_train, 5),
        np.percentile(score_train, 95)))

    card_frame = card.export(to_frame=True)
    print('\n=== 评分卡明细（分数越高 = 进店率越高 = 门店越好）===')
    print(card_frame.to_string(index=False))

    print('\n=== 分数换算表 ===')
    demo = pd.DataFrame({'score': [400, 500, 600, 700, 800]})
    demo['pred_entry_rate'] = [
        1 - card.score_to_proba(s) for s in demo['score']
    ]
    demo['odds_of_entry'] = demo['pred_entry_rate'] / (
        1 - demo['pred_entry_rate'])
    print(demo.to_string(index=False, float_format=lambda v: '{:.4f}'.format(v)))

    line('10. 效果：KS / AUC（train vs test）')
    report('train', res_cluster, train, train[TARGET].values)
    report('test ', res_cluster, test, test[TARGET].values)

    line('11. 校准（test 集：预测进店率 vs 实际进店率）')
    cal = card.calibration_report(test[features], test[TARGET].values,
                                  n_bins=8)
    cal['pred_entry'] = 1 - cal['pred_proba']
    cal['actual_entry'] = 1 - cal['actual_badrate']
    print(cal[['bin', 'size', 'pred_entry', 'actual_entry', 'diff']]
          .to_string(index=False, float_format=lambda v: '{:.4f}'.format(v)))

    line('12. 建模粒度对比：门店 × 天  vs  门店聚合')
    agg = df.groupby(
        ['store_id'] + STATIC_FEATURES, as_index=False
    ).agg(Y1=('Y1', 'sum'), Y2=('Y2', 'sum'))
    agg_train = agg[~agg['store_id'].isin(test_ids)].reset_index(drop=True)
    agg_test = agg[agg['store_id'].isin(test_ids)].reset_index(drop=True)
    print('门店粒度: {:,} 行 -> {:,} 行（一家店一行）'.format(len(df), len(agg)))

    res_agg = fit_pipeline(agg_train, agg_test, STATIC_FEATURES,
                           cov_type='cluster',
                           groups=agg_train['store_id'].values,
                           verbose=False)
    report('门店 × 天 (train)', res_cluster, train, train[TARGET].values)
    report('门店 × 天 (test) ', res_cluster, test, test[TARGET].values)
    report('门店聚合 (train)', res_agg, agg_train, agg_train[TARGET].values)
    report('门店聚合 (test) ', res_agg, agg_test, agg_test[TARGET].values)
    print('\n注意: 聚合后一行一个群，cluster 等价于 HC0；')
    print('      代价是丢掉 promo_flag 这类日变特征、以及每天的样本波动信息。')

    line('13. 单店归因示例（这家店的分数主要由哪几个特征撑起来）')
    # 注：输出里的 `bias` 列填的其实是该特征所在箱的小分（toad 原生行为），
    # 要看相对基准的偏离需自己减去 `card.base_effect`
    print(card.get_reason(test[features].head(6), keep=2).to_string())
    print('\n各特征的中位小分（base_effect）:')
    print(card.base_effect.to_string())

    line('14. 落地：导出与复用')
    print('# card.export(to_json="card.json")   # 规则落盘')
    print('# new = toad.ScoreCard().load("card.json")')
    print('# new.predict(new_stores)            # 打分')
    print('# new.predict_proba(new_stores)[:, 1]  -> P(未进店)')
    print('# 1 - new.predict_proba(new_stores)[:, 1]  -> 预测进店率')

    line('完成')


if __name__ == '__main__':
    # --regen : 忽略 data/store_entry_demo.csv 缓存，重新造一份数据
    if '--regen' in sys.argv:
        print('重新生成数据 -> {}'.format(DATA_PATH))
        load_data(regen=True)
    main()
