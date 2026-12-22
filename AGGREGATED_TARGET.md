# Aggregated `(Y1, Y2)` Target Support · 聚合目标支持

> 本副本定制功能（2026-10-19 实现）。上游 PyPI 的 toad 0.1.7 只接受单列 0/1 target，本副本扩展为同时支持二维 `(Y1, Y2)` 聚合目标。

## 1. 什么是聚合目标

toad 原生约定：target 是一维 0/1 数组，`1` = 违约(bad)，`0` = 正常(good)。

很多实际场景里，数据已经按特征组合压缩过了：一行代表一组特征完全相同的样本，其中 `Y1` 个里有 `Y2` 个违约。这就是一个「二项观测」`Binomial(Y1, Y2)`：

| 形态 | 含义 | total | bad |
|---|---|---|---|
| 一维 0/1 | 每条样本一行 | `ones(n)` | `target` |
| 二维 `(Y1, Y2)` | 每组一行 | `Y1`（样本总数/exposure） | `Y2`（违约数） |

核心不变量：**把原始 0/1 数据按相同特征 group-by 成 `(Y1=count, Y2=sum(y))` 后，在聚合数据上算出的每个统计量，都与在原始数据上算出的逐位一致。** 自测脚本 `scripts/test_aggregated_target.py` 就是对这条不变量的 39 项断言。

## 2. 怎么用

所有主流 API 都直接接受两列 target，写法有两种：传列名 `['Y1', 'Y2']`，或传 `(n, 2)` 数组。

```python
import pandas as pd
import toad

agg = pd.DataFrame({
    'a': [0, 1, 2, 3],
    'b': [2, 5, 1, 8],
    'Y1': [100, 200, 150, 120],   # 样本总数
    'Y2': [5, 30, 9, 40],         # 违约数
})
target = ['Y1', 'Y2']

toad.quality(agg, target)                                          # IV / gini / entropy / auc / ks
toad.selection.select(agg, target=target, empty=0.5, iv=0.02)      # 变量筛选

c = toad.Combiner().fit(agg[['a', 'b']], target, method='chi', min_samples=0.05)
t = toad.WOETransformer().fit(c.transform(agg[['a', 'b']]), target)

toad.KS(score, agg[target].values)                                 # KS / AUC / KS_bucket / F1
toad.KS_bucket(score, agg[target].values, bucket=5)
```

支持的 API 清单：`quality` / `Combiner` / `WOETransformer` / `KS` / `AUC` / `KS_bucket` / `badrate_plot` / `bin_plot` / `select` / `stepwise` / `ScoreCard`。

### 约束

- `0 <= Y2 <= Y1`；允许非整数（加权样本/概率估计值），但「逐样本展开」路径要求整数。
- 不允许 NaN / inf；`Y2 > Y1` 或负值会直接 `ValueError`。
- `(n, 1)` 按一维 target 处理（pandas 常见的形态），不会误判成聚合目标。
- 分箱约束 `min_samples` / `n_bins` 按**样本总数** `sum(Y1)` 计，一维形态下等价于旧行为。

## 3. 底层工具 `toad.utils.target`

全链路把两种 target 形态统一成 `(total, bad)` 两个一维数组，下游统计量都基于它计算。

```python
from toad.utils import (
    is_aggregated_target, normalize_target, target_weights,
    target_badrate, expand_target, expand_full, expand_data,
)

is_aggregated_target(agg[target])       # True
total, bad = normalize_target(agg[target])  # 统一成 (total, bad)
target_badrate(agg[target])             # sum(Y2) / sum(Y1)

# 展开成 sklearn 可直接吃的 (X, y, sample_weight)
X_exp, y_exp, w = expand_data(X, agg[target].values, mode='auto')
# mode: 'auto'(默认) / 'repeat'逐样本 / 'weight'每拆两行 / 'none'
```

`mode='auto'`：样本量 ≤ `MAX_EXPAND_SAMPLES`（默认 200 万）时逐样本展开，否则降级为「每拆两行 + sample_weight」——点估计仍精确，但标准误偏乐观。

## 4. 严格推断：`toad.glm.BinomialGLM` 与 `ScoreCard(estimator='glm')`

逻辑回归默认走「逐样本展开」，点估计与真实 binomial GLM 的 MLE 一致，但拿不到精确的标准误 / p 值 / AIC。本副本内置了一个**零新依赖**的 IRLS/Fisher-scoring 二项 GLM，直接吃 `(Y1, Y2)`、不展开数据。

```python
card = toad.ScoreCard(
    combiner=c, transer=t,
    estimator='glm',          # 'auto'(默认) | 'glm' | 'lr'
    cov_type='HC0',           # nonrobust | HC0 | HC1 | HC2 | HC3 | cluster
).fit(X_w, target)

card.summary()                # 系数表：coef / bse / z / p / 置信区间
card.calibration_report(X, target, n_bins=10)   # 校准报告
card.test_overdispersion()    # 过度离散检验
```

- `estimator='auto'`（默认）：聚合 target 自动走 GLM，一维 target 仍走 LogisticRegression，旧行为不变。
- `estimator='glm'` 是聚合场景下**唯一**能拿到精确 p 值 / AIC 的写法。
- `selection.stepwise(..., estimator='glm')` 同理——伪特征筛选想在聚合场景下用可靠 p 值，必须指定它。
- `AIC/BIC` 样本量用 `sum(Y1)`（真实 trials 数），这是它与「展开 + sample_weight」的本质差别。
- 稳健协方差：`cov_type='HC0'~'HC3'` 处理异方差；`cov_type='cluster', groups=主体id` 处理同一主体多次观测的相关性。每行一个群时 cluster 恒等于 HC0。
- 校准铁律：有截距时 MLE 满足 **`sum(Y1 * p) == sum(Y2)`**（断言精度 1e-8），即加权预测坏率 == 实际坏率。注意只有全局恒等式与饱和模型（单特征分箱）成立，多变量模型的单个特征分箱不具备该性质。

## 5. 转化率类评分卡配方（进店率/转化率/响应率）

数据形如 `(主体id, X, 曝光量, 转化量)` 时：

1. **target 反着构造**：`Y1 = 曝光`，`Y2 = 曝光 - 转化`（把「未转化」当 bad）。因为 toad 的 `Score = offset + factor * log(good_odds)`，分数越高越好；只有把「未转化」设为 bad，才能做到「分数越高 = 转化率越高」且与 IV / KS / AUC / WOE 方向对齐。
2. **主体 id 不能当特征**，只当 cluster 标签：`ScoreCard(cov_type='cluster', groups=主体id)`。
3. **评分锚点重设**：`base_odds = 整体转化odds`、`base_score = 期望平均分`、`pdo=50`。自检：`card.score_to_proba(base_score) == 整体转化率`。
4. **必然过度离散**（同一主体多次观测不独立），用 `test_overdispersion()` 确认，标准误会显著放大。
5. `stepwise` 内部用常规 p 值，所以伪特征筛选要在 ScoreCard 上用 cluster p 值**再手动做一遍**。
6. χ² 分箱不保证 WOE 单调，落地前要做事后单项合并。
7. 建模粒度：有日变特征（促销/天气）保留「主体 × 天」+ cluster；只有静态特征就聚合到主体行。
8. train/test 必须**按主体 id 切**，不能按行随机切，否则群结构被破坏。

完整可运行示例见 `scripts/demo_store_entry_scorecard.py`，模拟数据在 `scripts/data/store_entry_demo.csv`。

## 6. 已知限制与注意事项

- **默认假设**：`(Y1, Y2)` 是按特征组合聚合的**独立二项观测**。若它其实是「同一主体多期重复观测」（如同一客户 12 个月违约 3 次），行内样本不独立，IV / 卡方 / LR 的标准误与 p 值会被高估。本实现只保证**点估计**正确，方差修正请用 `cov_type='cluster'` / `'HC0'`。
- **卡方分箱**用 numpy 版 `chi_merge_numpy` 实现，无需编译 Rust 扩展；无权重时列联表是精确整数，与 Rust 版逐位一致（200 组验证通过）。
- **sklearn 继承**：`ScoreCard` 的 `get_params` 反射 `__init__` 签名，新增参数（`estimator` / `cov_type` / `scale` / `groups`）都已存成同名实例属性，序列化/反序列化正常。
- 顶层导出：`stepwise` 用 `from toad.selection import stepwise`，`AUC` 用 `from toad.metrics import AUC`（`KS` 已在顶层）。

## 7. Correlated data 的方法论：GEE vs cluster-robust

当 `(Y1, Y2)` 其实是「同一主体多期重复观测」而非独立二项压缩时，行内样本相关，常规标准误会偏窄。一个自然的问题是：是不是该用 GEE（Generalized Estimating Equations，广义估计方程）？

### 7.1 关键等价：GEE(independence) ≡ GLM + cluster-robust SE

GEE 的估计方程为 `sum_i D_i' V_i^-1 (y_i - mu_i) = 0`，其中 `V_i = A_i^1/2 R_i(alpha) A_i^1/2`，`R_i` 是 working correlation。

把 `R_i` 设为 `I`（independence）时：

- 估计方程退化为 `sum_i X_i' (y_i - mu_i) = 0`，正是普通 logistic GLM 的 score equation → **点估计完全相同**；
- sandwich 方差的 bread 是 GLM 的 Fisher 信息逆，meat 变成 `sum_i X_i' (y_i - mu_i)(y_i - mu_i)' X_i` → **正是 cluster-robust 方差（CRVE）**。

结论：`cov_type='cluster'` 与「GEE + independence working correlation + 稳健标准误」是同一件事的两种说法。这也解释了为什么本实现只承诺「点估计正确」——GEE 在 independence 下同样不改变点估计，改的只是标准误。**因此只做方差修正时，不必引入 GEE。**

### 7.2 GEE 的真正价值与二项数据的坑

只有当 `R_i != I` 且能带来**效率提升**时，完整 GEE 才比 cluster-robust 更值得：

| 场景 | working correlation | 收益与代价 |
|---|---|---|
| 同一客户多期观测 | exchangeable / AR(1) | 利用群内相关，标准误更小、检验更有功效 |
| 群内不等相关 | unstructured | 最灵活，参数多 |

两点警告：

- **二项数据要格外小心**。Bernoulli 方差由均值决定，correlation 参数与均值耦合。Carey, Zeger & Diggle (1993) 指出：binary 响应下，非 independence / 非 exchangeable 的 working correlation（尤其 AR(1)）可能让 GEE 点估计**不再一致**。因此二项数据下 independence 和 exchangeable 最稳妥，AR(1) 慎用。
- **群数要够**。GEE 和 cluster-robust 的稳健标准误在群数少（约 <30~50）时都有向下偏差，都需要 small-sample correction。

即使 `R_i` 设错，只要均值模型正确，GEE 点估计仍一致（稳健 SE 兜底）——这是 GEE 相对 GLMM 最大的优势。

### 7.3 更本质的分叉：marginal (GEE) vs conditional (GLMM)

这比「用什么相关结构」更根本：

- **GEE / 边际模型**估计 population-averaged 效应：「这个特征对整体违约率的影响」。评分卡、人群风险排序、整体校准通常是这个。
- **GLMM / 随机效应**估计 subject-specific 效应：「同一个客户，特征变化时他自己的风险怎么变」。主体级动态推断、客户分层才是这个。

对 logistic，两者系数**不相等**（非线性 link 的 attenuation，条件效应绝对值更大），不是差一个常数。评分卡目标是给个体打分、做总体排序与校准——这是边际量，边际模型（GEE 或 GLM + cluster-robust）通常就对了。

### 7.4 对本实现的具体建议

1. 只想修正「重复观测导致的伪显著 + 标准误过窄」→ `cov_type='cluster'` 已够，等价于 GEE(independence)，无需新依赖。
2. 同一客户多期、相关结构明显、想要更高效率 → 可考虑 GEE(exchangeable)，但需额外依赖（statsmodels GEE 或自行实现），并接受二项数据下的谨慎点。
3. 群大小不等（不同客户观测次数不同）→ 这比「SE 修正」更影响结果：无论 GEE 还是普通 GLM，点估计都会按观测次数加权（观测多的客户权重大）。想让每个主体等权，需先按主体聚合，或用 GLMM。

**默认设计取舍**：保持 `BinomialGLM` + cluster-robust SE 作为默认——零新依赖、覆盖 GEE 最稳健的形式、契合评分卡的边际目标。完整 GEE 宜作为可选增强（independence + exchangeable + sandwich SE + small-sample correction），而非替换现有方案；AR(1) 对二项数据建议不碰。

## 8. 验证

```bash
python scripts/test_aggregated_target.py   # 聚合 vs 原始逐位一致（9 段 39 项断言）
python scripts/test_glm_calibration.py     # GLM 校准 / 恒等式
python scripts/test_chimerge_robust.py     # 卡方分箱稳健性

# 完整测试套件（Windows 中文路径需设 ASCII 临时目录）
$env:PYTHONIOENCODING='utf-8'; $env:TMP='D:\temp'; $env:TEMP='D:\temp'
python -m pytest toad/ -q                # 201 passed, 4 skipped
```
