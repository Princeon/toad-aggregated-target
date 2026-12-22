# store_entry_demo.csv 数据说明

门店「进店率」评分卡的示例数据，由
`scripts/demo_store_entry_scorecard.py::generate_data()` 生成
（`seed=20261019`，固定 seed，完全可复现）。

```
700 门店 × 30 天 = 21,000 行
```

## 列字典

| 列名 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `store_id` | int | 门店 id | **不能当特征**，只当 cluster 标签 |
| `day` | int | 第几天（0-29） | |
| `city_level` | int 1-4 | 城市等级 | 1 = 一线，4 = 四线 |
| `biz_type` | str | 业态 | `mall` / `street` / `community` / `transport` |
| `is_street` | 0/1 | 是否临街商铺 | |
| `area_m2` | float | 营业面积（㎡） | gamma 分布，均值约 92 |
| `staff_cnt` | int 2-14 | 店员数 | |
| `window_width` | float | 门头宽度（米） | 均值 4.0 |
| `noise_score` | float | **伪特征** | 每店一个固定的随机值，与进店率**无关**，用来演示稳健标准误的价值 |
| `promo_flag` | 0/1 | 当天是否做促销 | 唯一的**日变**特征 |
| `passersby` | int | **过店人数**（trials） | 泊松抽样，最少 20 |
| `entrants` | int | **进店人数**（success） | 0 ≤ entrants ≤ passersby |

## 数据是怎么造出来的

```
店均进店率 p_base  = sigmoid(-2.90
                             - 0.35 * (city_level - 2.5)
                             + 0.50 * is_street
                             + 0.40 * (biz_type == 'mall')
                             - 0.35 * (biz_type == 'transport')
                             + 0.004 * area_m2
                             + 0.040 * staff_cnt
                             + 0.100 * window_width)

当日真实概率       = p_base * exp(0.25 * promo_flag)
实际抽样概率       = Beta(p, (1-p)*(1-ρ)/ρ)     ρ = 0.35     <- 门店固定效应
entrants           = Binomial(passersby, 实际抽样概率)
```

第二步的 beta 扰动就是「过度离散」的来源：同一家店 30 天的观测共享一个
隐藏的"吸客水平"，不是独立 Bernoulli。实测方差比纯二项抽样大约 **750 倍**，
Pearson dispersion = **131**。

## 换成你自己的数据

```python
import pandas as pd
from demo_store_entry_scorecard import build_target, FEATURES

df = pd.read_csv('your.csv')          # 只要有过店/进店两列即可
df = build_target(df)                 # -> Y1 = 过店, Y2 = 过店 - 进店
```

`build_target()` 里改这两行的列名就行：

```python
out['Y1'] = out['passersby']          # trials
out['Y2'] = out['passersby'] - out['entrants']   # bad = 未进店
```

> **为什么 bad 是「未进店」而不是「进店」**：toad 沿用信贷评分卡约定，
> `1 = bad` 且 `Score = offset + factor * log(good_odds)` —— **分数越高越好**。
> 只有把「未进店」设为 bad，才能做到「分数越高 = 进店率越高」，
> 同时让 badrate / IV / KS / AUC / WOE 的符号默认对齐。

## 重新生成

```bash
cd d:/MyWork/Software/toad
$env:PYTHONPATH = "d:/MyWork/Software/toad"
python scripts/demo_store_entry_scorecard.py --regen
```
