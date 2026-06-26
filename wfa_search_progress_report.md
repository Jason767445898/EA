# WFA 优先搜索进展报告

## 当前状态

已经实现并验证了 WFA 优先参数搜索入口：

- 固定参数滚动 WFA 评估
- WFE / PSR / DSR / 参数稳定性四层门控
- 全局随机采样
- 基于种子配置的局部搜索
- CLI 入口：`--algo wfa`

## 已验证命令

基础测试：

```bash
PYTHONPATH=. python -m pytest tests/test_wfa_search.py tests/test_walk_forward.py::TestCLIValidateIntegration -v
```

结果：

```text
12 passed, 2 warnings
```

非 slow 全套测试此前已通过：

```text
247 passed, 7 deselected, 8 warnings
```

本轮新增验证：

```bash
PYTHONPATH=. python -m pytest tests/test_wfa_search.py tests/test_walk_forward.py::TestCLIValidateIntegration -v
```

结果：

```text
12 passed, 2 warnings
```

## 搜索结果摘要

### 1. Tier1 全局 Stage A 搜索

输出：

```text
output_wfa_stage_a_tier1_wide/wfa_candidates.csv
```

设置：

```text
tiers = 1
trials = 80
WFA = 5y train / 1y test / 1y step
WFE >= 0.20
PSR >= 0.90
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.20
positive window ratio >= 0.70
```

结果：

```text
严格 Stage A 无通过
若 worst window OOS Sharpe 放宽到 -0.30，可找到 2 个边缘候选
```

代表候选：

```text
atr.sl_multiplier = 2.7
atr.tp_multiplier = 2.0
psar.step = 0.05
psar.maximum = 0.1
risk.short_fixed_trail_points = 409

WFE = 0.2818
PSR = 0.9969
worst window OOS Sharpe = -0.2304
```

### 2. 围绕 Stage A 边缘候选的局部搜索

输出：

```text
output_wfa_stage_a_tier1_local/wfa_candidates.csv
```

设置：

```text
seed configs = output_wfa_stage_a_tier1_wide/live_candidates/candidate_02.yaml
             + output_wfa_stage_a_tier1_wide/live_candidates/candidate_08.yaml
radius = 2 ParamSpec steps
trials = 120
```

结果：

```text
Stage A 宽松门槛通过候选 = 12
严格复验通过候选 = 0
```

严格复验输出：

```text
output_wfa_strict_recheck_local_top8/wfa_candidates.csv
```

严格复验失败原因：

```text
WFE 约 0.23 - 0.30，未达到 0.60
DSR p-value 约 0.17 - 0.28，未达到 <= 0.05
```

### 3. 围绕高 WFE 区域的局部搜索

输出：

```text
output_wfa_stage_a_tier1_high_wfe_local/wfa_candidates.csv
```

设置：

```text
seed config = output_wfa_stage_a_tier1_wide/live_candidates/candidate_01.yaml
radius = 3 ParamSpec steps
trials = 100
```

结果：

```text
Stage A 宽松门槛通过候选 = 3
出现 WFE > 0.60 的候选，但 PSR 低、worst window OOS Sharpe 很差
```

代表高 WFE 候选：

```text
atr.sl_multiplier = 3.0
atr.tp_multiplier = 1.5
psar.step = 0.03
psar.maximum = 0.3
risk.short_fixed_trail_points = 50

WFE = 0.6446
PSR = 0.7960
worst window OOS Sharpe = -1.4462
```

代表 Stage A 宽松通过候选：

```text
atr.sl_multiplier = 3.0
atr.tp_multiplier = 1.5
psar.step = 0.03
psar.maximum = 0.3
risk.short_fixed_trail_points = 151

WFE = 0.2189
PSR = 0.9926
worst window OOS Sharpe = -0.1253
```

### 4. Stage B 局部搜索

输出：

```text
output_wfa_stage_b_tier1_local/wfa_candidates.csv
```

设置：

```text
seed configs = output_wfa_stage_a_tier1_high_wfe_local/live_candidates/candidate_01.yaml
             + output_wfa_stage_a_tier1_high_wfe_local/live_candidates/candidate_02.yaml
             + output_wfa_stage_a_tier1_high_wfe_local/live_candidates/candidate_03.yaml
radius = 2 ParamSpec steps
trials = 80
WFE >= 0.35
PSR >= 0.95
worst window OOS Sharpe >= -0.30
```

结果：

```text
Stage B 无通过
```

接近候选：

```text
atr.sl_multiplier = 2.8
atr.tp_multiplier = 1.5
psar.step = 0.02
psar.maximum = 0.5
risk.short_fixed_trail_points = 101

WFE = 0.4164
PSR = 0.9504
worst window OOS Sharpe = -1.9902
```

失败点：

```text
WFE 和 PSR 可以同时过线，但最差窗口 Sharpe 深度为负。
说明候选不是平滑稳健，而是部分窗口表现好、部分窗口崩。
```

## 当前判断

Tier1 已经找到两个方向：

1. **高 PSR / 较平滑窗口方向**
   - WFE 约 0.20 - 0.30
   - PSR 高
   - worst window Sharpe 接近 0 但略负
   - DSR 仍不过

2. **高 WFE 方向**
   - WFE 可超过 0.60
   - 但 PSR 低，worst window Sharpe 很差
   - 不适合直接实盘

目前还没有找到严格四层全通过参数。

## 下一步

已完成一次目标函数改进：

```text
降低 WFE 极端值奖励上限
增加 worst_window_oos_sharpe 奖励和惩罚
增加 positive_window_ratio 惩罚
增加 OOS Sharpe 窗口波动惩罚
```

改进后复跑高 WFE 区域：

```text
output_wfa_stage_a_tier1_high_wfe_local_v2/wfa_candidates.csv
```

结果：

```text
Stage A 宽松通过候选 = 2
高 WFE 但最差窗口崩溃的候选被排名压低
```

当前最平滑的 Stage A 候选：

```text
atr.sl_multiplier = 2.8
atr.tp_multiplier = 1.5
psar.step = 0.03
psar.maximum = 0.5
risk.short_fixed_trail_points = 151

WFE = 0.2020
PSR = 0.9923
DSR p-value = 0.6200
worst window OOS Sharpe = -0.1934
positive window ratio = 0.8571
```

严格复验：

```text
output_wfa_strict_recheck_v2_top2/wfa_candidates.csv
```

严格复验结果：

```text
四层全通过 = 0
WFE 约 0.20，仍低于 0.60
DSR p-value 约 0.19 - 0.20，仍高于 0.05
```

下一轮不应继续只搜 Tier1，而应：

```text
以当前平滑候选为 Tier1 锚点
加入 Tier2 参数局部搜索
重点调整 ATR/MACD 周期以修复 WFE 和 DSR
```

后续搜索方向：

```text
方向 A:
tp_multiplier = 1.5
psar.step = 0.03
short_fixed_trail_points = 125 - 175
atr.sl_multiplier = 2.6 - 3.0
psar.maximum = 0.4 - 0.5

方向 B:
tp_multiplier = 2.0
psar.step = 0.05
psar.maximum = 0.1
short_fixed_trail_points = 350 - 450
atr.sl_multiplier = 2.5 - 2.9
```

## 最新进展：Tier1 + Tier2 局部搜索

### 5. 围绕平滑 Tier1 锚点加入 Tier2

输出：

```text
output_wfa_stage_b_tier12_local/wfa_candidates.csv
```

设置：

```text
tiers = 1,2
trials = 120
seed configs = output_wfa_stage_a_tier1_high_wfe_local_v2/live_candidates/candidate_01.yaml
             + output_wfa_stage_a_tier1_high_wfe_local_v2/live_candidates/candidate_02.yaml
radius = 2 ParamSpec steps
WFA = 5y train / 1y test / 1y step
WFE >= 0.30
PSR >= 0.95
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.30
positive window ratio >= 0.70
```

结果汇总：

```text
总候选 = 120
四层全通过 = 0
WFA pass = 0
PSR pass = 26
DSR pass = 120  # 本阶段 DSR 门槛故意放宽到 1.0，用于保留样本
stability pass = 120  # 本阶段未开邻域扰动，稳定性为默认通过
```

指标分布：

```text
WFE: min 0.0000, median 0.2034, max 10.0000
PSR: min 0.0431, median 0.7347, max 0.9997
DSR p-value: min 0.3600, median 0.9848, max 0.9999
worst window OOS Sharpe: min -3.3873, median -1.2540, max -0.1283
positive window ratio: min 0.2857, median 0.5714, max 0.8571
```

前排候选特征：

```text
WFE 约 0.20 - 0.25
PSR 约 0.99
DSR p-value 约 0.45 - 0.60
worst window OOS Sharpe 约 -0.14 至 -0.20
positive window ratio = 0.8571
```

代表候选：

```text
atr.long_period = 50
atr.short_period = 14
atr.sl_multiplier = 3.0
atr.tp_multiplier = 2.0
macd.fast = 10
macd.signal = 7
macd.slow = 28
psar.maximum = 0.5
psar.step = 0.02
risk.short_fixed_trail_points = 151

WFE = 0.2494
PSR = 0.9979
DSR p-value = 0.4917
param_stability = 0.8583
worst window OOS Sharpe = -0.1406
positive window ratio = 0.8571
```

判断：

```text
加入 Tier2 后，前排候选的 PSR 仍然很好，窗口最差 Sharpe 也比高 WFE 方向平滑；
但 WFE 没有被有效提升，仍远低于严格门槛 0.60。
高 WFE 候选仍然伴随低 PSR 和深度负 worst window Sharpe，不是可用方向。
```

### 6. Tier1 + Tier2 前 8 名严格复验

输出：

```text
output_wfa_strict_recheck_tier12_top8_dsr120/wfa_candidates.csv
```

设置：

```text
tiers = 1,2
trials = 8
seed configs = output_wfa_stage_b_tier12_local/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 0
WFE >= 0.60
PSR >= 0.95
DSR p-value <= 0.05
DSR trials = 120
param_stability >= 0.60
max stability neighbors = 10
worst window OOS Sharpe >= 0.0
positive window ratio = 1.0
```

结果汇总：

```text
总候选 = 8
四层全通过 = 0
WFA pass = 0
PSR pass = 8
DSR pass = 0
stability pass = 8
```

严格复验指标：

```text
WFE: min 0.1970, median 0.2359, max 0.2494
PSR: min 0.9917, median 0.9977, max 0.9988
DSR p-value: min 0.4557, median 0.5084, max 0.5997
param_stability: min 0.8476, median 0.9188, max 0.9761
worst window OOS Sharpe: min -0.2020, median -0.1678, max -0.1406
positive window ratio: 0.8571
```

失败原因：

```text
1. WFE 明显不足：最高只有 0.2494，距离 0.60 很远。
2. DSR 不通过：DSR p-value 最低 0.4557，远高于 0.05。
3. WFA 窗口一致性不够：最差窗口 OOS Sharpe 仍为负，positive window ratio 只有 6/7。
4. 参数稳定性通过：邻域稳定性 0.8476 - 0.9761，说明失败不是单点脆弱导致，而是收益保持率和多重检验后显著性不足。
```

## 本轮代码修正

发现 `--algo wfa` 的 DSR 多重检验次数原先隐式使用 `--trials`：

```text
n_dsr_trials = max(args.trials, 2)
```

这会导致严格复验少量候选时低估 DSR 惩罚。已新增独立参数：

```text
--wfa-dsr-trials
```

当前默认：

```text
--wfa-dsr-trials 100
```

严格复验中显式使用：

```text
--wfa-dsr-trials 120
```

## 当前结论

截至本轮，仍没有找到能通过严格四层过滤的参数。

已经确认：

```text
高 PSR / 平滑方向：
  参数邻域稳定，但 WFE 只有约 0.20 - 0.25，DSR p-value 约 0.45 - 0.60。

高 WFE 方向：
  WFE 可高，但 PSR 低、最差窗口 Sharpe 深度为负，属于窗口集中收益，不适合实盘。
```

下一步优先级：

```text
1. 给 WFA 候选评估加并行化，否则更大规模搜索迭代太慢。
2. 在平滑 Tier1+Tier2 锚点周围加入 Tier3，但只做局部小半径搜索。
3. 重新设计评分函数，引入 median OOS Sharpe / worst-window return，进一步压制单窗口贡献。
4. 如果 Tier3 仍无法提高 WFE 和 DSR，应回到策略结构层面，而不是继续扩大参数空间。
```

## 最新进展：并行化与 Tier1 + Tier2 + Tier3 搜索

### 7. WFA 候选级并行化

已将 `run_wfa_candidate_search` 改为两阶段流程：

```text
先生成唯一候选参数列表
再按候选级别并行运行 WFA 固定参数评估
```

CLI 现在会把 `--jobs` 传入 WFA 搜索：

```text
PYTHONPATH=. python src/optimize_cli.py --algo wfa ... --jobs 4
```

新增测试：

```text
test_parallel_search_matches_sequential_results
```

验证顺序与并行搜索在相同随机种子下返回一致结果。

当前 WFA 相关测试：

```text
13 passed, 2 warnings
```

### 8. 围绕平滑锚点加入 Tier3

输出：

```text
output_wfa_stage_c_tier123_local/wfa_candidates.csv
```

设置：

```text
tiers = 1,2,3
trials = 160
jobs = 4
seed configs = output_wfa_stage_b_tier12_local/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
WFA = 5y train / 1y test / 1y step
WFE >= 0.30
PSR >= 0.95
DSR p-value <= 1.0
DSR trials = 160
param_stability >= 0.50
worst window OOS Sharpe >= -0.30
positive window ratio >= 0.70
```

结果汇总：

```text
总候选 = 160
四层全通过 = 0
WFA pass = 0
PSR pass = 86
DSR pass = 160  # 本阶段 DSR 门槛故意放宽到 1.0
stability pass = 160  # 本阶段未开邻域扰动，稳定性为默认通过
```

指标分布：

```text
WFE: min 0.0000, median 0.2053, max 1.2524
PSR: min 0.1455, median 0.9697, max 1.0000
DSR p-value: min 0.2999, median 0.6661, max 1.0000
worst window OOS Sharpe: min -2.7985, median -0.7972, max 0.1840
positive window ratio: min 0.2857, median 0.7143, max 1.0000
OOS Sharpe mean: min -0.6602, median 0.9975, max 1.5099
```

前排代表候选：

```text
atr.long_period = 45
atr.long_trail_multiplier = 1.9
atr.short_period = 13
atr.sl_multiplier = 2.9
atr.tp_multiplier = 1.5
macd.fast = 11
macd.signal = 9
macd.slow = 27
psar.maximum = 0.4
psar.step = 0.02
risk.buy_stop_offset_points = 15
risk.pending_order_expiry_bars = 4
risk.short_fixed_trail_points = 226

WFE = 0.2051
PSR = 0.9998
DSR p-value = 0.4265
worst window OOS Sharpe = 0.0958
positive window ratio = 1.0000
```

观察：

```text
Tier3 对窗口一致性有帮助：前排候选已经出现 worst window OOS Sharpe > 0
且 positive window ratio = 1.0。

但 Tier3 没有解决核心问题：WFE 仍集中在 0.20 - 0.28，
DSR p-value 仍明显高于 0.05。
```

高 WFE 候选复查：

```text
最高 WFE = 1.2524，但 PSR = 0.3251，worst window OOS Sharpe = -2.5173
WFE >= 0.35 且 PSR >= 0.95 的候选只有 2 个
这 2 个 worst window OOS Sharpe 分别约 -0.7520 和 -1.6694
```

结论：

```text
高 WFE 仍然来自不平滑窗口，不是可直接推进的实盘候选。
```

### 9. Tier1 + Tier2 + Tier3 前 8 名严格复验

输出：

```text
output_wfa_strict_recheck_tier123_top8_dsr160/wfa_candidates.csv
```

设置：

```text
tiers = 1,2,3
trials = 8
jobs = 4
seed configs = output_wfa_stage_c_tier123_local/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 0
WFE >= 0.60
PSR >= 0.95
DSR p-value <= 0.05
DSR trials = 160
param_stability >= 0.60
max stability neighbors = 10
worst window OOS Sharpe >= 0.0
positive window ratio = 1.0
```

结果汇总：

```text
总候选 = 8
四层全通过 = 0
WFA pass = 0
PSR pass = 8
DSR pass = 0
stability pass = 8
```

严格复验指标：

```text
WFE: min 0.1969, median 0.2556, max 0.2828
PSR: min 0.9967, median 0.9989, max 0.9998
DSR p-value: min 0.4265, median 0.5247, max 0.6108
param_stability: min 0.8147, median 0.8537, max 0.9894
worst window OOS Sharpe: min -0.2259, median 0.0272, max 0.1840
positive window ratio: min 0.8571, median 1.0000, max 1.0000
```

失败原因：

```text
1. WFE 仍然明显不足：最高只有 0.2828。
2. DSR 仍然明显不足：最低 p-value 0.4265。
3. 参数稳定性已经不是主要瓶颈：8 个候选全部 >= 0.8147。
4. Tier3 改善了最差窗口，但未改善收益保持率。
```

## 更新后的判断

当前最接近“稳健”的候选已经满足：

```text
PSR > 0.99
参数稳定性 > 0.80
worst window OOS Sharpe >= 0
positive window ratio = 1.0
```

但仍无法满足：

```text
WFE >= 0.60
DSR p-value <= 0.05
```

这说明继续在当前 PSAR/MACD/ATR 参数空间里局部微调，边际收益已经很低。

下一步不应只是继续扩大参数维度，而应二选一：

```text
路线 1：继续工程化搜索
  引入更强的评分函数：median OOS return、worst-window return、WFE floor。
  然后围绕当前 positive-ratio=1.0 的候选做小范围搜索。

路线 2：回到策略结构
  当前结构能做到“窗口不死”，但做不到“IS 到 OOS 收益保持率足够高”。
  应评估入场/出场结构是否导致 IS 过强、OOS 衰减，尤其是多空不对称 trailing。
```

## 最新进展：评分函数 v2

### 10. WFA composite 评分增强

为避免排名继续偏向“低 WFE 但 OOS Sharpe 高”的候选，已增强评分函数：

```text
新增 median_window_oos_return
新增 worst_window_oos_return 惩罚
新增 WFE floor penalty
保留 worst_window_oos_sharpe / positive_window_ratio / OOS Sharpe std 惩罚
```

CSV 输出新增字段：

```text
median_window_oos_return
```

对应测试已补充：

```text
test_save_wfa_search_results
```

完整非 slow 测试：

```text
248 passed, 7 deselected, 8 warnings
```

### 11. 使用评分 v2 重跑 Tier1 + Tier2 + Tier3 局部搜索

输出：

```text
output_wfa_stage_c_tier123_local_v2_score/wfa_candidates.csv
```

设置：

```text
tiers = 1,2,3
trials = 160
jobs = 4
seed configs = output_wfa_stage_b_tier12_local/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
WFA = 5y train / 1y test / 1y step
WFE >= 0.30
PSR >= 0.95
DSR p-value <= 1.0
DSR trials = 160
param_stability >= 0.50
worst window OOS Sharpe >= -0.30
positive window ratio >= 0.70
```

结果汇总：

```text
总候选 = 160
四层全通过 = 0
WFA pass = 0
PSR pass = 86
DSR pass = 160
stability pass = 160
```

指标分布：

```text
WFE: min 0.0000, median 0.2053, max 1.2524
PSR: min 0.1455, median 0.9697, max 1.0000
DSR p-value: min 0.2999, median 0.6661, max 1.0000
worst window OOS Sharpe: min -2.7985, median -0.7972, max 0.1840
worst window OOS return: min -22.7900, median -6.2240, max 0.9784
median window OOS return: min -8.2162, median 4.9255, max 18.8162
positive window ratio: min 0.2857, median 0.7143, max 1.0000
```

评分 v2 的效果：

```text
前排候选 WFE 从约 0.20 提高到约 0.25 - 0.28
前排候选 median OOS return 明显为正
部分前排候选 positive window ratio = 1.0
```

但仍未解决：

```text
最高 WFE 候选仍然 PSR 低、worst window OOS Sharpe 很差
WFE >= 0.35 且 PSR >= 0.95 的候选仍然只有少数，且 worst window OOS Sharpe 深度为负
DSR p-value 仍显著高于 0.05
```

### 12. 评分 v2 前 8 名严格复验

输出：

```text
output_wfa_strict_recheck_tier123_v2_top8_dsr160/wfa_candidates.csv
```

设置：

```text
tiers = 1,2,3
trials = 8
jobs = 4
radius = 0
WFE >= 0.60
PSR >= 0.95
DSR p-value <= 0.05
DSR trials = 160
param_stability >= 0.60
max stability neighbors = 10
worst window OOS Sharpe >= 0.0
positive window ratio = 1.0
```

结果汇总：

```text
总候选 = 8
四层全通过 = 0
WFA pass = 0
PSR pass = 8
DSR pass = 0
stability pass = 8
```

严格复验指标：

```text
WFE: min 0.2051, median 0.2556, max 0.2828
PSR: min 0.9967, median 0.9989, max 0.9998
DSR p-value: min 0.4265, median 0.5247, max 0.6108
param_stability: min 0.7728, median 0.8193, max 0.9874
worst window OOS Sharpe: min -0.2259, median 0.0270, max 0.0958
median window OOS return: min 4.0643, median 8.2209, max 10.2602
positive window ratio: min 0.8571, median 1.0000, max 1.0000
```

评分 v2 结论：

```text
评分 v2 能把排名推向更平滑、median return 更好的候选；
但严格门槛仍然失败在 WFE 和 DSR。

这说明当前参数搜索已经能找到“不死”的参数簇，
但无法把 IS 表现稳定迁移到 OOS 到 WFE >= 0.60 的程度。
```

## 最新进展：逐窗口与多空方向诊断

### 13. 新增 WFA 窗口明细输出

`--algo wfa` 现在除了输出聚合候选表：

```text
wfa_candidates.csv
```

还会输出逐窗口明细：

```text
wfa_windows.csv
```

新增字段包括：

```text
is_return_pct
oos_return_pct
is_sharpe
oos_sharpe
oos_long_trades
oos_short_trades
oos_long_pnl
oos_short_pnl
```

这用于定位 WFE 失败到底来自哪些 OOS 年份，以及来自多头还是空头。

对应测试：

```text
test_save_wfa_window_results
```

完整非 slow 测试：

```text
249 passed, 7 deselected, 8 warnings
```

### 14. 当前最优参数簇的窗口诊断

诊断输出：

```text
output_wfa_window_diagnostics_tier123_v2_top8/wfa_windows.csv
```

样本：

```text
候选 = output_wfa_strict_recheck_tier123_v2_top8_dsr160/live_candidates/candidate_01.yaml ... candidate_08.yaml
WFA = 5y train / 1y test / 1y step
OOS windows = 2015 - 2021
```

前 8 个候选按 OOS 年份平均：

```text
2015: avg OOS return = -0.13, avg OOS Sharpe = 0.05
2016: avg OOS return =  4.06, avg OOS Sharpe = 0.56
2017: avg OOS return = 22.48, avg OOS Sharpe = 2.51
2018: avg OOS return = 19.08, avg OOS Sharpe = 2.24
2019: avg OOS return =  5.94, avg OOS Sharpe = 0.74
2020: avg OOS return = 20.79, avg OOS Sharpe = 2.39
2021: avg OOS return =  2.76, avg OOS Sharpe = 0.40
```

结论：

```text
OOS 并不是整体失效，而是年份贡献高度不均衡。
2017 / 2018 / 2020 很强，2015 / 2021 很弱。
这会导致 DSR 不显著，也会压低 WFA 一致性。
```

### 15. 多空方向诊断

前 8 个候选聚合 OOS 方向 PnL：

```text
rank  avg_IS  avg_OOS  long_pnl   short_pnl
1     51.21   10.50    -4639.12   12271.79
2     42.56   10.88    -4667.49   12560.96
3     46.62   10.96    -5357.03   13335.69
4     55.65   11.67    -5159.34   13627.71
5     35.20    9.54    -5327.08   12281.42
6     45.64   11.32    -4246.23   12449.24
7     38.87   10.62    -4087.04   11774.82
8     36.10   10.21    -5208.22   12630.29
```

结论：

```text
当前最优参数簇的 OOS 收益主要由空单贡献。
多单在所有前 8 个候选里都是负贡献。
```

候选 1 的 OOS 年份也显示同样结构：

```text
2015: long_pnl = -1500.08, short_pnl = 1784.59
2016: long_pnl =  -676.61, short_pnl = 1231.31
2017: long_pnl =   214.76, short_pnl = 1923.42
2018: long_pnl =  -483.83, short_pnl = 2639.45
2019: long_pnl = -1382.80, short_pnl = 1464.01
2020: long_pnl =  -114.67, short_pnl = 1572.60
2021: long_pnl =  -695.89, short_pnl = 1656.41
```

结构性判断：

```text
当前参数搜索失败不是因为找不到盈利 OOS 交易，
而是因为多头模块持续拖累，且 OOS 收益年份分布不够均匀。

下一步最小结构实验应该验证：
1. short-only 是否提高 WFE / DSR / window consistency；
2. long-only 是否确实没有可用边际；
3. 如果 short-only 明显更稳，再把 long 模块作为独立策略重新设计，而不是继续和 short 混合优化。
```

## 最新进展：方向开关与 long/short-only 实验

### 16. 新增方向开关

为验证多空模块是否应继续混合优化，已新增配置项：

```yaml
risk:
  enable_long: true
  enable_short: true
```

默认值保持双向开启，因此不改变原策略行为。

新增实验配置：

```text
config/short_only.yaml
config/long_only.yaml
```

新增测试：

```text
test_direction_flags_enabled_by_default
test_can_disable_long_signals
test_can_disable_short_signals
```

完整非 slow 测试：

```text
252 passed, 7 deselected, 8 warnings
```

### 17. short-only 搜索结果

输出：

```text
output_wfa_short_only_tier123_local/wfa_candidates.csv
output_wfa_short_only_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/short_only.yaml
tiers = 1,2,3
trials = 120
jobs = 4
seed configs = output_wfa_strict_recheck_tier123_v2_top8_dsr160/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
```

结果：

```text
四层全通过 = 0
PSR pass = 0
WFA pass = 0
```

指标：

```text
WFE median = 0.3359, max = 10.0000
PSR median = 0.0418, max = 0.3275
DSR p-value median = 0.9999
OOS Sharpe mean median = -0.7766, max = -0.1908
worst window OOS Sharpe median = -2.5184, max = -1.4824
positive window ratio median = 0.2857, max = 0.4286
median window OOS return median = -5.0561
```

结论：

```text
short-only 不成立。
虽然部分候选 WFE 很高，但那是低质量比值结果；
OOS Sharpe 为负，PSR 很低，DSR 接近 1。
```

### 18. long-only 搜索结果

输出：

```text
output_wfa_long_only_tier123_local/wfa_candidates.csv
output_wfa_long_only_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/long_only.yaml
tiers = 1,2,3
trials = 120
jobs = 4
seed configs = output_wfa_strict_recheck_tier123_v2_top8_dsr160/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
```

结果：

```text
四层全通过 = 0
PSR pass = 0
WFA pass = 0
```

指标：

```text
WFE median = 0.1905, max = 0.2322
PSR median = 0.0170, max = 0.1750
DSR p-value median = 0.9998
OOS Sharpe mean median = -1.1044, max = -0.6513
worst window OOS Sharpe median = -2.8655, max = -1.7186
positive window ratio median = 0.2857, max = 0.4286
median window OOS return median = -8.6085
```

结论：

```text
long-only 也不成立。
多头模块单独没有可用 OOS 边际。
```

### 19. 方向实验总判断

三组对比：

```text
both_v2:
  PSR pass = 86 / 160
  median OOS Sharpe = 0.9975
  median PSR = 0.9697
  median WFE = 0.2053

short_only:
  PSR pass = 0 / 120
  median OOS Sharpe = -0.7766
  median PSR = 0.0418
  median WFE = 0.3359

long_only:
  PSR pass = 0 / 120
  median OOS Sharpe = -1.1044
  median PSR = 0.0170
  median WFE = 0.1905
```

结论：

```text
方向开关实验否定了简单的 short-only / long-only 修复。

双向组合反而是唯一能维持正 OOS Sharpe 和高 PSR 的形态，
说明多空模块之间存在仓位占用/信号过滤交互：
直接移除某一方向会释放另一方向的劣质交易，导致表现恶化。
```

下一步结构方向：

```text
不能简单禁用 long 或 short。
应研究“方向选择/仓位仲裁”而不是“方向删除”：
1. 当 long 与 short 信号竞争时，只允许历史窗口更稳的一侧执行；
2. 给 long 模块增加更严格的触发过滤，而不是完全删除；
3. 检查 pending long order 是否在弱年份占用机会或改变 short 交易路径；
4. 在 WFA 评分中加入方向贡献稳定性，惩罚某一方向长期负贡献。
```

## 最新进展：修复单仓位约束后的新基线

### 20. 发现并修复 pending long 覆盖 short position 问题

回测引擎原逻辑存在一个重要执行问题：

```text
已有 pending long Buy Stop 时，后续可以先开 short；
如果 pending long 随后触发，_open_pos 会覆盖当前 short position。
```

这违反了项目文档中的核心假设：

```text
一次仅持有一个仓位
```

已修复：

```text
1. pending long 只有在 position is None 时才允许成交；
2. 开 short 市价仓位时，取消已有 pending long；
3. 新增回归测试 test_pending_long_does_not_override_open_short。
```

完整非 slow 测试：

```text
253 passed, 7 deselected, 8 warnings
```

### 21. 修复后重跑双向 WFA

输出：

```text
output_wfa_position_fix_tier123_local/wfa_candidates.csv
output_wfa_position_fix_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/default.yaml
tiers = 1,2,3
trials = 160
jobs = 4
seed configs = output_wfa_strict_recheck_tier123_v2_top8_dsr160/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
```

修复前后对比：

```text
before_fix_both_v2:
  PSR pass = 86 / 160
  median OOS Sharpe = 0.9975
  median PSR = 0.9697
  median WFE = 0.2053

after_position_fix:
  PSR pass = 0 / 160
  median OOS Sharpe = -1.0395
  median PSR = 0.0227
  median WFE = 0.3142
```

修复后候选分布：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
DSR pass = 160  # 本阶段 DSR 门槛仍为 1.0

WFE median = 0.3142, max = 1.2569
PSR median = 0.0227, max = 0.1988
DSR p-value median = 0.9993
OOS Sharpe mean median = -1.0395, max = -0.5110
worst window OOS Sharpe median = -2.9541, max = -1.2454
positive window ratio median = 0.1429, max = 0.5714
median window OOS return median = -6.3947
```

结论：

```text
之前看起来较稳的 high-PSR 候选，很可能依赖了错误的 pending long 覆盖 short position 行为。
修复单仓位约束后，当前候选簇不再有正 OOS Sharpe，也没有 PSR 通过。

因此，旧的 output_wfa_stage_c_tier123_local_v2_score 和严格复验结果
不能再作为有效实盘候选证据，只能作为发现执行缺陷前的历史记录。
```

### 22. 当前真实状态

在修复后的执行模型下：

```text
没有任何候选通过 WFA / PSR / DSR / 参数稳定性四层过滤。
当前最接近区域也无法通过 PSR。
```

下一步应该重新从修复后的回测引擎出发搜索，而不是沿用旧候选：

```text
1. 先用修复后的执行模型重新做 Tier1 全局 WFA 搜索；
2. 找是否存在 PSR > 0.90 且 OOS Sharpe 不为负的新区域；
3. 如果 Stage A 都没有候选，应停止参数层面搜索，回到策略入场/退出结构。
```

## 最新进展：修复后 Tier1 全局 Stage A

### 23. 重新搜索 Tier1

输出：

```text
output_wfa_position_fix_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/default.yaml
tiers = 1
trials = 160
jobs = 4
WFA = 5y train / 1y test / 1y step
WFE >= 0.20
PSR >= 0.90
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.50
positive window ratio >= 0.60
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标分布：

```text
WFE median = 0.5327, max = 10.0000
PSR median = 0.0070, max = 0.1617
DSR p-value median = 0.9999
OOS Sharpe mean median = -1.2097, max = -0.3906
worst window OOS Sharpe median = -3.0197, max = -1.3888
positive window ratio median = 0.1429, max = 0.4286
median window OOS return median = -12.7290
```

OOS 年份平均：

```text
2015: avg return =  -0.23, avg Sharpe = -0.04
2016: avg return = -15.66, avg Sharpe = -1.46
2017: avg return = -20.06, avg Sharpe = -1.96
2018: avg return =  -4.46, avg Sharpe = -0.33
2019: avg return = -20.20, avg Sharpe = -1.79
2020: avg return = -19.33, avg Sharpe = -1.92
2021: avg return = -14.94, avg Sharpe = -1.33
```

结论：

```text
修复后的真实执行模型下，Tier1 全局 Stage A 找不到可生存区域。
即使放宽 WFE 和 worst-window 门槛，PSR 仍没有任何候选通过。

这说明问题已经不再是“参数搜索还不够”，而是当前入场/出场结构
在真实单仓位约束下没有稳定 OOS 边际。
```

### 24. 当前总判断

有效证据链：

```text
1. 旧候选的高 PSR 来自存在执行缺陷的回测路径；
2. 修复 pending long 覆盖 short 后，旧候选簇失效；
3. 修复后重新做 Tier1 全局 WFA，Stage A 仍无可行区域；
4. short-only / long-only 方向删除均失败；
5. 当前策略需要结构改造，而不是继续扩大参数搜索。
```

下一步应转入策略结构实验：

```text
1. 检查并重写多空信号仲裁规则；
2. 为 long entry 增加趋势/波动过滤；
3. 重新评估 short trailing 机制在真实单仓位下是否仍有边际；
4. 每个结构实验都必须从 Stage A WFA 开始，不再只做单段 OOS。
```

## 最新进展：多头 MACD 动量过滤实验

### 25. 新增可配置多头过滤

新增配置：

```yaml
macd:
  long_filter_enabled: false
  long_histogram_min: 0.0
```

默认关闭，不改变原策略行为。

实验配置：

```text
config/long_macd_filter.yaml
```

含义：

```text
多头信号只有在 MACD histogram > long_histogram_min 时才允许生成。
```

新增测试：

```text
test_long_macd_filter_disabled_by_default
test_long_signal_ignored_when_macd_histogram_below_threshold
test_long_signal_allowed_when_macd_histogram_above_threshold
```

完整非 slow 测试：

```text
256 passed, 7 deselected, 8 warnings
```

### 26. 修复后执行模型 + 多头 MACD 过滤的 Tier1 Stage A

输出：

```text
output_wfa_position_fix_long_macd_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_long_macd_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/long_macd_filter.yaml
tiers = 1
trials = 160
jobs = 4
WFA = 5y train / 1y test / 1y step
WFE >= 0.20
PSR >= 0.90
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.50
positive window ratio >= 0.60
```

与修复后基线对比：

```text
position_fix_base:
  PSR pass = 0 / 160
  median OOS Sharpe = -1.2097
  median PSR = 0.0070
  best PSR = 0.1617
  best OOS Sharpe = -0.3906

long_macd_filter:
  PSR pass = 0 / 160
  median OOS Sharpe = -0.9962
  median PSR = 0.0112
  best PSR = 0.4835
  best OOS Sharpe = -0.0179
```

结论：

```text
多头 MACD 过滤有方向性改善：
  best PSR 从 0.1617 提高到 0.4835；
  best OOS Sharpe 从 -0.3906 接近到 -0.0179；
  median OOS Sharpe 也有所改善。

但仍未达到 Stage A：
  PSR pass 仍为 0；
  best PSR 仍低于 0.90；
  worst window OOS Sharpe 仍深度为负；
  DSR p-value 仍接近 1。
```

### 27. 当前结构实验判断

有效结论：

```text
1. 修复单仓位约束后，旧参数候选失效；
2. 方向删除 short-only / long-only 均失败；
3. 多头 MACD 动量过滤有改善，但不足以形成可交易稳健区域；
4. 当前策略还需要更强的结构过滤或重写入场逻辑。
```

下一步建议：

```text
继续结构实验，但优先做可解释的过滤：
1. long 只在更强趋势条件下触发，例如 MACD histogram 连续为正或 close > long EMA；
2. short 也加入趋势/波动过滤，避免修复后释放大量劣质 short；
3. 增加 regime filter 后再从 Stage A WFA 开始验证。
```

## 最新进展：多头强动量/趋势过滤实验

### 28. 新增多头强过滤配置

在简单 MACD 多头过滤有弱改善但未过 Stage A 后，继续新增两个默认关闭的过滤参数：

```yaml
macd:
  long_histogram_min_bars: 1

trend:
  long_ema_filter_enabled: false
  long_ema_period: 200
```

含义：

```text
long_histogram_min_bars:
  多头信号要求最近 N 根 MACD histogram 都高于 long_histogram_min。

trend.long_ema_filter_enabled:
  多头信号要求 close > EMA(long_ema_period)。
```

默认行为保持不变：

```text
long_histogram_min_bars = 1
long_ema_filter_enabled = false
```

新增实验配置：

```text
config/long_macd_3bar_filter.yaml
config/long_strong_trend_filter.yaml
```

其中：

```text
long_macd_3bar_filter:
  MACD histogram 连续 3 根 > 0

long_strong_trend_filter:
  MACD histogram 连续 3 根 > 0
  且 close > EMA(200)
```

新增测试覆盖：

```text
test_long_signal_requires_consecutive_macd_histogram_bars
test_long_ema_filter_blocks_close_below_ema
test_long_ema_filter_allows_close_above_ema
```

完整非 slow 测试：

```text
261 passed, 7 deselected, 8 warnings
```

### 29. 修复后执行模型 + MACD 3 连续过滤 Tier1 Stage A

输出：

```text
output_wfa_position_fix_long_macd_3bar_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_long_macd_3bar_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/long_macd_3bar_filter.yaml
tiers = 1
trials = 160
jobs = 4
WFA = 5y train / 1y test / 1y step
WFE >= 0.20
PSR >= 0.90
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.50
positive window ratio >= 0.60
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.4129, max = 10.0000
PSR median = 0.0185, max = 0.4932
OOS Sharpe mean median = -0.9347, max = -0.0076
worst window OOS Sharpe median = -2.7120, max = -1.3104
positive window ratio max = 0.5714
```

与简单 MACD 过滤对比：

```text
simple long_macd_filter:
  best PSR = 0.4835
  best OOS Sharpe = -0.0179
  median OOS Sharpe = -0.9975

long_macd_3bar:
  best PSR = 0.4932
  best OOS Sharpe = -0.0076
  median OOS Sharpe = -0.9347
```

结论：

```text
MACD 连续 3 根过滤比简单 MACD 过滤略好，
但仍远低于 Stage A 的 PSR >= 0.90。
```

### 30. 修复后执行模型 + MACD 3 连续 + EMA200 Tier1 Stage A

输出：

```text
output_wfa_position_fix_long_strong_trend_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_long_strong_trend_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/long_strong_trend_filter.yaml
tiers = 1
trials = 160
jobs = 4
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.3573, max = 10.0000
PSR median = 0.0316, max = 0.3510
OOS Sharpe mean median = -0.8013, max = -0.1795
worst window OOS Sharpe median = -2.4820, max = -1.3923
positive window ratio max = 0.5714
```

结论：

```text
EMA200 趋势过滤改善了中位数 OOS Sharpe，
但压低了最佳 PSR 和最佳 OOS Sharpe。
这说明简单地提高多头趋势门槛不能形成可通过区域。
```

### 31. MACD 3 连续前 8 名 Tier1 + Tier2 + Tier3 局部扩展

输出：

```text
output_wfa_position_fix_long_macd_3bar_tier123_local/wfa_candidates.csv
output_wfa_position_fix_long_macd_3bar_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/long_macd_3bar_filter.yaml
tiers = 1,2,3
trials = 160
jobs = 4
seed configs = output_wfa_position_fix_long_macd_3bar_stage_a_tier1/live_candidates/candidate_01.yaml ... candidate_08.yaml
radius = 1 ParamSpec step
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.3280, max = 10.0000
PSR median = 0.0255, max = 0.4551
OOS Sharpe mean median = -0.7547, max = -0.0441
worst window OOS Sharpe median = -2.0717, max = -1.3254
positive window ratio max = 0.5714
```

结论：

```text
Tier2/Tier3 局部扩展改善了中位数 OOS Sharpe 和最差窗口中位数，
但没有产生 PSR 通过候选，最佳 PSR 反而低于 Tier1 的 MACD 3 连续过滤。

因此，“只加强多头 MACD/EMA 过滤”这条路径目前只能带来弱改善，
不足以把修复后的真实执行模型推进到 Stage A。
```

## 更新后的下一步判断

有效证据链已经覆盖：

```text
1. 修复单仓位约束后，原高 PSR 候选失效；
2. 修复后默认 Tier1 Stage A 无 PSR 通过；
3. long-only / short-only 都失败；
4. 简单 MACD 多头过滤有弱改善但无 Stage A 候选；
5. MACD 连续 3 根过滤略优于简单 MACD，但仍无 PSR 通过；
6. MACD 连续 3 根 + EMA200 没有继续改善最佳候选；
7. 围绕 MACD 3 连续前 8 名扩展 Tier2/Tier3 仍无 PSR 通过。
```

当前判断：

```text
参数搜索和简单多头过滤已经不足以解决问题。
下一轮结构实验应转向 short 模块的质量控制或方向仲裁，
而不是继续提高 long 的动量过滤门槛。
```

## 最新进展：short 质量过滤与双向 MACD 过滤

### 32. 新增 short MACD / EMA 过滤

为验证 short 模块质量控制是否优于继续加强 long，新增默认关闭的 short 过滤参数：

```yaml
macd:
  short_filter_enabled: false
  short_histogram_max: 0.0
  short_histogram_max_bars: 1

trend:
  short_ema_filter_enabled: false
  short_ema_period: 200
```

含义：

```text
short_filter_enabled:
  空头信号要求最近 N 根 MACD histogram 都低于 short_histogram_max。

short_ema_filter_enabled:
  空头信号要求 close < EMA(short_ema_period)。
```

新增实验配置：

```text
config/short_macd_3bar_filter.yaml
config/short_strong_trend_filter.yaml
config/both_macd_3bar_filter.yaml
config/both_macd_3bar_seed_psr84.yaml
config/both_macd_3bar_seed_psr62.yaml
```

新增测试覆盖：

```text
test_short_signal_ignored_when_macd_histogram_above_threshold
test_short_signal_allowed_when_macd_histogram_below_threshold
test_short_signal_requires_consecutive_macd_histogram_bars
test_short_ema_filter_blocks_close_above_ema
test_short_ema_filter_allows_close_below_ema
```

完整非 slow 测试：

```text
268 passed, 7 deselected, 8 warnings
```

新增配置加载验证：

```text
config/short_macd_3bar_filter.yaml ok
config/short_strong_trend_filter.yaml ok
config/both_macd_3bar_filter.yaml ok
config/both_macd_3bar_seed_psr84.yaml ok
config/both_macd_3bar_seed_psr62.yaml ok
```

### 33. short MACD 3 连续 Tier1 Stage A

输出：

```text
output_wfa_position_fix_short_macd_3bar_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_short_macd_3bar_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/short_macd_3bar_filter.yaml
tiers = 1
trials = 160
jobs = 4
WFA = 5y train / 1y test / 1y step
WFE >= 0.20
PSR >= 0.90
DSR p-value <= 1.0
param_stability >= 0.50
worst window OOS Sharpe >= -0.50
positive window ratio >= 0.60
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.3155, max = 5.4475
PSR median = 0.0013, max = 0.2814
OOS Sharpe mean median = -1.3354, max = -0.2044
worst window OOS Sharpe max = -1.3161
positive window ratio max = 0.4286
```

结论：

```text
short MACD 过滤单独无效。
虽然部分候选 WFE 较高，但 OOS Sharpe 仍为负，PSR 远低于 Stage A。
```

### 34. short MACD 3 连续 + EMA200 Tier1 Stage A

输出：

```text
output_wfa_position_fix_short_strong_trend_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_short_strong_trend_stage_a_tier1/wfa_windows.csv
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.3120, max = 0.6039
PSR median = 0.0007, max = 0.1644
OOS Sharpe mean median = -1.6004, max = -0.6380
worst window OOS Sharpe max = -2.2663
positive window ratio max = 0.4286
```

结论：

```text
short EMA200 趋势过滤明显变差，不是可继续推进方向。
```

### 35. long + short 双向 MACD 3 连续 Tier1 Stage A

输出：

```text
output_wfa_position_fix_both_macd_3bar_stage_a_tier1/wfa_candidates.csv
output_wfa_position_fix_both_macd_3bar_stage_a_tier1/wfa_windows.csv
```

设置：

```text
config = config/both_macd_3bar_filter.yaml
tiers = 1
trials = 160
jobs = 4
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 0
```

指标：

```text
WFE median = 0.2470, max = 4.3316
PSR max = 0.5371
OOS Sharpe mean median = -0.8123, max = 0.0433
worst window OOS Sharpe max = -0.8281
positive window ratio max = 0.7143
```

对比修复后默认 Tier1：

```text
position_fix_base:
  best PSR = 0.1617
  best OOS Sharpe = -0.3906
  positive window ratio max = 0.4286

both_macd_3bar:
  best PSR = 0.5371
  best OOS Sharpe = 0.0433
  positive window ratio max = 0.7143
```

结论：

```text
双向 MACD 过滤是修复后执行模型下目前最明确的改善方向。
它仍未达到 Stage A，但已经第一次把最佳 OOS Sharpe 拉到正数。
```

### 36. 双向 MACD 3 连续 Tier1 + Tier2 + Tier3 局部扩展

输出：

```text
output_wfa_position_fix_both_macd_3bar_tier123_local/wfa_candidates.csv
output_wfa_position_fix_both_macd_3bar_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/both_macd_3bar_filter.yaml
tiers = 1,2,3
trials = 180
jobs = 4
seed configs:
  config/both_macd_3bar_seed_psr84.yaml
  config/both_macd_3bar_seed_psr62.yaml
  output_wfa_position_fix_both_macd_3bar_stage_a_tier1/live_candidates/candidate_01.yaml ... candidate_04.yaml
radius = 1 ParamSpec step
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 1
DSR pass = 180  # 本阶段 DSR 门槛仍为 1.0
stability pass = 180
```

当前最强候选：

```text
atr.long_period = 45
atr.short_period = 14
atr.sl_multiplier = 2.6
atr.tp_multiplier = 2.0
atr.long_trail_multiplier = 2.0
macd.fast = 11
macd.slow = 25
macd.signal = 8
psar.step = 0.03
psar.maximum = 0.1
risk.buy_stop_offset_points = 25
risk.pending_order_expiry_bars = 6
risk.short_fixed_trail_points = 334
```

指标：

```text
WFE = 2.3869
PSR = 0.9391
DSR p-value = 0.9731
OOS Sharpe mean = 0.5497
worst window OOS Sharpe = -0.9534
positive window ratio = 0.8571
median window OOS return = 4.7655
```

逐窗口表现：

```text
2015: OOS return =  4.8422, Sharpe =  0.8310
2016: OOS return =  4.7655, Sharpe =  0.8162
2017: OOS return =  0.1977, Sharpe =  0.0789
2018: OOS return = -5.9223, Sharpe = -0.9534
2019: OOS return = 13.6225, Sharpe =  2.0358
2020: OOS return =  0.0051, Sharpe =  0.0413
2021: OOS return =  6.0421, Sharpe =  0.9982
```

结论：

```text
这是修复后真实执行模型下第一次出现 PSR > 0.90 的候选。
但它仍然无法通过严格四层过滤：
1. 2018 年窗口明显失败，worst window OOS Sharpe = -0.9534；
2. positive window ratio = 6/7，未达到严格 1.0；
3. PSR = 0.9391，低于严格 0.95；
4. DSR p-value = 0.9731，远高于 0.05。
```

### 37. 当前最强候选严格复验

输出：

```text
output_wfa_position_fix_both_macd_3bar_strict_candidate01/wfa_candidates.csv
output_wfa_position_fix_both_macd_3bar_strict_candidate01/wfa_windows.csv
```

严格门槛：

```text
WFE >= 0.60
PSR >= 0.95
DSR p-value <= 0.05
param_stability >= 0.60
worst window OOS Sharpe >= 0.0
positive window ratio = 1.0
max stability neighbors = 10
```

复验结果：

```text
四层全通过 = 0
WFE = 2.3869
PSR = 0.9391
DSR p-value = 0.9731
param_stability = 0.7360
OOS Sharpe mean = 0.5497
```

严格复验判断：

```text
通过：
  WFE
  参数稳定性
  OOS Sharpe mean

失败：
  PSR 略低于 0.95
  DSR p-value 远高于 0.05
  worst window OOS Sharpe 仍为负
  positive window ratio 未达到 1.0
```

## 当前最重要判断

有效搜索方向已经从“没有任何 PSR 候选”推进到：

```text
修复后真实执行模型 + 双向 MACD 过滤 + Tier123 局部搜索
→ PSR = 0.9391
→ WFE = 2.3869
→ OOS Sharpe mean = 0.5497
→ 参数稳定性 = 0.7360
```

但目标仍未完成，因为：

```text
DSR p-value = 0.9731
2018 年 OOS 窗口失败
positive window ratio 只有 6/7
```

下一步优先级：

```text
1. 将 MACD filter 阈值和连续根数纳入 WFA 搜索空间，而不是固定为 0 和 3；
2. 针对 2018 失败窗口增加可解释的 regime/volatility filter；
3. 继续围绕当前候选做局部搜索，但评分函数必须更强惩罚 worst-window Sharpe。
```

## 最新进展：MACD 过滤强度纳入 17 维搜索

### 38. 参数空间从 13 维扩展到 17 维

为避免固定使用 `MACD histogram > 0 连续 3 根` / `< 0 连续 3 根`，已将 MACD 过滤强度加入 Tier3 参数空间：

```text
macd.long_histogram_min
macd.long_histogram_min_bars
macd.short_histogram_max
macd.short_histogram_max_bars
```

当前参数空间：

```text
Tier1 = 5 个
Tier2 = 5 个
Tier3 = 7 个
合计 = 17 个
```

同时修正参数校验：

```text
MACD histogram 阈值允许为负数或 0；
其他优化参数仍必须 > 0。
```

测试：

```text
PYTHONPATH=. python -m pytest tests/test_optimizer.py tests/test_wfa_search.py -q
74 passed, 2 warnings

PYTHONPATH=. python -m pytest tests/ -q -m "not slow"
269 passed, 7 deselected, 8 warnings
```

### 39. 17 维 MACD 过滤强度局部搜索

输出：

```text
output_wfa_position_fix_both_macd_filter_tuned_tier123_local/wfa_candidates.csv
output_wfa_position_fix_both_macd_filter_tuned_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/both_macd_3bar_filter.yaml
tiers = 1,2,3
trials = 240
jobs = 4
seed configs:
  output_wfa_position_fix_both_macd_3bar_tier123_local/live_candidates/candidate_01.yaml
  output_wfa_position_fix_both_macd_3bar_tier123_local/live_candidates/candidate_08.yaml
  config/both_macd_3bar_seed_psr84.yaml
  config/both_macd_3bar_seed_psr62.yaml
radius = 1 ParamSpec step
Stage A:
  WFE >= 0.20
  PSR >= 0.90
  worst window OOS Sharpe >= -0.50
  positive window ratio >= 0.60
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 2
```

前排最佳候选：

```text
WFE = 0.6023
PSR = 0.9488
DSR p-value = 0.9506
OOS Sharpe mean = 0.6337
worst window OOS Sharpe = -0.7108
positive window ratio = 0.5714

macd.long_histogram_min = 0.05
macd.long_histogram_min_bars = 2
macd.short_histogram_max = -0.05
macd.short_histogram_max_bars = 2
```

结论：

```text
MACD 过滤强度可搜索后，PSR 和 OOS Sharpe 继续改善；
但窗口一致性变差，尤其 positive window ratio 只有 4/7。
```

### 40. 一致性优先评分函数与严格 Stage A 搜索

为避免排名偏向“高均值但差窗口仍明显为负”的候选，增强 WFA composite：

```text
提高 positive_window_ratio 权重
提高 worst_window_oos_sharpe 权重
加大 worst_window_penalty
加大 positive_ratio_penalty
加大 OOS Sharpe 窗口波动惩罚
```

输出：

```text
output_wfa_position_fix_both_macd_filter_tuned_consistency_tier123_local/wfa_candidates.csv
output_wfa_position_fix_both_macd_filter_tuned_consistency_tier123_local/wfa_windows.csv
```

设置：

```text
tiers = 1,2,3
trials = 240
jobs = 4
Stage A consistency:
  WFE >= 0.20
  PSR >= 0.90
  worst window OOS Sharpe >= -0.20
  positive window ratio >= 0.70
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 5
```

当前最强候选：

```text
atr.long_period = 50
atr.long_trail_multiplier = 2.1
atr.short_period = 14
atr.sl_multiplier = 2.6
atr.tp_multiplier = 2.0
macd.fast = 11
macd.slow = 26
macd.signal = 7
macd.long_histogram_min = 0.05
macd.long_histogram_min_bars = 3
macd.short_histogram_max = 0.0
macd.short_histogram_max_bars = 3
psar.step = 0.03
psar.maximum = 0.1
risk.buy_stop_offset_points = 20
risk.pending_order_expiry_bars = 5
risk.short_fixed_trail_points = 334
```

聚合指标：

```text
WFE = 1.0470
PSR = 0.9512
DSR p-value = 0.9562
OOS Sharpe mean = 0.5699
worst window OOS Sharpe = -0.3160
positive window ratio = 0.7143
median window OOS return = 1.1531
```

逐窗口表现：

```text
2015: OOS return =  0.4115, Sharpe =  0.1141
2016: OOS return =  4.8828, Sharpe =  0.8625
2017: OOS return = -2.3102, Sharpe = -0.3160
2018: OOS return = -1.3942, Sharpe = -0.1946
2019: OOS return = 15.2370, Sharpe =  2.3248
2020: OOS return =  1.1531, Sharpe =  0.2632
2021: OOS return =  5.4013, Sharpe =  0.9352
```

结论：

```text
一致性评分修复了上一轮最严重的 2020 负窗口，
并把 2018 从 -0.9534 改善到 -0.1946。

但 2017 仍为负，worst window OOS Sharpe = -0.3160，
因此仍没有 WFA pass，也没有四层全通过。
```

### 41. 当前最强候选严格复验

输出：

```text
output_wfa_position_fix_both_macd_filter_tuned_strict_candidate01/wfa_candidates.csv
output_wfa_position_fix_both_macd_filter_tuned_strict_candidate01/wfa_windows.csv
```

严格门槛：

```text
WFE >= 0.60
PSR >= 0.95
DSR p-value <= 0.05
param_stability >= 0.60
worst window OOS Sharpe >= 0.0
positive window ratio = 1.0
max stability neighbors = 10
```

严格复验：

```text
WFE = 1.0470
PSR = 0.9512
DSR p-value = 0.9562
param_stability = 0.7706
OOS Sharpe mean = 0.5699
四层全通过 = 0
```

当前通过项：

```text
WFE >= 0.60
PSR >= 0.95
param_stability >= 0.60
OOS Sharpe mean > 0
```

当前失败项：

```text
DSR p-value 仍远高于 0.05
worst window OOS Sharpe 仍为负
positive window ratio = 5/7，未达到 1.0
```

## 当前状态更新

搜索已经从“修复后没有任何 PSR 候选”推进到：

```text
WFE 通过严格门槛
PSR 通过严格门槛
参数稳定性通过严格门槛
平均 OOS Sharpe 为正
```

但目标仍未完成，因为：

```text
DSR 未通过
窗口一致性未通过
2017 窗口仍为主要失败点
```

下一步最优先：

```text
1. 针对 2017 失败窗口做 regime/volatility 诊断；
2. 增加可解释的波动率过滤或趋势强度过滤；
3. 继续以当前候选为 anchor，不再回到全空间盲搜。
```

## 最新进展：ATR Ratio 波动率过滤实验

### 42. 新增 ATR ratio 过滤

为诊断并尝试修复 2017 / 2018 失败窗口，新增默认关闭的波动率过滤：

```yaml
volatility:
  atr_ratio_filter_enabled: false
  long_atr_ratio_min: 0.80
  long_atr_ratio_max: 1.30
  short_atr_ratio_min: 0.80
  short_atr_ratio_max: 1.30
```

定义：

```text
atr_ratio = atr_short / atr_long
```

入场过滤：

```text
long:
  long_atr_ratio_min <= atr_ratio <= long_atr_ratio_max

short:
  short_atr_ratio_min <= atr_ratio <= short_atr_ratio_max
```

参数空间继续扩展：

```text
Tier1 = 5
Tier2 = 5
Tier3 = 11
合计 = 21
```

新增实验配置：

```text
config/both_macd_atr_ratio_filter.yaml
config/both_macd_atr_ratio_broad_candidate.yaml
```

测试：

```text
PYTHONPATH=. python -m pytest tests/test_config.py tests/test_strategy.py tests/test_optimizer.py tests/test_wfa_search.py -q
165 passed, 2 warnings

PYTHONPATH=. python -m pytest tests/ -q -m "not slow"
277 passed, 7 deselected, 8 warnings
```

### 43. 失败窗口交易诊断

当前最强候选在 OOS 年份中的方向贡献：

```text
2017:
  long pnl  = +479.77
  short pnl = -710.78
  问题主要来自 short

2018:
  long pnl  = -446.21
  short pnl = +306.79
  问题主要来自 long

2020:
  long pnl  = +722.14
  short pnl = -606.82
  问题主要来自 short
```

ATR ratio 分桶诊断显示：

```text
2017 short 在高 ATR ratio 桶略好，但中间桶仍亏；
2018 long 在较高 ATR ratio 桶明显亏；
2020 short 多数 ATR ratio 桶都不稳定。
```

判断：

```text
失败不是单一“高波动”或“低波动”状态导致；
long 和 short 的失败年份对应的 ATR ratio 关系不一致。
```

### 44. 21 维 ATR ratio 局部搜索

输出：

```text
output_wfa_position_fix_both_macd_atr_ratio_tier123_local/wfa_candidates.csv
output_wfa_position_fix_both_macd_atr_ratio_tier123_local/wfa_windows.csv
```

设置：

```text
config = config/both_macd_atr_ratio_filter.yaml
tiers = 1,2,3
trials = 260
jobs = 4
radius = 2 ParamSpec steps
Stage A consistency:
  WFE >= 0.20
  PSR >= 0.90
  worst window OOS Sharpe >= -0.20
  positive window ratio >= 0.70
```

结果：

```text
四层全通过 = 0
WFA pass = 0
PSR pass = 1
```

前排候选：

```text
WFE = 0.3363
PSR = 0.8117
DSR p-value = 0.9956
OOS Sharpe mean = 0.2985
worst window OOS Sharpe = -0.5306
positive window ratio = 0.7143

long_atr_ratio_min = 0.75
long_atr_ratio_max = 1.20
short_atr_ratio_min = 0.85
short_atr_ratio_max = 1.20
```

结论：

```text
收紧 ATR ratio 边界后，PSR / WFE / 平均 OOS Sharpe 都明显下降。
ATR ratio 过滤没有形成更稳健的候选区域。
```

### 45. 宽 ATR ratio 候选严格复验

为了确认是否只是搜索边界太窄，额外保存并复验宽 ATR ratio 候选：

```text
config/both_macd_atr_ratio_broad_candidate.yaml
```

设置：

```text
long_atr_ratio_min = 0.70
long_atr_ratio_max = 1.50
short_atr_ratio_min = 0.70
short_atr_ratio_max = 1.50
```

严格复验输出：

```text
output_wfa_position_fix_both_macd_atr_ratio_broad_strict/wfa_candidates.csv
output_wfa_position_fix_both_macd_atr_ratio_broad_strict/wfa_windows.csv
```

严格复验结果：

```text
四层全通过 = 0
WFE = 1.4953
PSR = 0.9554
DSR p-value = 0.9581
param_stability = 0.7857
OOS Sharpe mean = 0.5765
worst window OOS Sharpe = -0.3160
positive window ratio = 0.7143
```

逐窗口表现：

```text
2015: OOS return =  1.1204, Sharpe =  0.2362
2016: OOS return =  4.4170, Sharpe =  0.7871
2017: OOS return = -2.3102, Sharpe = -0.3160
2018: OOS return = -1.3942, Sharpe = -0.1946
2019: OOS return = 15.2370, Sharpe =  2.3248
2020: OOS return =  1.1531, Sharpe =  0.2632
2021: OOS return =  5.4013, Sharpe =  0.9352
```

结论：

```text
宽 ATR ratio 可以保留当前强候选的 WFE / PSR / 稳定性，
但不能修复 2017 / 2018 负窗口，也不能改善 DSR。

ATR ratio 过滤不是当前问题的主要解法。
```

## 当前状态再更新

当前最强可复验证据仍是：

```text
WFE >= 0.60 通过
PSR >= 0.95 通过
param_stability >= 0.60 通过
平均 OOS Sharpe > 0
```

持续失败：

```text
DSR p-value 约 0.95，远高于 0.05
2017 和 2018 仍为负窗口
positive window ratio = 5/7
```

下一步判断：

```text
1. 不继续优先推进 ATR ratio 过滤；
2. 应转向方向仲裁或趋势强度过滤，例如按趋势方向/斜率决定是否允许 short；
3. 目标仍未完成，不能标记四层通过。
```
