# WFA 优先的反过拟合参数搜索方法论

## 背景

当前 `output_exhaustive_v3` 和 `output_exhaustive_v3_deep` 的候选参数在 `2024-2025` OOS 上表现很好，但在真正的 WFA / PSR / DSR / 参数稳定性四层过滤中，没有任何一组参数全部通过。

核心问题不是搜索次数不够，而是搜索目标偏向了单段 OOS 或局部历史收益。要找出能通过严格反过拟合测试的参数，需要把优化目标从“单段收益最大化”改成“跨窗口稳健性最大化”。

## 一、核心原则

不要先找高收益参数，再事后验证它是否稳健。

应该反过来：

```text
先让优化器寻找跨窗口不死的参数，
再在稳定参数区域里挑收益较好的配置。
```

也就是说，WFA、PSR、DSR、参数稳定性不应该只是最后的验收项，而应该进入搜索目标本身。

## 二、优化目标改造

当前不应继续使用单一收益或单段 OOS 适应度，例如：

```text
fitness = OOS Sharpe / Return / composite
```

建议新增一个 `wfa_composite` 目标：

```text
fitness =
  WFE_score
  + OOS_sharpe_mean_score
  + PSR_score
  + DSR_score
  + stability_score
  - drawdown_penalty
  - unstable_window_penalty
```

优先奖励：

- WFE 高
- 多个 WFA 窗口 OOS Sharpe 稳定为正
- PSR 高
- DSR p-value 低
- 参数稳定性高
- 回撤可控
- 交易数充足

惩罚：

- 某几个窗口极差
- 收益只靠少数窗口贡献
- IS 收益过高但 OOS 保持率很低
- 参数扰动后表现崩溃
- 回撤集中爆发

## 三、分阶段门槛

不要一开始就要求所有严格门槛全部通过。建议分阶段寻找可行区域。

### 阶段 A：找活着的区域

```text
WFE >= 0.20
PSR > 0.90
param_stability >= 0.50
多数窗口 OOS Sharpe > 0
```

如果阶段 A 都找不到，说明当前策略结构可能没有长期稳定边际，继续扩大搜索未必有效。

### 阶段 B：提高稳健性

```text
WFE >= 0.35
PSR > 0.95
param_stability >= 0.60
至少 70% 窗口 OOS Sharpe > 0
```

### 阶段 C：加入 DSR 宽松门槛

```text
WFE >= 0.50
DSR p-value <= 0.10
param_stability >= 0.60
```

### 阶段 D：严格通过

```text
WFE >= 0.60
PSR > 0.95
DSR p-value <= 0.05
param_stability >= 0.60
```

## 四、参数区域优先，不选单点冠军

通过参数不应该是孤立点。应该寻找稳定参数区域。

判断一个区域是否可靠，可以看：

- 周围参数扰动后 WFE 不崩
- OOS Sharpe 不只靠一两个窗口
- 最大回撤没有突然恶化
- 交易数保持稳定
- 多空贡献不过度偏向一边
- 不同数据源复测后仍然可接受

如果某组参数只有单点表现极好，而附近参数全部失效，应降低可信度。

## 五、窗口聚合方式

不要用简单平均收益奖励极端窗口。

建议使用更保守的聚合方式：

```text
score = median(window_oos_return)
```

或者：

```text
score = mean(window_oos_return) - 0.5 * std(window_oos_return)
```

这样可以惩罚窗口间表现波动过大的参数。

## 六、每个窗口都不能太差

一个参数平均表现不错，但少数窗口崩掉，不适合实盘。

建议增加硬门槛：

```text
每个 WFA 窗口 OOS Sharpe >= -0.2
至少 70% 窗口 OOS Sharpe > 0
最差窗口回撤 <= 20% 或 25%
每窗口交易数 >= 30
```

这比只看平均 Sharpe 更抗过拟合。

## 七、先降维，再逐层扩展

当前 21 维同时搜索容易找到历史噪声中的组合。建议先只优化 Tier 1。

Tier 1 参数：

```text
atr.sl_multiplier
atr.tp_multiplier
psar.step
psar.maximum
risk.short_fixed_trail_points
```

推荐顺序：

```text
Tier 1 稳定区域
→ 固定或窄化 Tier 1
→ 搜 Tier 2
→ 固定或窄化 Tier 2
→ 搜 Tier 3
```

只有当 Tier 1 能找到基本稳定区域后，才值得继续加入 Tier 2 / Tier 3。

## 八、样本切分

后续不要继续反复用 `2024-2025` 调参，否则这段数据会被污染。

建议切分：

```text
训练/WFA：2010-2022
验证：2023
最终观察：2024-2025
```

或者：

```text
训练/WFA：2010-2021
验证：2022-2023
最终盲测：2024-2025
```

原则：

- WFA 用于优化和筛选稳健区域
- Validation 用于选择候选
- Final OOS 尽量只看一次

## 九、推荐执行路线

### 第一步：实现 `wfa_composite`

新增一个优化目标，把 WFA 指标纳入适应度函数。

优先优化：

```text
WFE
PSR
DSR p-value
param_stability
window consistency
drawdown control
```

### 第二步：只搜 Tier 1

先找有没有参数区域可以达到：

```text
WFE >= 0.25
PSR > 0.90
param_stability >= 0.50
```

### 第三步：逐步提高门槛

如果 Tier 1 能找到可行区域，再逐步提高到：

```text
WFE >= 0.50
PSR > 0.95
DSR p-value <= 0.10
param_stability >= 0.60
```

### 第四步：加入 Tier 2 / Tier 3

在稳定区域内微调，不再全空间盲搜。

### 第五步：最终严格验收

最终候选必须通过：

```text
WFE >= 0.60
PSR > 0.95
DSR p-value <= 0.05
param_stability >= 0.60
```

同时还要通过最终 OOS：

```text
OOS收益 > 0
OOS Sharpe >= 0
OOS PF >= 1.05
OOS最大回撤 <= 35%
OOS交易数 >= 100
```

## 十、关键判断

如果按上述流程，阶段 A 仍然找不到候选，则说明当前策略结构可能缺少长期稳定边际。

这时不应继续扩大参数搜索，而应回到策略逻辑层面，重新评估：

- 入场逻辑是否只适配局部行情
- 多空逻辑是否过度不对称
- 止盈止损结构是否导致 IS 暴利、OOS 衰减
- 是否需要增加 regime filter
- 是否需要降低交易频率
- 是否需要改成多参数簇组合，而不是单参数实盘

## 十一、当前执行目标

当前目标不是证明 `exhaustive_v3` 或 `exhaustive_v3_deep` 已经可用，而是建立一条 WFA 优先的搜索路径，找到至少一组能够在严格反过拟合过滤下站住的参数。

目标定义：

```text
实现并验证一个 WFA 优先的反过拟合参数搜索流程，
用于寻找能通过 WFA、PSR、DSR、参数稳定性四层过滤的 XAUUSD H1 策略参数。
```

严格通过标准：

```text
WFE >= 0.60
PSR > 0.95
DSR p-value <= 0.05
param_stability >= 0.60
```

建议附加标准：

```text
worst window OOS Sharpe >= 0
positive window ratio = 1.00
每个 WFA OOS 窗口交易数 >= 30
最终盲测 OOS 收益 > 0
最终盲测 OOS PF >= 1.05
```

## 十二、落地执行清单

### 1. 固定最终盲测区间

先锁定数据切分，不再反复修改：

```text
WFA 搜索区间：2010-01-01 至 2022-12-31
验证区间：2023-01-01 至 2023-12-31
最终盲测区间：2024-01-01 至 2025-12-31
```

`2024-2025` 只用于最终观察，不能被反复用于调参。

### 2. 先复盘已有候选失败原因

对 `output_exhaustive_v3` 和 `output_exhaustive_v3_deep` 的候选做四层复验，记录每个候选失败在哪一层：

```text
WFA / WFE
PSR
DSR
参数稳定性
窗口一致性
```

如果候选普遍失败在 WFE 和 DSR，说明原搜索目标偏向单段 OOS 表现，需要切换为 WFA 优先搜索，而不是继续扩大原 exhaustive 搜索。

### 3. Tier 1 找稳定区域

只搜索最高影响的 5 个参数：

```text
atr.sl_multiplier
atr.tp_multiplier
psar.step
psar.maximum
risk.short_fixed_trail_points
```

先用宽松门槛寻找活着的区域：

```text
WFE >= 0.20
PSR > 0.90
param_stability >= 0.50
worst window OOS Sharpe >= -0.30
positive window ratio >= 0.70
```

此阶段不要追求最高收益，优先找窗口表现不崩的区域。

### 4. 围绕稳定区域做局部搜索

将 Stage A 边缘候选作为 seed config，缩小半径做局部搜索：

```text
--wfa-seed-config <candidate.yaml>
--wfa-local-radius-steps 2 或 3
```

局部搜索的目的不是找孤立冠军，而是确认候选附近是否存在一簇相似表现的参数。

### 5. 加入 Tier 2 提升 WFE 和 DSR

如果 Tier 1 能找到 PSR 高、窗口较平滑但 WFE 不足的区域，再加入 Tier 2：

```text
atr.short_period
atr.long_period
macd.fast
macd.slow
macd.signal
```

推荐方式：

```text
固定或窄化 Tier 1
围绕 Tier 1 anchor 搜 Tier 2
仍然使用 WFA composite 排名
```

如果 Tier 2 加入后只提高收益但恶化最差窗口，应拒绝该方向。

### 6. 分阶段提高门槛

建议按下面顺序推进：

```text
Stage A: WFE >= 0.20, PSR > 0.90, stability >= 0.50
Stage B: WFE >= 0.35, PSR > 0.95, stability >= 0.60
Stage C: WFE >= 0.50, DSR p-value <= 0.10, stability >= 0.60
Stage D: WFE >= 0.60, PSR > 0.95, DSR p-value <= 0.05, stability >= 0.60
```

每次升级门槛前，都要保留上一阶段 CSV 和候选 YAML，避免无法追踪参数来源。

### 7. 最终候选必须输出证据

最终不能只给出参数 YAML，必须同时给出：

```text
wfa_candidates.csv
candidate_XX.yaml
四层过滤结果摘要
每个 WFA 窗口的 OOS 指标
参数稳定性邻域测试结果
最终盲测 OOS 报告
```

只有当这些证据同时存在，并且四层严格门槛全部通过，才能认为找到可用候选。
