# 策略改进方案：通过 WFA 验证

**日期**: 2026-06-23  
**背景**: 穷举搜索选出 v1 C04 (OOS Sharpe 3.45)，但 WFA 失败（WFE=0.32, 平均 OOS Sharpe 负）。默认参数在 2019-2020 (COVID) 亏 46%，证明是策略结构性脆弱而非参数问题。

---

## 路 A：加市场状态过滤器（最小改动，~30行）

### 原理
不对称策略在强趋势/高波动市场中弱势面暴露（空头 MACD 交叉被趋势碾压）。在极端行情中不交易，避免灾难性窗口。

### 实现

**1. 新增指标函数** `src/indicators.py`：
```python
def calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Average Directional Index — 趋势强度指标。>25 趋势市，<20 震荡市。"""
    ...
```

**2. 配置文件** `config/default.yaml` 新增：
```yaml
market_filter:
  enabled: true
  adx_threshold: 25        # ADX > 25 视为趋势市，暂停交易
  atr_threshold_pct: 0.015 # ATR/收盘价 > 1.5% 视为高波动，暂停交易
```

**3. 策略修改** `src/strategy.py`：
在 `generate_signals()` 的循环开头加：
```python
if config.get("market_filter", {}).get("enabled", False):
    adx_thresh = config["market_filter"].get("adx_threshold", 25)
    atr_thresh = config["market_filter"].get("atr_threshold_pct", 0.015)
    
    if adx[i] > adx_thresh and atr[i] / close[i] > atr_thresh:
        continue  # 趋势市 + 高波动 → 不生成信号
```

### 验证
重新跑穷举搜索（新增 adx_threshold 和 atr_threshold_pct 两个参数到参数空间），看 WFA 是否改善。

### 预期效果
- 2019-2020 这类极端窗口被过滤，WFA 均值回正
- 代价：错过趋势市的大单边行情（多空不对称策略本来也抓不住）

---

## 路 A2：双策略切换（中等改动，~150行）

### 原理
根据市场状态自动切换策略：
- **震荡/正常市**（ADX < 25, ATR 低）：用原不对称策略（PSAR 多头 + MACD 空头）
- **趋势市**（ADX > 25, ATR 高）：用趋势跟随策略（比如均线金叉/死叉 + PSAR 追踪止损）

两个策略各有擅长——不对称策略在震荡市赚波段，趋势策略在单边市吃到利润。

### 实现

**1. 模式识别** `src/regime.py`（新建）：
```python
def detect_regime(adx, atr, close, bar_index) -> str:
    """返回 "trending" 或 "ranging" """
    if adx[bar_index] > 25 and atr[bar_index] / close[bar_index] > 0.015:
        return "trending"
    return "ranging"
```

**2. 趋势策略信号** `src/strategy.py` 新增函数：
```python
def generate_trend_signals(data, ema_fast, ema_slow, psar, config):
    """
    均线交叉 + PSAR 确认的趋势策略。
    金叉 + 价格 > PSAR → 做多
    死叉 + 价格 < PSAR → 做空
    追踪止损用 PSAR 值。
    """
    ...
```

**3. 主信号函数** `src/strategy.py` — 在每个 bar 上切换：
```python
regime = detect_regime(adx, atr, close, i)
if regime == "trending":
    signal = generate_trend_signals(data, ..., psar, config)
else:
    signal = generate_asymmetric_signals(data, ..., config)  # 原逻辑
```

**4. 配置文件**：
```yaml
regime_switch:
  enabled: true
  adx_threshold: 25
  atr_threshold_pct: 0.015
  
  trend_strategy:
    ema_fast: 12
    ema_slow: 26
    psar_step: 0.02
    psar_max: 0.2
    sl_atr_mult: 2.0
    tp_atr_mult: 3.0
```

### 验证
- 新增参数（趋势策略的 EMA/PSAR/止损 参数）加入参数空间
- 重点验证 2019-2020 窗口：趋势策略应在该窗口录得正 Sharpe
- WFA 验证双策略在不同窗口的切换效果

### 预期效果
- 2019-2020 由趋势策略接管，录得正收益
- 震荡窗口保持原不对称策略的优势
- WFA 通过概率大幅提升

---

## 路 B：修复策略不对称性（中期改动，~100行）

### 原理
空头改用 PSAR 突破（镜像多头逻辑），去掉 MACD 交叉。对称设计在趋势市中多空机会均等，不会再出现"多头赚钱、空头亏光"的单边屠杀。

### 实现

**1. 策略修改** `src/strategy.py`：

删除空头的 MACD 交叉逻辑，改为 PSAR 突破对称版：

```python
# 原空头逻辑（MACD 交叉 → 删除）
# if macd_line[i] < signal_line[i] and macd_line[i-1] >= signal_line[i-1]:
#     做空

# 新空头逻辑（PSAR 突破，与多头对称）
if psar[i] > low[i] and psar[i-1] < high[i-1]:
    # PSAR 从上跌破最低价 → 做空信号
    entry = low[i]
    sl = entry + atr[i] * sl_atr_mult
    tp = entry - atr[i] * tp_atr_mult
    # trailing_stop_pips = tp_atr_mult_back * atr[i]  # 动态追踪
```

**2. 参数调整**：
- 空头可以有不同的 PSAR step/max 和 ATR 乘数（保持不对称优势但用更好的空头逻辑）
- 或直接用对称参数（多空完全对称）

**3. 保持不对称性**：不做完全对称。保留不同的止损/止盈乘数、不同的追踪止损逻辑（多头动态 vs 空头固定），但空头触发条件改为 PSAR 突破而非 MACD 交叉。

### 验证
- 重新跑 WFA，重点看 2019-2020 窗口
- 对比路 A/A2/B 的 WFE 和 OOS Sharpe 均值

### 预期效果
- PSAR 空头对趋势反转更敏感，不会被强趋势反复止损
- 代价：可能增加假突破带来的频繁交易
- WFA 改善但可能不如路 A/A2 彻底

---

## 并行探索计划

### 第一阶段：代码实现（同时进行）

| 任务 | 工作量 | 文件 |
|---|---|---|
| A: 市场过滤器 | ~30行 | `indicators.py` + `strategy.py` + `config.yaml` |
| A2: 双策略切换 | ~150行 | 新建 `regime.py` + `strategy.py` + `config.yaml` |
| B: PSAR 空头 | ~100行 | `strategy.py` 修改 |

### 第二阶段：回测验证

| 验证项 | 方法 |
|---|---|
| 默认参数跨窗口回测 (2010-2025) | 同诊断方法，看 2019-2020 是否改善 |
| 小规模穷举搜索 | 新增参数加入空间，Sobol=4096 + 4种子×300 Optuna |
| WFA 完整验证 | `--wf-mode auto` 看 WFE 和 DSR |
| OOS 验证 2024-2025 | 单窗口验证最终选出的候选 |

### 第三阶段：决策

对比 A、A2、B 的：
- WFE (>0.5 才算过)
- OOS Sharpe 均值 (>0)
- DSR p-value (<0.05)
- 实盘可行性（A2 最复杂，B 最简单）

---

## 优先级

**先 A，再 A2，最后 B**。

原因：A 最快出结果（30行代码），如果 2019-2020 窗口改善但其他窗口收益下降太多，那至少知道过滤器是有效的，只是阈值需要调。A2 是终极方案但最复杂（新增策略逻辑 + 模式识别），需要等 A 验证有效后再投入。

B 改动风险最高（变更核心策略逻辑），如果 A 或 A2 已经通过 WFA，就没必要改策略本身。
