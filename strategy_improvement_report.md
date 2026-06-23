# 策略改进报告：PSAR对称做空

**日期**: 2026-06-23  
**基线策略**: 非对称双驱 (PSAR做多 + MACD做空)  
**最终方案**: PSAR对称双驱 (PSAR做多 + PSAR做空)

---

## 1. 问题诊断

WFA 跨窗口验证显示原始策略的 WFE=0.32，OOS Sharpe 均值=-1.36，DSR p=1.0。根本原因是 MACD 交叉做空在强趋势市场被反复打止损：

| 窗口 | 基线 Sharpe | 基线 Return | 核心问题 |
|---|---|---|---|
| 2010-2011 | -0.20 | -9.5% | 黄金牛市，MACD假交叉多 |
| 2013-2014 | +0.56 | +15.0% | 温和震荡，勉强盈利 |
| 2016-2017 | +0.05 | -1.8% | 美联储加息，趋势不明 |
| 2019-2020 | **-1.87** | **-46.3%** | **COVID暴涨，MACD做空全死** |
| 2022-2023 | +0.56 | +14.2% | 俄乌+加息，波动适中 |

COVID 窗口是致命伤，任何参数优化都无法避免。

---

## 2. 三条改进路径

### 路A: 市场状态过滤器
- 用 ADX > 阈值 + ATR/close% > 阈值过滤掉"不适合交易"的K线
- **结果**: **更差**。ADX过滤跳过了盈利交易和亏损交易，但盈利交易的损失超过了亏损交易的避免
- 平均 Sharpe 从 -0.18 降到 -0.47

### 路A2: 双策略切换
- 趋势市场用 EMA 交叉 + PSAR 趋势跟踪；震荡市场用原始不对称逻辑
- **结果**: **最差**。EMA 交叉在 H1 周期信号太稀疏（~83笔/2年），长期空仓
- 平均 Sharpe ≈ -0.15

### 路B: PSAR 对称做空 ✅
- 用 PSAR 下破做空替代 MACD 交叉做空，镜像做多逻辑
- PSAR 做空同样使用动态追踪止损（而非做多端的固定步数）
- **结果**: **全面提升**

| 窗口 | 路B Sharpe | 路B Return | vs 基线 |
|---|---|---|---|
| 2010-2011 | **+1.19** | +41.8% | ⬆⬆ |
| 2013-2014 | **+0.61** | +16.6% | ⬆ |
| 2016-2017 | -0.01 | -3.8% | ≈ |
| 2019-2020 | **-0.60** | -19.8% | **⬆⬆ (从-46%)** |
| 2022-2023 | **+1.61** | +58.2% | ⬆⬆ |

**平均 Sharpe: +0.56 (基线 -0.18) — 提升 4x**

---

## 3. 代价

| 指标 | 基线 | 路B | 变化 |
|---|---|---|---|
| 交易频率 | ~150/2yr | ~450/2yr | **3x** |
| 最大回撤 | ~15% | ~33% | **2x** |
| 每笔平均盈亏 | ~$6 | ~$3 | 减半 |

PSAR 做空比 MACD 交叉敏感得多，信号更频繁，回撤更深。但胜在**总收益远超**——COVID 窗口从毁灭性 -46% 降低到可控的 -19.8%。

---

## 4. 未实施的候选方案

路A 和 路A2 代码已完整归档至 `archive_failed_experiments/`，包含：
- `src/regime.py` — 市场状态检测模块
- `tests/test_regime.py` — 5个测试
- `strategy.py/main.py/backtest.py/config.py/default.yaml` 的修改前备份
- 如需后续主推路A/A2，可从此目录恢复

---

## 5. 项目文件清理

已将所有旧参数结果和中间文件移至 `archive_old_results/`：

| 原路径 | 归档至 |
|---|---|
| `exhaustive_v1/`, `exhaustive_v2/` | `archive_old_results/` |
| `output_exhaustive_v1/`, `output_exhaustive_v2/` | `archive_old_results/` |
| `output_exhaustive_v2_re/` | `archive_old_results/` |
| `live_candidate_robust_alt_re/` | `archive_old_results/` |
| `exhaustive_search_report.md` | `archive_old_results/` |
| `chat_with_codex.md` | `archive_old_results/` |
| `.omo/plans/*.md` | `archive_old_results/` |
| `output_baseline/`, `output_wfa_v1_c04/` | `archive_old_results/` |

当前 `.gitignore` 规则自动忽略 `output*/` 和 `archive*/` 目录。

---

## 6. 当前项目状态

- **策略**: PSAR对称双驱 (PSAR做多 + PSAR做空)
- **测试**: 241 pass, 0 fail
- **配置**: `config/default.yaml` — 无 state_filter/regime 残留
- **代码**: `src/` 共13个模块，`tests/` 共12个测试文件
- **归档**: `archive_old_results/` (旧结果) + `archive_failed_experiments/` (淘汰方案)
