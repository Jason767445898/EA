# XAUUSD H1 项目状态总结

**日期**: 2026-06-24  
**策略版本**: PSAR 对称双驱 v2  
**测试**: 241 个，全部通过  
**代码**: 14 个 src 模块，12 个测试文件

---

## 一、当前策略逻辑

### 做多（Buy Stop 挂单）

| 阶段 | 机制 |
|---|---|
| 触发 | PSAR 上穿前一根 K 线最高价 |
| 入场 | 信号 K 线最高价上方 Buy Stop（下一根生效，默认 5 根过期） |
| 初始止损 | ATR(14) × `atr.sl_multiplier`（动态） |
| 止盈 | ATR(50) × `atr.tp_multiplier`（动态） |
| 移动止损 | 每根 K 线向上收紧：`low - ATR(14) × long_trail_multiplier`（只上移，不下移） |

### 做空（市价执行）

| 阶段 | 机制 |
|---|---|
| 触发 | **PSAR 看跌翻转** — psar[i] > high[i] 且 psar[i-1] < high[i-1] |
| 入场 | 下一根 K 线开盘市价执行 |
| 初始止损 | ATR(14) × `atr.sl_multiplier`（动态） |
| 止盈 | ATR(50) × `atr.tp_multiplier`（动态） |
| 移动止损 | 每根 K 线向下收紧：固定点数 × 0.01（只下移，不上移） |

### 设计特点

- **入场对称**：多空均使用 PSAR 触发，同一指标两向
- **移动止损非对称**：多头 ATR 动态、空头固定点数，保留差异化风控
- 上一版本做空使用 MACD 柱状图下穿零轴，已废弃

---

## 二、项目结构

```
EA/
├── src/                              # 14 个模块
│   ├── main.py                        # 回测 CLI 入口
│   ├── config.py                      # YAML 配置加载与校验（30 个参数）
│   ├── data_loader.py                 # CSV 数据加载
│   ├── indicators.py                  # PSAR、MACD、ATR、EMA（纯 NumPy，4 个函数）
│   ├── strategy.py                    # PSAR 对称入场信号
│   ├── backtest.py                    # 逐 K 线回测引擎
│   ├── reporting.py                   # 统计、CSV 导出、图表
│   ├── optimizer.py                   # 参数优化引擎（Grid + Optuna TPE）
│   ├── optimize_cli.py                # 优化器 CLI（grid / optuna / both / exhaustive）
│   ├── walk_forward.py                # WFA（WFE / 参数稳定性 / DSR）
│   ├── parallel_runner.py             # 多进程批量回测
│   ├── exhaustive_search.py           # Sobol 序列 + 多种子 Optuna
│   ├── anti_overfit.py                # 4 层反过拟合 + 多样性聚类
│   └── __init__.py
├── tests/                            # 12 个测试文件，241 个测试
├── config/
│   └── default.yaml                  # 默认配置（30 个叶子参数）
├── data/
│   ├── XAUUSD_H1_data_from_kaggle_2004_2026.csv  # 125k bars, 2004–2026
│   └── XAUUSD_H1_data_from_MT5_2010_2025.csv     # 94k bars, 2010–2025
├── archive_old_results/              # 旧版结果归档（exhaustive_v1/v2，弃用YAML等）
├── archive_failed_experiments/       # 失败实验代码归档（regime.py，路A/A2备份）
├── AGENTS.md                          # 项目规范与约束
├── README.md                          # 完整文档
└── requirements.txt
```

---

## 三、已删除/废弃

### 已移除的代码

| 文件 | 移除内容 | 原因 |
|---|---|---|
| `src/indicators.py` | `calc_adx()` 函数（94 行） | 路A/A2 淘汰后无调用方 |
| `src/strategy.py` | `generate_signals_trend()` 函数 | 路A2 淘汰 |
| `src/strategy.py` | `adx` 参数、state_filter 跳过逻辑 | 路A 淘汰 |
| `src/backtest.py` | `signals_trend`、`regime` 参数 | 路A2 淘汰 |
| `src/backtest.py` | 信号分发决策块 | 路A2 淘汰 |
| `src/main.py` | `calc_adx`、`generate_signals_trend` 导入 | 路A/A2 淘汰 |
| `src/main.py` | regime 路由、ADX 计算逻辑 | 路A/A2 淘汰 |
| `src/config.py` | `regime`、`state_filter` 配置块 | 路A/A2 淘汰 |
| `config/default.yaml` | `regime`、`state_filter` 节 | 路A/A2 淘汰 |
| `src/regime.py` | 整个文件 | 路A2 淘汰，归档于 `archive_failed_experiments/` |
| `tests/test_regime.py` | 整个文件 | 对应模块删除 |

### 已归档的数据

| 目录 | 内容 | 大小 |
|---|---|---|
| `archive_old_results/` | exhaustive_v1/v2 回测结果、旧候选 YAML、旧报告 | ~100MB |
| `archive_failed_experiments/` | regime.py、test_regime.py、路A/A2 时期源码备份 | ~100KB |

### 当前不使用的功能（保留但未激活）

| 功能 | 位置 | 说明 |
|---|---|---|
| `--gpu` 参数 | `optimize_cli.py` | GPU 钩子，macOS MLX 未实施，加不加不影响运行 |
| 新闻过滤器 | `config/news_filter` | 始终设置为 `enabled: false`，代码路径未删除 |

---

## 四、核心代码变更历史

### Phase 1: 穷举搜索流水线（`--algo exhaustive`）

> 新增 3 个模块，修改 2 个，总计 ~1,900 行

- `parallel_runner.py`：多进程批量评估参数集（仅返回扁平值防内存爆炸）
- `exhaustive_search.py`：Sobol 确定性均匀采样 + 多随机种子 Optuna
- `anti_overfit.py`：4 层过滤 + Ward 层次聚类多样性选择
- `optimizer.py`：添加 `generate_sobol_vectors` 懒加载导出
- `optimize_cli.py`：新增 `--algo exhaustive`、断点恢复 `--resume`

### Phase 2: 策略改进实验

> 3 条路径并行实验，路B 胜出，路A/A2 淘汰

| 路径 | 内容 | 结果 | 去向 |
|---|---|---|---|
| 路 A | ADX 市场状态过滤器（跳过震荡市交易） | 未改善 | 代码已删 |
| 路 A2 | 双策略切换（趋势 EMA/PSAR vs 震荡原策略） | 恶化 | 代码已删 |
| **路 B** | **PSAR 做空替代 MACD 做空** | **大幅改善** | **保留** |

### Phase 3: 重新寻参

> 基于路B 新策略在 2010-2023 重新穷举优化

| 版本 | 参数 | 最佳 OOS Sharpe | 耗时 |
|---|---|---|---|
| v3 | 8192 Sobol + 8×500 Optuna | 3.54 | ~1.5h |
| v3_deep | 16384 Sobol + 16×1000 Optuna | **3.94** | ~5h |

v3_deep 的 C03 候选在 2024-2025 OOS 达到 Sharpe 3.94，+149.4% 收益，5/5 WFA 窗口 Sharpe>0，远优于旧 MACD 做空策略。

---

## 五、旧版 vs 新版策略对比

| 维度 | 旧版（MACD 做空） | 新版（PSAR 做空） |
|---|---|---|
| 做空触发 | MACD 柱状图下穿零轴 | PSAR 看跌翻转 |
| 均值跨窗口 Sharpe | -0.18 | **+1.70** |
| Sharpe>0 窗口 | 2/5 ❌ | **5/5 ✅** |
| COVID 2020 | -1.87（-46%） | **+2.91（+105%）** |
| 最佳 OOS 2024-2025 | 3.45（MACD做空策略） | **3.94（PSAR做空策略）** |
| WFA WFE | 0.32 ❌ | **0.99 ✅** |
| WFA 稳定性 | 0.63 | **0.64** |

---

## 六、配置参数

`config/default.yaml` 共 30 个叶子参数，6 个根键：

| 根键 | 参数数 | 用途 |
|---|---|---|
| `psar` | 2 | step, maximum |
| `macd` | 3 | fast, slow, signal |
| `atr` | 5 | short_period, long_period, sl_multiplier, tp_multiplier, long_trail_multiplier |
| `risk` | 4 | short_fixed_trail_points, buy_stop_offset_points, pending_order_expiry_bars, long_entry_price_mode |
| `execution` | 6 | commission, spread, slippage, swap |
| `news_filter` | 1 | enabled（始终 false） |

---

## 七、常用命令

```bash
# 回测
PYTHONPATH=. python src/main.py --config config/default.yaml --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --output output/

# 穷举寻参（推荐）
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --algo exhaustive --start 2010-01-01 --end 2023-12-31 --sobol-samples 8192 --tpe-seeds 8 --trials 500 --candidates 8 --jobs 8 --output output_exhaustive/

# 深度重搜
PYTHONPATH=. python src/optimize_cli.py ... --sobol-samples 16384 --tpe-seeds 16 --trials 1000 --output output_exhaustive_deep/

# OOS 验证
PYTHONPATH=. python src/main.py --config output_exhaustive/live_candidates/candidate_NN.yaml --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --start 2024-01-01 --end 2025-12-31 --output oos/

# WFA 严格验证
PYTHONPATH=. python src/optimize_cli.py --config <candidate>.yaml --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --algo optuna --fitness oos_composite --wf-mode auto --start 2010-01-01 --end 2020-12-31 --validate-start 2021-01-01 --validate-end 2023-12-31 --trials 200 --jobs 4 --output output_wfa/

# 全部测试
python -m pytest tests/ -v
```

---

## 八、一键脚本

| 脚本 | 用途 |
|---|---|
| `run_exhaustive_overnight.sh` | 穷举 + OOS + 深度重搜（完全自动，~6.5h） |
| `run_wfa_all.sh` | 16 组候选批量 WFA 验证（~1h，含汇总） |

---

## 九、实盘推荐参数

`output_exhaustive_v3_deep/live_candidates/candidate_03.yaml`

| 指标 | 数值 |
|---|---|
| OOS Sharpe (2024-2025) | 3.94 |
| OOS 收益 | +149.4% |
| WFA WFE | 0.99 |
| 跨窗口正 Sharpe | 9/11 |
| 胜率 | ~50% |
