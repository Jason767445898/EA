# XAUUSD H1 量化回测系统

PSAR 对称双驱黄金交易策略（长/短均以 PSAR 触发入场，移动止损维持非对称）。纯 Python（NumPy + Pandas），逐 K 线仿真回测，零框架依赖。2010–2025，~94k H1 K 线。支持双数据源：Kaggle（2004–2026）和 MT5 券商原生（2010–2025）。

> 代码规范与架构见 [`AGENTS.md`](AGENTS.md)。

---

## 目录

1. [快速开始](#1-快速开始)
2. [环境与安装](#2-环境与安装)
3. [参数优化](#3-参数优化)
4. [反过拟合验证](#4-反过拟合验证)
5. [策略说明](#5-策略说明)
6. [配置参数](#6-配置参数)
7. [项目结构](#7-项目结构)
8. [回测结果（参考）](#8-回测结果参考)
9. [开发指南](#9-开发指南)
10. [设计原则](#10-设计原则)

---

## 1. 快速开始

```bash
# Kaggle 数据（推荐：跨度最长）
PYTHONPATH=. python src/main.py \
  --config config/default.yaml \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 \
  --end 2025-12-31 \
  --output output/

# MT5 数据（券商原生）
PYTHONPATH=. python src/main.py \
  --config config/default.yaml \
  --data data/XAUUSD_H1_data_from_MT5_2010_2025.csv \
  --start 2010-01-01 \
  --end 2025-12-31 \
  --output output/
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `config/default.yaml` | 策略配置文件路径 |
| `--data` | （必填） | XAUUSD H1 CSV 数据文件路径 |
| `--start` | 全部数据 | 回测开始日期，`YYYY-MM-DD` |
| `--end` | 全部数据 | 回测结束日期，`YYYY-MM-DD` |
| `--output` | `output/` | 输出目录 |

> **注意**：`PYTHONPATH=.` 必须加在命令前，否则 `src.` 导入失败。

### 输出文件

每次运行在 `--output` 下创建 `YYYYMMDD_HHMM/` 子目录：

```
trades.csv   — 交易明细（入场、方向、价格、盈亏等）
equity.csv   — 逐 K 线权益曲线
equity.png   — 权益曲线 + 回撤图
report.txt   — 回测摘要
```

### 数据源

提供两份 XAUUSD H1 数据，格式统一：

| 数据源 | 文件名 | K线数 | 时间范围 | 特点 |
|--------|--------|-------|----------|------|
| **Kaggle** | `XAUUSD_H1_data_from_kaggle_2004_2026.csv` | 125k | 2004–2026 | 覆盖面最广，适合长期回测 |
| **MT5** | `XAUUSD_H1_data_from_MT5_2010_2025.csv` | 94k | 2010–2025 | 券商原生 tick 数据，Volume 更精确 |

两者 Volume 数值一致（同一 K 线差异 < 1 tick），可互相验证。推荐用法：
- **回测**：用 Kaggle 数据获取最大时间跨度
- **实盘参考**：用 MT5 数据（与实际交易环境一致）
- **交叉验证**：Kaggle 上训练参数，MT5 上验证稳健性

### 数据可视化

生成原始行情概览图和 Markdown 摘要：

```bash
PYTHONPATH=. python src/data_visualization.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --output output_data_visualization/
```

可选日期过滤：

```bash
PYTHONPATH=. python src/data_visualization.py \
  --data data/XAUUSD_H1_data_from_MT5_2010_2025.csv \
  --start 2020-01-01 \
  --end 2025-12-31 \
  --output output_data_visualization/
```

输出文件：

```
market_overview.png  — 收盘价/均线、H-L振幅、Volume、收益分布、月度收益热力图
summary.md           — 行数、时间范围、涨跌幅、最大回撤、波动率等摘要
```

---

## 2. 环境与安装

**要求**：Python ≥ 3.9，macOS / Linux / Windows。

```bash
git clone <repo-url> && cd EA
pip install -r requirements.txt
```

依赖：NumPy, Pandas, PyYAML, Matplotlib, pytest, Optuna, SciPy。

---

## 3. 参数优化

系统在 **13 维参数空间**中自动搜索最优策略配置。三种模式：

### Grid Search（网格搜索）

Tier 1 粗粒度遍历，约 7.98 万组合，~4 小时：

```bash
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --algo grid --tiers 1 --jobs 8
```

### Optuna TPE（贝叶斯优化）

```bash
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 --end 2020-12-31 \
  --validate-start 2021-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 \
  --fitness oos_composite --wf-mode auto \
  --output output_optimize/
```

### 穷举搜索（推荐）

覆盖参数空间 + 自动反过拟合筛选，**一步输出可直接用于实盘的 YAML 配置文件**：

```bash
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --config config/default.yaml \
  --algo exhaustive \
  --start 2010-01-01 --end 2023-12-31 \
  --sobol-samples 8192 \
  --tpe-seeds 8 \
  --trials 500 \
  --candidates 8 \
  --jobs 8 \
  --output exhaustive_v1/
```

**6 阶段流水线**：

| 阶段 | 内容 | 说明 |
|------|------|------|
| Phase 1 | Sobol 序列采样 | 确定性均匀覆盖参数空间（建议 2 的幂次，如 8192） |
| Phase 2 | 并行 IS 评估 | 多进程并行回测所有向量，筛选有效组合 |
| Phase 3 | 多种子 Optuna | 8 个不同种子 × 500 次 TPE 贝叶斯搜索，补充 Sobol 未覆盖区域 |
| Phase 4 | 4 层反过拟合过滤 | 误差剔除 → 负收益门控 → 交易数门控 → Top-200 排序 |
| Phase 5 | 多样性聚类 | Ward 聚类 + 贪婪距离选择，选出 `--candidates` 组差异最大的参数 |
| Phase 6 | 样本外验证 + 输出 | 输出 `exhaustive_candidates.csv` + `live_candidates/candidate_NN.yaml` |

**断点恢复**：任意阶段中断后，加 `--resume` 自动跳过已完成阶段：

```bash
# 中断后重跑，自动从上次断开处继续
... --resume
```

**交叉验证**：Kaggle 训练 → MT5 验证，确保参数在真实券商数据上依然有效：

```bash
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 --end 2018-12-31 \
  --validate-start 2019-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 \
  --fitness oos_composite --wf-mode auto \
  --output output_oos_kaggle_v1/

# 将最优参数在 MT5 数据上跑一遍验证
PYTHONPATH=. python src/main.py \
  --config output_oos_kaggle_v1/best_config.yaml \
  --data data/XAUUSD_H1_data_from_MT5_2010_2025.csv \
  --start 2010-01-01 --end 2025-12-31 \
  --output output_cross_validate/
```

**GPU 加速**：macOS 支持 `--gpu` 标志。当前为占位钩子（检测 MLX/MPS/CPU），实际 GPU 加速指标计算将在后续版本实现。不加 `--gpu` 无影响。

**预计耗时**：8 核 Apple Silicon，Sobol=8192, 8种子×500试验，约 1–1.5 小时。

### CLI 参数（优化器）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data` | （必填） | CSV 数据文件路径 |
| `--config` | `config/default.yaml` | 基础配置 YAML 路径 |
| `--algo` | `both` | `grid` / `optuna` / `both` / `exhaustive` |
| `--fitness` | `composite` | `calmar` / `sharpe` / `composite` / `oos_sharpe` / `oos_composite` |
| `--tiers` | `1,2,3` | 优化参数层级，逗号分隔 |
| `--trials` | 500 | Optuna 试验次数 |
| `--jobs` | 4 | 并行进程数 |
| `--start` | 2010-01-01 | 优化起始日期 |
| `--end` | 2022-12-31 | 优化结束日期 |
| `--validate-start` | — | 样本外验证起始日期 |
| `--validate-end` | — | 样本外验证结束日期 |
| `--output` | `output_optimize/` | 输出目录 |
| `--study-name` | `gold_ea_optimize` | Optuna 研究名称 |
| `--no-resume` | 否 | 不恢复之前的 Optuna 研究 |
| `--wf-mode` | `auto` | `auto` / `always` / `skip` |
| `--wf-min-oos-sharpe` | 0.0 | WFA 门控：最低 OOS Sharpe |
| `--wf-min-oos-return` | 0.0 | WFA 门控：最低 OOS 收益率% |
| `--wf-min-oos-pf` | 1.05 | WFA 门控：最低 OOS Profit Factor |
| `--wf-max-oos-dd` | 35.0 | WFA 门控：最高 OOS 回撤% |
| `--wf-min-oos-trades` | 100 | WFA 门控：最低 OOS 交易笔数 |
| `--sobol-samples` | 10000 | （穷举模式）Sobol 序列采样数，建议 2 的幂 |
| `--tpe-seeds` | 8 | （穷举模式）Optuna 随机种子数 |
| `--candidates` | 8 | （穷举模式）最终输出候选参数组数 |
| `--gpu` | 关 | （穷举模式）占位：启用 GPU 加速钩子 |
| `--resume` | 关 | （穷举模式）从断点恢复 |

---

## 4. 反过拟合验证

### Walk-Forward 分析（WFA）

滚动窗口训练/测试，模拟"用过去优化，交易未来"的真实流程：

| 指标 | 说明 | 优良阈值 |
|------|------|----------|
| WFE（Walk-Forward Efficiency） | 样本外收益 / 样本内收益 | ≥ 0.6 |
| 参数稳定性 | 1 − 跨窗口参数变异系数 | ≥ 0.8 |
| DSR（Deflated Sharpe Ratio） | 多次试验选择偏差修正后的显著性 | p < 0.05 |

### 穷举搜索内置反过拟合

`--algo exhaustive` 的 Phase 4–5 自动执行：

1. **4 层过滤**：错误剔除 → 负夏普门控 → 最低交易数门控 → Top-N 保留
2. **多样性聚类**：Ward 层次聚类，贪婪距离选择，确保候选参数来自不同区域，降低"同源过拟合"风险

### 验证集分离

```bash
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 --end 2020-12-31 \
  --validate-start 2021-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 \
  --fitness oos_composite --wf-mode auto
```

优化完成后自动输出 IS vs OOS 对比表，OOS 门控通过才运行 WFA。

---

## 5. 策略说明

> 以下为策略设计参考。若只需使用系统，可直接跳到配置参数部分。

### 非对称设计

多头与空头使用**完全不同的触发条件和风控方式**：

| 维度 | 做多 | 做空 |
|------|------|------|
| **触发信号** | PSAR 上破前 K 线最高价 | PSAR 看跌翻转（从下穿上价格） |
| **入场方式** | 信号 K 线最高价上方挂 Buy Stop（下一根 K 线起有效，5 根过期） | 下一根 K 线开盘市价执行 |
| **初始止损** | ATR(14) × `atr.sl_multiplier` | ATR(14) × `atr.sl_multiplier` |
| **止盈** | ATR(50) × `atr.tp_multiplier` | ATR(50) × `atr.tp_multiplier` |
| **移动止损** | ATR(14) × `atr.long_trail_multiplier`（动态） | 固定点数（`risk.short_fixed_trail_points`，非对称） |

### 设计依据

黄金的历史走势：**上涨常以突破形式展开，下跌则更多表现为动量衰竭**。因此：

- 多头：趋势跟踪 + 挂单入场，捕捉突破
- 空头：动量衰竭 + 市价执行，捕捉动能转换
- 空头固定点数移动止损：应对黄金"慢跌快涨"特性

---

## 6. 配置参数

所有参数通过 YAML 管理。优化时自动搜索参数空间内的组合。

### ATR

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `atr.short_period` | 14 | 短周期 ATR（初始止损 + 多单移动止损） |
| `atr.long_period` | 50 | 长周期 ATR（止盈） |
| `atr.sl_multiplier` | 1.5 | 初始止损 = ATR(14) × 乘数 |
| `atr.tp_multiplier` | 3.0 | 止盈 = ATR(50) × 乘数 |
| `atr.long_trail_multiplier` | 2.0 | 多单移动止损 = ATR(14) × 乘数 |

### Parabolic SAR

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `psar.step` | 0.02 | 加速因子步长 |
| `psar.maximum` | 0.2 | 最大加速因子 |

### MACD

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `macd.fast` | 12 | 快线 EMA 周期 |
| `macd.slow` | 26 | 慢线 EMA 周期 |
| `macd.signal` | 9 | 信号线 EMA 周期 |

### 风控

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `risk.short_fixed_trail_points` | 200 | 空单固定移动止损点数 |
| `risk.buy_stop_offset_points` | 20 | Buy Stop 挂单偏移点数 |
| `risk.long_entry_price_mode` | `signal_high` | 多头入场基准价：`signal_high` 或 `sar` |
| `risk.position_sizing` | `risk_pct` | `risk_pct`（复利）/ `fixed`（固定手数） |
| `risk.risk_per_trade_pct` | 1.0 | 每笔风险占资金百分比 |
| `risk.fixed_lot_size` | 0.1 | 固定手数模式下的手数 |
| `risk.min_lot_size` | 0.01 | 最小手数 |
| `risk.max_lot_size` | 10.0 | 最大手数 |
| `risk.lot_step` | 0.01 | 手数步长 |
| `risk.allow_hedging` | false | 是否允许同时持有多空单 |
| `risk.allow_pyramiding` | false | 是否允许加仓 |
| `risk.pending_order_expiry_bars` | 5 | 挂单过期 K 线数 |

### 执行成本

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `execution.entry_commission` | 3.5 | 建仓手续费（/1.0 手） |
| `execution.exit_commission` | 3.5 | 平仓手续费（/1.0 手） |
| `execution.spread_points` | 10 | 典型点差 |
| `execution.slippage_points` | 2 | 保守滑点假设 |
| `execution.long_swap_per_lot_per_day` | -30.0 | 多单隔夜利息（/1.0 手/天） |
| `execution.short_swap_per_lot_per_day` | -10.0 | 空单隔夜利息（/1.0 手/天） |

---

## 7. 项目结构

```
EA/
├── config/
│   ├── default.yaml                  # 默认配置（30 个参数）
│   └── live_candidate_robust_*.yaml   # 实盘候选参数
├── data/
│   ├── XAUUSD_H1_data_from_kaggle_2004_2026.csv  # 125k 行，2004–2026（覆盖面广）
│   └── XAUUSD_H1_data_from_MT5_2010_2025.csv     # 94k 行，2010–2025（券商原生）
├── src/                              # 14 个模块
│   ├── main.py                        # 回测 CLI 入口
│   ├── config.py                      # YAML 配置加载与校验
│   ├── data_loader.py                 # CSV 数据加载
│   ├── indicators.py                  # PSAR、MACD、ATR（纯 NumPy）
│   ├── strategy.py                    # 非对称入场信号
│   ├── backtest.py                    # 逐 K 线回测引擎
│   ├── reporting.py                   # 统计、CSV 导出、图表
│   ├── optimizer.py                   # 参数优化引擎
│   ├── optimize_cli.py                # 优化器 CLI（grid/optuna/exhaustive）
│   ├── walk_forward.py                # WFA（WFE/参数稳定性/DSR）
│   ├── parallel_runner.py             # 多进程批量回测
│   ├── exhaustive_search.py           # Sobol 序列 + 多种子 Optuna
│   ├── anti_overfit.py                # 4 层反过拟合 + 多样性聚类
│   └── __init__.py
├── tests/                            # 12 个测试文件，241 个测试
├── output/                            # 回测输出（时间戳子目录）
├── AGENTS.md                          # 项目规范与约束
├── requirements.txt
└── README.md
```

---

## 8. 回测结果（参考）

> 以下为早期参考结果，运行 `PYTHONPATH=. python src/main.py ...` 获取当前版本最新数据。

### 默认参数（2010–2025）

| 指标 | 数值 |
|------|------|
| 总交易 | 4,160（多 1,765 / 空 2,395） |
| 胜率 | 35.19% |
| 总回报 | +163.96% |
| 最大回撤 | 16.04% |
| 夏普比率 | 0.94 |

### 穷举搜索最优参数

> ⚠️ **策略已升级**：以下结果为旧版（MACD 做空）策略。当前 PSAR 对称双驱版本需重新优化。
> 重新寻参命令见 §3 穷举搜索。

| 候选 | IS Fitness | OOS Sharpe | OOS Return | Win% | MaxDD | 策略版本 |
|------|-----------|------------|------------|------|-------|----------|
| C04（旧版首选） | 3.84 | **3.45** | +64.8% | 58.6% | 4.5% | MACD做空 |
| C02（旧版备选） | 4.33 | 2.66 | +66.7% | 41.9% | 8.7% | MACD做空 |

旧版结果归档于 `archive_old_results/`，新版寻参直接运行下方穷举命令。

---

## 9. 开发指南

### 运行测试

```bash
# 全部 241 个测试
python -m pytest tests/ -v

# 快速测试（跳过慢速优化器集成测试）
python -m pytest tests/ -v -m "not slow"

# 单个文件
python -m pytest tests/test_strategy.py -v

# 单个用例
python -m pytest tests/test_indicators.py::test_psar_returns_array -v
```

### 代码规范

- **纯 NumPy**：`indicators.py` 和 `strategy.py` 不使用 pandas
- **参数从 config 读取**：禁止硬编码数值参数
- **PSAR 对称入场 + 移动止损非对称**：多空均以 PSAR 触发，但移动止损保持不同机制（多 ATR 动态、空固定点数）
- **`from __future__ import annotations`**：每个模块开头
- **中文文档字符串 + 英文代码**：模块/类注释用中文，标识符和注释用英文
- **无未来函数**：信号生成只使用当前及历史数据

### 添加新指标

1. `src/indicators.py` 中实现（纯 NumPy）
2. `src/main.py` 中调用
3. `tests/test_indicators.py` 中添加测试
4. 如需配置参数，在 `config/default.yaml` 和 `src/config.py` 中添加

---

## 10. 设计原则

- **PSAR 对称入场**：多空均使用 PSAR 触发，入口对称但移动止损保持非对称
- **全参数可配置**：所有数值参数通过 YAML 暴露
- **零框架依赖**：纯 Python + NumPy，不依赖 backtrader、zipline 等
- **无未来函数**：信号生成与回测执行严格分离
- **逐 K 线仿真**：真实反映挂单、持仓管理、止损止盈判定
