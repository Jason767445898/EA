# 非对称双驱黄金EA — XAUUSD H1 回测系统

XAUUSD（黄金/美元）H1 时间框架的量化交易策略回测系统。纯 Python 实现，零框架依赖，逐 K 线仿真回测。

完整文档索引见 [`docs/README.md`](docs/README.md)。

---

## 项目概述

本系统实现了「非对称双驱」黄金交易策略的回测。策略核心思想：**黄金的多空性格不同，触发逻辑也应不同**。

- **交易品种**: XAUUSD（黄金/美元）
- **时间周期**: H1（一小时线）
- **回测区间**: 2010–2025（15 年）
- **策略类型**: 非对称双驱（做多与做空使用不同的触发条件和风控方式）

### 核心特性

- **非对称入场**: 做多基于 Parabolic SAR 上穿突破（默认在信号K线最高价上方挂 Buy Stop，可配置为 SAR 点位），做空基于 MACD histogram 下穿零轴（下一根K线开盘市价执行）
- **双周期 ATR 风控**: 短周期 ATR（14）用于初始止损和多单移动止损，长周期 ATR（50）用于止盈
- **非对称移动止损**: 做多使用 ATR 动态移动止损，做空使用固定点数移动止损
- **实盘成本建模**: 回测计入按手数缩放的建仓/平仓手续费、点差、滑点、隔夜利息，并支持重要金融数据发布时间过滤
- **复利仓位管理**: 默认按当前总资金的固定风险百分比开仓，支持最小/最大手数和手数步长约束
- **纯 Python 实现**: 仅依赖 NumPy、Pandas，无回测框架绑定
- **无未来函数**: 严格逐 K 线仿真，信号生成与回测分离
- **全参数可配置**: 策略中所有未明确定义的参数均以 YAML 配置对外暴露

---

## 系统要求

- Python >= 3.9
- 操作系统: macOS / Linux / Windows

### 依赖

```
numpy>=1.24.0
pandas>=2.0.0
pyyaml>=6.0
matplotlib>=3.7.0
pytest>=7.0.0
optuna>=3.0.0
```

---

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd EA

# 安装依赖
pip install -r requirements.txt
```

---

## 使用方法

### 运行回测

```bash
PYTHONPATH=. python src/main.py \
  --config config/default.yaml \
  --data data/XAUUSD_H1_data.csv \
  --start 2010-01-01 \
  --end 2025-12-31 \
  --output output/
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `config/default.yaml` | 策略配置文件路径 |
| `--data` | （必填） | XAUUSD H1 CSV 数据文件路径 |
| `--start` | 全部数据 | 回测开始日期，格式 `YYYY-MM-DD` |
| `--end` | 全部数据 | 回测结束日期，格式 `YYYY-MM-DD` |
| `--output` | `output/` | 输出目录（CSV 和图表） |

> `PYTHONPATH=.` 是必需的，确保 Python 能够找到 `src/` 包。

### 输出文件

每次运行会在输出目录下创建时间戳子目录 `output/YYYYMMDD_HHMM/`，包含 4 个文件：

- **trades.csv** — 每一笔交易的详细记录（入场时间、方向、价格、盈亏等）
- **equity.csv** — 逐 K 线权益曲线数据
- **equity.png** — 权益曲线 + 回撤可视化图表
- **report.txt** — 回测摘要报告（与终端输出内容相同）

---

## 策略说明

### 核心架构

策略最显著的特征是：多头与空头在入场条件和风控方式上完全不同。

| 维度 | 做多（Long） | 做空（Short） |
|------|-------------|-------------|
| **触发信号** | Parabolic SAR 上破前一根 K 线最高价 | MACD 柱状图下穿零轴 |
| **入场方式** | 默认在信号K线最高价上方挂 Buy Stop，下一根K线起有效 | 下一根K线开盘市价执行 |
| **初始止损** | ATR(14) × 1.5 | ATR(14) × 1.5 |
| **止盈** | ATR(50) × 3.0 | ATR(50) × 3.0 |
| **移动止损** | ATR(14) × 2.0（动态，随波动率调整） | 固定 200 点（保守设计） |

### 做多逻辑（突破跟随）

1. 计算 Parabolic SAR 指标（步长 0.02，最大值 0.2）
2. 当 SAR 值从下方穿越前一根 K 线的最高价时，产生做多信号
3. 默认在信号K线最高价上方偏移 20 点处挂 Buy Stop 单；如需复现 SAR 点位口径，可设 `risk.long_entry_price_mode: sar`
4. 若挂单在 `pending_order_expiry_bars`（5 根）内未被触发，自动撤销
5. 初始止损 = 入场价 − ATR(14) × 1.5
6. 止盈 = 入场价 + ATR(50) × 3.0
7. 移动止损 = 当前最高价 − ATR(14) × 2.0（逐 K 线更新）

### 做空逻辑（动量确认）

1. 计算 MACD 指标（12, 26, 9）
2. 当 MACD 柱状图从上方下穿零轴时，产生做空信号
3. 信号确认后，以下一根 K 线开盘价市价执行空单
4. 初始止损 = 入场价 + ATR(14) × 1.5
5. 止盈 = 入场价 − ATR(50) × 3.0
6. 移动止损 = 当前最低价 + 固定 200 点（不随波动率变化）

### 非对称设计的依据

黄金的历史走势表明：**上涨常以突破形式展开，下跌则更多表现为动量衰竭**。因此：

- 多头采用趋势跟踪类信号 + 挂单入场，捕捉突破行情
- 空头采用动量衰竭类信号 + 市价执行，捕捉动能转换
- 空头使用固定点数移动止损（而非 ATR 动态），是应对黄金「慢跌快涨」特性的有意设计

---

## 配置参数

所有参数通过 YAML 配置文件管理。以下是完整参数表及说明：

### ATR（平均真实波幅）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `atr.short_period` | 14 | 短周期 ATR，用于初始止损和多单移动止损计算 |
| `atr.long_period` | 50 | 长周期 ATR，用于止盈计算 |
| `atr.sl_multiplier` | 1.5 | ATR(14) × 乘数 = 初始止损距离 |
| `atr.tp_multiplier` | 3.0 | ATR(50) × 乘数 = 止盈距离 |
| `atr.long_trail_multiplier` | 2.0 | ATR(14) × 乘数 = 多单移动止损距离 |

### Parabolic SAR

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `psar.step` | 0.02 | 抛物线 SAR 加速因子步长 |
| `psar.maximum` | 0.2 | 抛物线 SAR 最大加速因子 |

### MACD

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `macd.fast` | 12 | MACD 快线 EMA 周期 |
| `macd.slow` | 26 | MACD 慢线 EMA 周期 |
| `macd.signal` | 9 | MACD 信号线 EMA 周期 |

### 风控参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `risk.short_fixed_trail_points` | 200 | 空单固定移动止损距离（点数，XAUUSD 1 点 = $0.01） |
| `risk.buy_stop_offset_points` | 20 | Buy Stop 挂单偏移点数 |
| `risk.long_entry_price_mode` | signal_high | 多头 Buy Stop 基准价：`signal_high`=信号K线最高价，`sar`=SAR点位 |
| `risk.fixed_lot_size` | 0.1 | 固定手数模式下的交易手数 |
| `risk.position_sizing` | risk_pct | 仓位模式：`risk_pct` 按当前总资金风险百分比复利开仓，`fixed` 使用固定手数 |
| `risk.risk_per_trade_pct` | 1.0 | `risk_pct` 模式下每笔交易风险占当前总资金百分比 |
| `risk.min_lot_size` | 0.01 | 最小交易手数 |
| `risk.max_lot_size` | 10.0 | 最大交易手数 |
| `risk.lot_step` | 0.01 | 手数四舍五入步长 |
| `risk.allow_hedging` | false | 是否允许同时持有多单和空单 |
| `risk.allow_pyramiding` | false | 是否允许加仓（已有持仓时追加同向订单） |
| `risk.pending_order_expiry_bars` | 5 | 未成交 Buy Stop 挂单的过期 K 线数 |

### 执行成本参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `execution.entry_commission` | 3.5 | 每 1.0 手建仓手续费（账户货币，按实际手数缩放） |
| `execution.exit_commission` | 3.5 | 每 1.0 手平仓手续费（账户货币，按实际手数缩放） |
| `execution.spread_points` | 10 | 典型点差，1 点 = $0.01 |
| `execution.slippage_points` | 2 | 保守滑点假设，1 点 = $0.01 |
| `execution.long_swap_per_lot_per_day` | -30.0 | 多单每 1.0 手每 24 小时隔夜利息 |
| `execution.short_swap_per_lot_per_day` | -10.0 | 空单每 1.0 手每 24 小时隔夜利息 |

### 重要数据过滤

`news_filter.enabled=true` 时，新开仓会避开 `news_filter.avoid_windows` 中配置的时间段。`weekday` 使用 Python 约定：周一=0，周五=4。默认避开周五 20:00–22:00（按数据时间戳所在时区），用于覆盖常见美国重要数据窗口。已有持仓仍按策略管理，不会因为过滤窗口强制平仓。

---

## 回测结果

### 默认参数回测（2010–2025）

> 注意：下表为早期无完整实盘成本模型时的参考结果。当前实现已加入手续费、点差、滑点、隔夜利息、下一根K线执行和新闻过滤，实际结果需要重新运行 `src/main.py` 或 `src/optimize_cli.py` 生成。

使用默认配置在全部回测区间上的表现：

| 指标 | 数值 |
|------|------|
| 回测区间 | 2010-01-01 ~ 2025-12-31 |
| 数据量 | 93,217 根 H1 K 线 |
| 总交易次数 | 4,160（做多 1,765 / 做空 2,395） |
| 胜率 | 35.19% |
| 总回报 | +163.96%（$10,000 → $26,395.67） |
| 最大回撤 | 16.04% |
| 盈亏比 | 1.13 |
| 夏普比率 | 0.94 |
| 平均每笔盈亏 | $3.94 |
| 平均持仓K线数 | 7.12 |

### 参数优化结果（样本内，2010–2022）

Tier 1 网格搜索（79,800 组合）及 Optuna 贝叶斯优化的样本内表现对比：

| 配置 | 收益率% | Sharpe | 最大回撤% | 胜率% | 交易笔数 |
|------|---------|--------|-----------|-------|---------|
| 默认参数 | 163.96 | 0.94 | 16.04 | 35.19 | 4,160 |
| 网格最优 (Tier1) | 158.41 | 1.35 | 9.80 | ~38 | ~3,500 |
| Optuna 1800trials | 280.76 | 1.71 | 7.40 | 38.98 | 3,974 |

> ⚠️ 以上均为样本内结果。Optuna 最优参数在 2021–2023 验证集上 WFE = 0.11，存在过拟合。实盘应使用 `--validate-start` 验证后选出的参数。

---

## 参数优化

系统内置了完整的参数优化引擎，支持在 13 维参数空间中自动搜索最优策略配置。

### 快速使用

```bash
# 推荐：Optuna + OOS目标 + 自动 Walk-Forward 门控
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data.csv \
  --start 2010-01-01 --end 2020-12-31 \
  --validate-start 2021-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 \
  --fitness oos_composite \
  --no-resume \
  --study-name gold_ea_auto_wf_v1 \
  --wf-mode auto \
  --wf-window-trials 120 \
  --output output_optimize_auto_wf_v1/

# 网格搜索 + Optuna 两阶段优化
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data.csv \
  --algo both --trials 500 --jobs 4
```

### CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data` | （必填） | CSV 数据文件路径（必填） |
| `--config` | `config/default.yaml` | 基础配置 YAML 路径 |
| `--algo` | `both` | 搜索算法：`grid`（网格搜索）/ `optuna`（贝叶斯优化）/ `both`（两阶段） |
| `--fitness` | `composite` | 适应度函数：`calmar` / `sharpe` / `composite` / `oos_sharpe` / `oos_composite` |
| `--tiers` | `1,2,3` | 优化参数层级，逗号分隔（默认全部） |
| `--trials` | 500 | Optuna 试验次数（仅 `optuna`/`both` 有效） |
| `--jobs` | 4 | 并行 worker 进程数 |
| `--start` | 2010-01-01 | 优化起始日期 |
| `--end` | 2022-12-31 | 优化结束日期 |
| `--validate-start` | 可选 | 样本外验证起始日期，格式 YYYY-MM-DD |
| `--validate-end` | 可选 | 样本外验证结束日期，格式 YYYY-MM-DD |
| `--output` | `output_optimize/` | 输出目录 |
| `--study-name` | `gold_ea_optimize` | Optuna 研究名称（用于断点续跑） |
| `--no-resume` | 否 | 不恢复之前的 Optuna 研究 |
| `--wf-window-trials` | 80 | Walk-Forward 每个训练窗口采样优化的参数组合数 |
| `--wf-mode` | `auto` | `auto`=OOS门控通过才跑 WFA；`always`=强制跑；`skip`=跳过 |
| `--skip-walk-forward` | — | 兼容旧参数：等同于 `--wf-mode skip` |
| `--wf-min-oos-sharpe` | 0.0 | 自动 WFA 门控：最低 OOS Sharpe |
| `--wf-min-oos-return` | 0.0 | 自动 WFA 门控：最低 OOS 收益率% |
| `--wf-min-oos-pf` | 1.05 | 自动 WFA 门控：最低 OOS Profit Factor |
| `--wf-max-oos-dd` | 35.0 | 自动 WFA 门控：最高 OOS 最大回撤% |
| `--wf-min-oos-trades` | 100 | 自动 WFA 门控：最低 OOS 交易笔数 |

### 输出文件

| 文件 | 说明 |
|------|------|
| `output_optimize/grid_checkpoint.csv` | 网格搜索断点文件（用于中断恢复） |
| `output_optimize/grid_top20.csv` | 网格搜索 Top 20 参数组合 |
| `output_optimize/optuna_top20.csv` | Optuna Top 20 参数组合 |
| `output_optimize/best_overall.csv` | 全局最优参数 |
| `output_optimize/optimize.db` | Optuna SQLite 持久化数据库 |
| `output_optimize/validate_report_YYYYMMDD_HHMM.txt` | IS/OOS 对比表 + Walk-Forward 分析报告 |
| `output_optimize/walk_forward_windows_YYYYMMDD_HHMM.csv` | Walk-Forward 逐窗口明细 |

### 特性

- **13 维参数空间**：3 个层级（高/中/低影响力），参数精度控制在 ≤2 位小数，防过拟合
- **两阶段搜索**：Tier 1 粗粒度网格搜索（79,800 组合，约 4 小时）→ Optuna TPE 贝叶斯精炼
- **复合适应度**：Calmar 比率 + Sharpe 比率，含交易数/盈亏比/回撤惩罚门控
- **OOS 目标优化**：`oos_sharpe` / `oos_composite` 可将样本外表现作为优化目标
- **自动 WFA 门控**：OOS 通过收益、Sharpe、PF、回撤和交易数门槛后才继续跑 Walk-Forward
- **断点续跑**：网格搜索 CSV checkpoint + Optuna SQLite 持久化，中断后自动恢复
- **实时进度**：网格搜索每 100 组合显示进度 + ETA，Optuna 每 10 试验显示进度
- **防休眠**：macOS 自动启用 `caffeinate -di`，运行期间电脑不息屏不睡眠

---

## 反过拟合验证

系统内置多层反过拟合机制，防止将噪声误认为信号：

### Walk-Forward 分析

将历史数据切分为滚动训练/测试窗口。当前实现会在每个训练窗口内重新采样优化参数，再将该窗口最佳参数用于紧随其后的样本外测试窗口；这比固定默认参数的基准评估更接近真实“用过去优化、交易未来”的流程。

| 指标 | 说明 | 优良阈值 |
|------|------|----------|
| **WFE** (Walk-Forward Efficiency) | 样本外收益 / 样本内收益 | ≥ 0.6 |
| **参数稳定性** | 1 − 跨窗口参数变异系数 | ≥ 0.8 |
| **DSR** (Deflated Sharpe Ratio) | 多次试验选择偏差修正后的显著性 | p < 0.05 |

早期无成本结果仅供参考：默认配置 WFE ≈ 0.35，Optuna 最优 WFE ≈ 0.11。当前版本加入实盘成本与逐窗口重新优化后，应以新生成的 `validate_report_YYYYMMDD_HHMM.txt` 为准。

截至 2026-06-22 的最近一次完整运行中，单次 OOS 最佳组合很漂亮（OOS Sharpe 3.1297、OOS 收益 129.70%、OOS 回撤 10.37%），但 Walk-Forward 汇总 OOS Sharpe=-1.3588±1.0920、DSR p=1.0000，不建议进入实盘参数阶段。后续优化应使用独立 `--output` 目录保存每轮结果，并优先使用 `--fitness oos_composite --wf-mode auto` 的一步式流程，避免两条命令各自重新采样导致 OOS 结果不一致。

### 验证集分离

```bash
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data.csv \
  --start 2010-01-01 --end 2020-12-31 \
  --validate-start 2021-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 \
  --fitness oos_composite \
  --wf-mode auto
```

优化完成后自动输出样本内 vs 样本外对比表；OOS 门控通过才运行 Walk-Forward，结果保存至 `output_optimize/validate_report_YYYYMMDD_HHMM.txt`。

---

## 项目结构

```
EA/
├── config/
│   ├── default.yaml            # 30 个可配置参数及默认值
│   ├── live_candidate_robust_*.yaml  # 实盘候选参数变体（10 个）
├── data/
│   └── XAUUSD_H1_data.csv      # 2004–2026 历史数据（125,206 行）
├── docs/
│   ├── README.md                # 文档目录索引
│   ├── strategy/
│   │   └── 非对称双驱黄金EA.md  # 策略设计文档
│   ├── optimization/
│   │   └── 参数优化全流程命令.md
│   ├── audit/
│   │   └── AUDIT.md
│   └── video/
│       └── 实盘7个月_非对称黄金交易策略_视频详解.md
├── media/
│   ├── video.mp4               # 原始视频资料
│   └── transcripts/            # 视频转写输出
├── archive/
│   └── config/
│       └── default_backup.yaml  # 历史配置备份
├── src/
│   ├── __init__.py              # 包初始化
│   ├── main.py                  # CLI 入口，完整流程编排
│   ├── config.py                # YAML 配置加载、合并与校验
│   ├── data_loader.py           # CSV 数据加载与日期过滤
│   ├── indicators.py            # PSAR、MACD、ATR 指标计算
│   ├── strategy.py              # 非对称入场信号与移动止损计算
│   ├── backtest.py              # 逐 K 线回测引擎（含挂单机制）
│   ├── reporting.py             # 统计摘要、CSV 导出、权益曲线图
│   ├── optimizer.py             # 参数优化引擎
│   ├── optimize_cli.py          # 优化器 CLI 入口
│   ├── walk_forward.py          # 步行前进分析（WFE/参数稳定性/DSR）
├── tests/
│   ├── __init__.py              # 测试包初始化
│   ├── test_backtest.py         # 回测引擎单元测试
│   ├── test_config.py           # 配置加载与校验测试
│   ├── test_data_loader.py      # 数据加载测试
│   ├── test_indicators.py       # 指标计算测试
│   ├── test_strategy.py         # 策略信号测试
│   ├── test_reporting.py        # 报表生成测试
│   ├── test_optimizer.py        # 优化器测试（62 个）
│   ├── test_walk_forward.py
│   └── test_integration.py      # 端到端集成测试
├── output/                      # 回测输出根目录
│   └── YYYYMMDD_HHMM/           # 每次运行的时间戳子目录
│       ├── trades.csv           # 交易明细
│       ├── equity.csv           # 权益曲线数据
│       ├── equity.png           # 权益曲线 + 回撤图
│       └── report.txt           # 回测摘要报告
├── output_optimize/             # 优化器输出和断点文件
├── AGENTS.md                    # 项目规范与约束
├── requirements.txt             # Python 依赖
├── pyproject.toml               # pytest 配置
└── README.md                    # 本文件
```

---

## 开发指南

### 运行测试

项目包含 222 个单元测试和集成测试，覆盖所有模块：

```bash
# 运行全部测试
python -m pytest tests/ -v

# 运行单个测试文件
python -m pytest tests/test_strategy.py -v

# 运行单个测试用例
python -m pytest tests/test_indicators.py::test_psar_returns_array -v

# 显示覆盖率（需安装 pytest-cov）
python -m pytest tests/ -v --cov=src
```

### 添加新指标

1. 在 `src/indicators.py` 中实现计算函数（纯 NumPy，无 pandas）
2. 在 `src/main.py` 中调用并传入回测引擎
3. 在 `tests/test_indicators.py` 中添加测试用例
4. 若需配置参数，在 `config/default.yaml` 和 `src/config.py` 中添加

### 修改策略逻辑

1. 调整策略参数：编辑 `config/default.yaml`
2. 修改信号生成逻辑：编辑 `src/strategy.py`（注意保持非对称设计）
3. 修改回测规则：编辑 `src/backtest.py`
4. 运行测试确保回归通过

### 代码质量

- 使用 LSP 诊断进行静态检查
- 遵循纯 NumPy 风格（避免 pandas 依赖）
- 所有数值参数必须从 config 读取，禁止硬编码
- 保持非对称设计：做多和做空逻辑不应对称化

---

## 设计原则

### 非对称设计是核心

做多和做空使用不同的触发条件、入场方式和移动止损逻辑。这是策略的核心创新，任何修改都**不得**将其对称化。

### 全参数可配置

策略文档中所有「待确定」的参数都以 YAML 配置项的形式暴露。开发者无需修改代码即可调整策略行为。

### 零框架依赖

纯 Python + NumPy 实现，不依赖 backtrader、zipline 等回测框架。逻辑透明，易于调试和扩展。

### 无未来函数

信号生成和回测执行严格分离。策略在每个 K 线只使用截至当前的数据做出决策，绝不使用未来信息。

### 逐 K 线仿真

回测引擎逐根 K 线模拟市场状态变化，包括挂单检查、持仓管理、止损止盈判定，真实反映策略在历史数据上的表现。
