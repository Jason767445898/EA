# 非对称双驱黄金EA — 项目审计报告

> 生成时间: 2026-06-19

## 项目规模

| 维度 | 数值 |
|------|------|
| 源文件 | 11 个（4,596行） |
| 测试文件 | 9 个（4,844行，216测试，零失败） |
| 函数/类 | 81 个 |
| 配置参数 | 14 个（13可优化 + 1固定手数） |
| TODO/FIXME | 0（代码库无未解决标记） |
| Git | main 分支 |

### 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `src/optimizer.py` | 1,736 | 参数优化引擎（最大文件） |
| `src/walk_forward.py` | 712 | 步行前进分析（WFE/DSR/稳定性） |
| `src/optimize_cli.py` | 516 | 优化 CLI 入口 |
| `src/reporting.py` | 330 | 统计摘要/CSV/权益图表 |
| `src/backtest.py` | 314 | 逐K线回测引擎 |
| `src/indicators.py` | 281 | PSAR/MACD/ATR 指标 |
| `src/main.py` | 223 | 回测 CLI 入口 |
| `src/strategy.py` | 218 | 非对称信号与移动止损 |
| `src/config.py` | 164 | YAML 配置加载与验证 |
| `src/data_loader.py` | 102 | CSV 数据加载 |
| `config/default.yaml` | 28 | 默认参数配置 |
| `data/XAUUSD_H1_data.csv` | 125,207 | 2004-2026 H1数据 |

## 工作流程

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐
│  main.py    │    │optimize_cli.py│    │ walk_forward  │
│  回测       │    │  参数优化      │    │  反过拟合      │
├─────────────┤    ├──────────────┤    ├───────────────┤
│ config→data │    │ config→data  │    │ 滚动窗口生成   │
│ →indicators│    │ →param_specs │    │ WFE计算       │
│ →signals   │    │ →grid/optuna │    │ 参数稳定性(CV) │
│ →backtest  │    │ →OOS验证     │    │ DSR显著性     │
│ →report    │    │ →实盘推荐    │    │ IS/OOS对比    │
└─────────────┘    └──────────────┘    └───────────────┘
```

### main.py 回测流水线

1. `load_config()` → YAML 深度合并 → 类型/范围验证
2. `load_csv()` → 分号分隔 → numpy OHLCV 数组
3. `filter_dates()` → 日期裁剪
4. `calc_psar/calc_atr/calc_macd()` → 纯 NumPy 指标
5. `generate_signals()` → 非对称多空信号
6. `run_backtest()` → 逐K线仿真（含挂单机制）
7. `compute_summary()` → 15指标 + 图表 + CSV

### optimize_cli.py 优化流水线

1. macOS防休眠 (`caffeinate -di`)
2. 参数校验 (tiers, fitness/OOS 依赖)
3. `create_param_specs(tiers)` → 13参数/3层级
4. `[grid] run_grid_search()` → ~79,800 Tier1 组合 × 多进程
5. `[optuna] run_optuna_study()` → TPE 贝叶斯 + SQLite 持久化
6. OOS 验证 → Top10 评估 → 实盘推荐
7. Walk-Forward 分析 → WFE/DSR/参数稳定性

## 已有功能

| 功能 | 评分 |
|------|------|
| PSAR/MACD/ATR 纯NumPy指标计算 | ⭐⭐⭐⭐ |
| 非对称做多(PSAR+BST)/做空(MACD+Market) | ⭐⭐⭐⭐⭐ |
| 逐K线回测引擎（挂单/过期/移动止损） | ⭐⭐⭐⭐ |
| 13参数3层级优化空间 | ⭐⭐⭐⭐⭐ |
| Optuna TPE 贝叶斯优化 + SQLite 断点续跑 | ⭐⭐⭐⭐⭐ |
| 网格搜索 + 指标预缓存 + 实时进度 | ⭐⭐⭐⭐ |
| Walk-Forward + WFE + 参数稳定性 + DSR | ⭐⭐⭐⭐ |
| IS/OOS 验证 + 实盘推荐 Top10 | ⭐⭐⭐⭐ |
| macOS 防休眠 + 多进程并行 | ⭐⭐⭐⭐ |
| 权益/回撤双子图（日期X轴） | ⭐⭐⭐⭐ |

## 实际运行结果

### 默认参数回测（2010–2025）

| 指标 | 数值 |
|------|------|
| 总交易次数 | 4,160 |
| 胜率 | 35.19% |
| 总回报 | +163.96% |
| 最大回撤 | 16.04% |
| Sharpe | 0.94 |

### 参数优化对比（样本内，2010–2022）

| 配置 | 收益率% | Sharpe | 最大回撤% | 胜率% | 交易笔数 |
|------|---------|--------|-----------|-------|---------|
| 默认参数 | 163.96 | 0.94 | 16.04 | 35.19 | 4,160 |
| 网格最优 (Tier1, 78,390组合) | 158.41 | 1.35 | 9.80 | ~38 | ~3,500 |
| Optuna 1800trials | 280.76 | 1.71 | 7.40 | 38.98 | 3,974 |

> ⚠️ Optuna 最优参数 WFE = 0.11（严重过拟合）。实盘推荐功能可从 Top10 中选出 OOS 表现最优的参数。

## 缺陷和 Bug

### 🔴 高优先级

| # | Bug | 位置 | 影响 | 修复难度 |
|---|-----|------|------|----------|
| B1 | scipy 函数内导入但未在 requirements.txt 列出 | `walk_forward.py:472` | DSR 计算报错 | 1行 |
| B2 | 断点续跑不加载已完成结果 | `optimizer.py:1326` | 恢复后仅含本次结果 | 20行 |
| B3 | `allow_hedging/pyramiding` 配置但引擎未使用 | `backtest.py` + `config/` | 死配置 | 移除或实现 |

### 🟡 中优先级

| # | Bug | 位置 | 影响 |
|---|-----|------|------|
| B4 | Optuna 无指标缓存（网格有） | `optimizer.py:1581` | Optuna 慢 2-5× |
| B5 | main.py 未设置 `matplotlib.use("Agg")` | `main.py` | 无头环境崩溃 |
| B6 | Walk-Forward 窗口间 80% 计算冗余 | `walk_forward.py:253` | 慢 4× |
| B7 | `chunksize=1` 在 grid imap_unordered | `optimizer.py:1426` | IPC开销 20-50% |
| B8 | 断点 CSV flush 每条记录 | `optimizer.py:1431` | I/O 占 50-80%运行时间 |

### 🟢 低优先级

| # | 问题 | 位置 |
|---|------|------|
| B9 | `_DATA_CACHE` 定义但从未使用 | `optimizer.py:373` |
| B10 | 日历年用 `int(years*365)` 近似 | `walk_forward.py:158` |
| B11 | atr_short 缺失时多头移动止损静默失败 | `backtest.py:207` |

## 性能优化（按 ROI 排序）

### ⚡ 30分钟（巨大收益）

| 优化 | 文件 | 加速 | 改动 |
|------|------|------|------|
| `chunksize=1` → `chunksize=N` | optimizer.py:1426 | 网格 2-10× | 1行 |
| 断点 flush 每200条批量 | optimizer.py:1431 | I/O 2-5× | 5行 |
| `np.datetime_as_string` 预计算 | backtest.py:282 | 回测 ~2% | 2行 |
| scipy 加入 requirements.txt | requirements.txt | 修复 B1 | 1行 |

### 🔧 今天

| 优化 | 方式 | 加速 |
|------|------|------|
| EMA 用 `scipy.signal.lfilter` | indicators.py:43 | 10-20× |
| PSAR 加 `@njit(cache=True)` Numba JIT | indicators.py:183 | 50-100× |
| 信号 NaN 检查 → 预计算 bool mask | strategy.py:110 | 3-5× |

### 📅 这周

| 优化 | 加速 |
|------|------|
| Optuna 路径加 LRU 指标缓存 | 2-5× |
| equity_curve dict → structured numpy array | 内存 14× 减少 |
| Walk-Forward 预计算全量指标后切片 | 4× |

### 累计预估效果

| 场景 | 当前耗时 | 优化后 |
|------|----------|--------|
| 单次回测 (93K bars) | ~1.5s | ~0.3s |
| 网格搜索 (80K组合/4核) | ~4h | ~15min |
| Optuna (500trials/4核) | ~4min | ~30s |
| Walk-Forward (16窗口) | ~3min | ~45s |

## 架构问题

| 问题 | 建议 |
|------|------|
| `evaluate_trial` 120行做5件事 | 拆成 pipeline 阶段 |
| `_DATA_CACHE` 全局单例 | 删除（数据已通过参数传递） |
| `_open_pos/_close_pos` 嵌套闭包 | 提取为 PositionManager 类 |
| 数据通过 dict 传递（无类型安全） | TypedDict 或 dataclass |
| 参数用 `"section.key"` 点号编码 | 嵌套 dict 或参数类 |

## 生产交易差距

| 缺失项 | 影响 |
|--------|------|
| 点差/佣金/滑点模型 | 最大 — 回测收益虚高 |
| 隔夜利息/掉期 | 长线持仓成本缺失 |
| 风险百分比仓位 | 无复利效应 |
| 仅 XAUUSD | 按项目范围合理 |
| 仅 H1 | 按规范设计 |

## 修复优先级建议

1. **立即**: B1（scipy依赖）+ B2（断点结果）+ B7（chunksize）+ B8（批量flush）
2. **短期**: B4（Optuna缓存）+ B5（Agg后端）+ EMA/PSAR向量化
3. **中期**: B6（WF冗余）+ 交易成本模型 + 结构化数组
4. **架构**: Pipeline 拆分 + 删除_DATA_CACHE + PositionManager 提取
