# AGENTS.md — 非对称双驱黄金EA

## What this is

一个完全实现的 XAUUSD（黄金）H1 回测系统和参数优化器：纯 Python、零框架依赖、逐根 K 线仿真，采用非对称做多/做空触发器，内置 Optuna 贝叶斯超参数优化。仓库包含：

- `src/` — 回测引擎 + 参数优化器（CLI 入口 → 数据加载 → 指标 → 信号 → 回测 → 优化 → 报告）
- `src/walk_forward.py` — 步行前进分析（WFE/参数稳定性/DSR 反过拟合验证）
- `config/default.yaml` — 33 configurable parameters with sensible defaults
- `tests/` — 216 个单元 + 集成测试，零失败
- `data/XAUUSD_H1_data.csv` — ~125K rows of H1 OHLCV from 2004–2026 for backtesting
- `docs/strategy/非对称双驱黄金EA.md` — Original strategy spec (Chinese)
- `tests/test_optimizer.py` — 45 个优化器单元 + 集成测试
- `tests/test_walk_forward.py` — 11 个步行前进单元 + 集成测试

## Data format

- **Semicolon-delimited**: `Date;Open;High;Low;Close;Volume`
- **Timestamps**: `YYYY.MM.DD HH:MM` (broker time, likely GMT+2/GMT+3)
- **Prices**: Already in decimal dollar form (e.g., `383.8` = $383.80, `4881.81` = $4881.81). No integer conversion needed.
- **Volume**: Integer tick volume. The spec does not use this column.
- **Coverage**: 125,207 lines total (1 header + 125,206 data rows). 2004-06-11 through 2026-01-30.
  - Note: The spec says "测试区间 2010–2025", so the backtest window is narrower than the full dataset.

## Key constraints from the spec

- **Long entry**: Parabolic SAR crosses above prior candle high → Buy Stop pending order.
- **Short entry**: MACD crosses below zero line → market execution.
- **Risk**: ATR-based initial stop-loss for both. Long trailing stop uses ATR; short trailing stop uses fixed pips (asymmetric by design).
- Many parameters are **intentionally unspecified** in the spec (ATR periods, SAR step/max, MACD periods, lot sizing, trailing distances, filters). See the "待确定" tables in the design doc.

## For maintainers

- **Platform**: Python ≥ 3.9 with NumPy, Pandas, PyYAML, Matplotlib
- **Entry point**: `python src/main.py --config config/default.yaml --data data/XAUUSD_H1_data.csv --start 2010-01-01 --end 2025-12-31 --output output/`
- **优化器入口点**：`python src/optimize_cli.py --data data/XAUUSD_H1_data.csv --start 2010-01-01 --end 2022-12-31 --algo optuna --trials 500 --jobs 4`
- **步行前进入口点**：从 `src/walk_forward` 导入 `run_walk_forward` 进行滚动窗口验证
- **优化器测试**：`python -m pytest tests/test_optimizer.py -v`
- **Run tests**: `python -m pytest tests/ -v`
- **Set PYTHONPATH**: `PYTHONPATH=. python src/main.py ...` or equivalent
- The spec doc (`docs/strategy/非对称双驱黄金EA.md`) is the **authoritative requirements source**. Do not make up the unknown parameters; treat them as configuration variables to expose in `config/default.yaml`.
- **Preserve the asymmetric design**: different entry logic, different trailing-stop logic per direction. Do not collapse into symmetric logic.
- All comments and docstrings are in Chinese. Keep them in Chinese.

## Tooling

- **Test runner**: pytest (configured via `pyproject.toml`)
- **Dependencies**: numpy, pandas, pyyaml, matplotlib, pytest, optuna（贝叶斯优化）
- **步行前进测试**：`python -m pytest tests/test_walk_forward.py -v`
- No linter, formatter, or CI configured. Set up whatever additional tooling you need.
- No git history. Initialize git and commit as needed.
