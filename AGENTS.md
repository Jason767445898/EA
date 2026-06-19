# AGENTS.md — 非对称双驱黄金EA

## What this is

A fully implemented XAUUSD (Gold) H1 backtest system: pure Python, zero framework dependencies, bar-by-bar simulation with asymmetric long/short triggers. The repo contains:

- `src/` — Backtest engine: CLI entry → data loading → indicators → signals → backtest → reporting
- `config/default.yaml` — 33 configurable parameters with sensible defaults
- `tests/` — 143 unit + integration tests, zero failures
- `data/XAUUSD_H1_data.csv` — ~125K rows of H1 OHLCV from 2004–2026 for backtesting
- `非对称双驱黄金EA.md` — Original strategy spec (Chinese)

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
- **Run tests**: `python -m pytest tests/ -v`
- **Set PYTHONPATH**: `PYTHONPATH=. python src/main.py ...` or equivalent
- The spec doc (`非对称双驱黄金EA.md`) is the **authoritative requirements source**. Do not make up the unknown parameters; treat them as configuration variables to expose in `config/default.yaml`.
- **Preserve the asymmetric design**: different entry logic, different trailing-stop logic per direction. Do not collapse into symmetric logic.
- All comments and docstrings are in Chinese. Keep them in Chinese.

## Tooling

- **Test runner**: pytest (configured via `pyproject.toml`)
- **Dependencies**: Listed in `requirements.txt`
- No linter, formatter, or CI configured. Set up whatever additional tooling you need.
- No git history. Initialize git and commit as needed.
