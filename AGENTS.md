# AGENTS.md — 非对称双驱黄金EA

## What this is

A MetaTrader Expert Advisor (EA) strategy for **XAUUSD (Gold) on H1**, currently in **design/spec phase**. No `.mq4`/`.mq5`/`.py` implementation exists yet. The repo contains:

- `非对称双驱黄金EA.md` — Full strategy spec (Chinese). Long/short use asymmetric triggers: Parabolic SAR breakout for longs, MACD zero-cross for shorts. Dual ATR periods for dynamic risk management.
- `data/XAUUSD_H1_data.csv` — ~125K rows of H1 OHLCV from 2004–2026 for backtesting.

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

## For implementers

- Clean-slate implementation. Choose your platform (MQL5, Python+backtrader, etc.).
- The CSV is the sole source of price data — no broker connection implied.
- The spec doc is the **authoritative requirements source**. Do not make up the unknown parameters; treat them as configuration variables to expose.
- **Preserve the asymmetric design**: different entry logic, different trailing-stop logic per direction. Do not collapse into symmetric logic.

## No tooling

No build system, linter, formatter, test runner, or CI. No package manager. No git history. Set up whatever tooling you need.
