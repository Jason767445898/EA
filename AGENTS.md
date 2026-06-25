# PROJECT KNOWLEDGE BASE

**Generated:** 2026-06-25
**Commit:** 4c5763c
**Branch:** main

## OVERVIEW
XAUUSD H1 quantitative backtesting system — PSAR symmetric dual-drive gold trading strategy. Pure Python (NumPy + Pandas), per-bar simulation, zero framework dependency. 14 modules, 241 tests, ~12K LOC.

## STRUCTURE
```
EA/
├── src/                    # 14 modules — backtest engine + optimization pipeline
├── tests/                  # 12 test files, 241 tests, 1:1 mapping to src/
├── config/
│   └── default.yaml        # 30 leaf params across 6 sections
├── data/                   # Two XAUUSD H1 CSVs (Kaggle 125K rows, MT5 94K rows)
├── mql5/                   # MT5 live EA + signal indicator (MQL5, not Python)
├── output_*/               # Optimization run artifacts (generated, not source)
├── archive_old_results/    # Old exhaustive v1/v2 results
├── archive_failed_experiments/  # Failed regime/adx experiments (路A/A2)
└── .omo/                   # Agent work plans + session state (framework-managed)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Run a single backtest | `src/main.py` | CLI entry: `PYTHONPATH=. python src/main.py --config ... --data ...` |
| Run parameter optimization | `src/optimize_cli.py` | Grid/Optuna/Exhaustive modes |
| Understand strategy logic | `src/strategy.py` | Core signal generation — non-trivial asymmetry |
| Add an indicator | `src/indicators.py` | Must use pure NumPy, no pandas |
| Change config parameters | `config/default.yaml` + `src/config.py` | YAML overrides deep-merged onto DEFAULT_CONFIG |
| Understand backtest engine | `src/backtest.py` | Per-bar simulation with execution costs |
| Run tests | `tests/` | `python -m pytest tests/ -v -m "not slow"` |
| Walk-Forward Analysis | `src/walk_forward.py` | WFE, DSR, PSR, parameter stability |
| Anti-overfit filtering | `src/anti_overfit.py` | 4-layer filter + Ward diversity clustering |
| Exhaustive search pipeline | `src/exhaustive_search.py` | Sobol + multi-seed Optuna orchestration |

## CODE MAP
| Symbol | Type | Location | Refs | Role |
|--------|------|----------|------|------|
| `generate_signals` | fn | `src/strategy.py` | high | Core strategy: PSAR long breakout + PSAR short flip |
| `run_backtest` | fn | `src/backtest.py` | high | Bar-by-bar simulation engine |
| `calc_psar` | fn | `src/indicators.py` | high | Wilder PSAR (pure NumPy) |
| `calc_atr` | fn | `src/indicators.py` | high | ATR with Wilder smoothing |
| `calc_macd` | fn | `src/indicators.py` | med | MACD line/signal/histogram |
| `load_config` | fn | `src/config.py` | high | YAML merge + validation |
| `compute_summary` | fn | `src/reporting.py` | med | Backtest stats aggregation |
| `Signal` | dataclass | `src/strategy.py` | high | Trade entry signal container |
| `Trade` | dataclass | `src/backtest.py` | high | Completed trade record |
| `BacktestResult` | dataclass | `src/backtest.py` | high | Full backtest output |
| `ParamSpec` | dataclass | `src/optimizer.py` | med | Parameter space definition |
| `BatchBacktestRunner` | class | `src/parallel_runner.py` | med | Multiprocessing batch evaluator |
| `WalkForwardConfig` | dataclass | `src/walk_forward.py` | med | WFA window configuration |
| `DEFAULT_CONFIG` | dict | `src/config.py` | high | Single source of truth for all defaults |

## CONVENTIONS
- **`from __future__ import annotations`** — mandatory in every module
- **Pure NumPy for core pipeline** — `indicators.py` and `strategy.py` must NOT import pandas
- **Chinese docstrings, English code** — module/class-level docstrings in Chinese; identifiers and inline comments in English
- **No look-ahead bias** — signal generation uses only data at or before signal bar index
- **All numerical params from config** — never hardcode a number that could be a parameter
- **`PYTHONPATH=.` required** — all imports use `src.` prefix; add `PYTHONPATH=.` to every command
- **No linter/formatter enforced** — ruff is installed but no project-level config; rely on manual discipline
- **No CI/CD** — tests run locally; no GitHub Actions
- **TDD expected** — every src module must have a corresponding `tests/test_<module>.py`

## ANTI-PATTERNS (THIS PROJECT)
- **NO pandas in `indicators.py` or `strategy.py`** — these layers are pure NumPy
- **NO hardcoded parameters** — every number exposed via YAML config or DEFAULT_CONFIG
- **NO future data in signals** — do not reference bar[i+1] or later when computing signals at bar[i]
- **NO merging long/short logic** — the asymmetrical design is deliberate; keep `_generate_short_signals_psar` separate
- **NO `as any` / `@ts-ignore`** — Python equivalent: don't suppress type errors
- **NO deleting tests to make suite pass** — fix the test or fix the code

## UNIQUE STYLES
- **PSAR symmetric entry, asymmetric trailing** — both long and short triggered by PSAR, but trailing stops differ: long uses ATR dynamic, short uses fixed points
- **Deep-merge config** — `_deep_merge` allows partial YAML overrides on DEFAULT_CONFIG; every key path has a fallback
- **13-dim parameter space in 3 tiers** — Tier 1 (5 params, high impact), Tier 2 (5), Tier 3 (3)
- **6-phase exhaustive pipeline**: Sobol sampling → parallel IS eval → multi-seed Optuna TPE → 4-layer anti-overfit → diversity clustering → holdout OOS validation
- **Output naming convention**: every backtest run produces `trades.csv`, `equity.csv`, `equity.png`, `report.txt` in a timestamped subdir
- **Flat src/ package** — all 14 modules live in one directory; no subpackages
- **Duplicated param mapping** — `_apply_params` / `_apply_config_params` / `_apply_and_copy_config` exist in 3 files (`parallel_runner.py`, `exhaustive_search.py`, `anti_overfit.py`); known tech debt, consolidate into `config.py` if touching any

## COMMANDS
```bash
# Install
pip install -r requirements.txt

# Backtest (2010–2025)
PYTHONPATH=. python src/main.py --config config/default.yaml \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 --end 2025-12-31 --output output/

# Grid search optimization
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --algo grid --tiers 1 --jobs 8

# Optuna TPE
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --start 2010-01-01 --end 2020-12-31 \
  --validate-start 2021-01-01 --validate-end 2023-12-31 \
  --algo optuna --trials 500 --jobs 4 --fitness oos_composite --wf-mode auto

# Exhaustive search (recommended)
PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \
  --config config/default.yaml --algo exhaustive \
  --start 2010-01-01 --end 2023-12-31 \
  --sobol-samples 8192 --tpe-seeds 8 --trials 500 \
  --candidates 8 --jobs 8 --output exhaustive_v1/

# All tests
python -m pytest tests/ -v

# Fast tests (skip slow integration)
python -m pytest tests/ -v -m "not slow"

# Single file
python -m pytest tests/test_strategy.py -v

# Single test
python -m pytest tests/test_indicators.py::TestPSAR::test_psar_returns_array -v
```

## NOTES
- **Balance reconciliation drift**: Backtest `final_balance` vs `sum(trade.pnl)` drifts ~1-2% per trade due to pending-order price rounding and swap day-fraction granularity. Integration tests use `pytest.approx` with 2% tolerance — this is pre-existing and intentional.
- **4 monoliths >1000 LOC**: `optimizer.py` (1721), `optimize_cli.py` (1081), `test_backtest.py` (1102), `test_optimizer.py` (1008). These exceed the ~250 LOC convention but are known; defer refactoring unless actively modifying them.
- **GPU flag is a placeholder**: `--gpu` in `optimize_cli.py` detects MLX/MPS presence but does nothing. Safe to ignore.
- **News filter disabled**: `config/news_filter.enabled` is always `true` in YAML but the code path is effectively inactive. No functional impact.
- **Old results archived**: `archive_old_results/` holds v1/v2 exhaustive search output; `archive_failed_experiments/` holds regime-based approach code (路A/A2). Not functional, don't modify.
