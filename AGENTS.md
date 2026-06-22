# PROJECT KNOWLEDGE BASE

**Generated:** 2026-06-22
**Commit:** 2976040
**Branch:** main

## OVERVIEW
XAUUSD H1 量化回测系统 — 非对称双驱策略。Pure Python (NumPy + Pandas), zero-framework, bar-by-bar simulation backtest. 2010–2025, ~93k H1 bars.

## STRUCTURE
```
EA/
├── src/           # Application code (11 modules, ~5k LOC)
├── config/        # YAML strategy configs (default + live candidate variants)
├── tests/         # pytest suite (10 files, ~5k LOC, 222 tests)
├── docs/          # Strategy specs, optimization guide, audit report
├── data/          # XAUUSD_H1_data.csv (125k rows, 2004–2026)
├── archive/       # Backup configs
├── media/         # Video + transcripts
├── output*/       # Generated backtest/optimization results (gitignored)
└── .codex_transcribe/ # Bundled transcription toolchain (not project code)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Entry point (backtest) | `src/main.py` | CLI, argparse, full pipeline orchestration |
| Entry point (optimize) | `src/optimize_cli.py` | Optuna/grid search CLI |
| Configuration | `config/default.yaml` + `src/config.py` | Default values, YAML deep-merge, validation |
| Strategy signals | `src/strategy.py` | Core: asymmetric long/short signals, trailing stops |
| Backtest engine | `src/backtest.py` | Bar-by-bar simulation, pending orders, cost model |
| Indicators | `src/indicators.py` | PSAR, MACD, ATR (pure NumPy, no pandas) |
| Parameter optimization | `src/optimizer.py` | 13-param spec, grid + Optuna TPE, fitness functions |
| Walk-Forward | `src/walk_forward.py` | WFE, param stability, DSR, rolling IS/OOS windows |
| Reports | `src/reporting.py` | Trade CSV, equity CSV, equity curve PNG, summary report |
| Strategy spec (authoritative) | `docs/strategy/非对称双驱黄金EA.md` | Overrides README summaries in case of conflict |
| Optimization guide | `docs/optimization/参数优化全流程命令.md` | CLI recipes, anti-pitfall notes |

## CODE MAP
| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `Signal` | dataclass | `src/strategy.py` | Entry signal with bar_index, entry/sl/tp prices |
| `Position` | dataclass | `src/backtest.py` | Active position state (direction, entry, stops, highest/lowest) |
| `Trade` | dataclass | `src/backtest.py` | Closed trade record for reporting |
| `ParamSpec` | dataclass | `src/optimizer.py` | Single optimizable parameter definition |
| `DEFAULT_CONFIG` | dict | `src/config.py` | Authoritative default values (single source of truth) |
| `load_config()` | function | `src/config.py` | YAML → deep-merged dict with validation |
| `parse_args()` | function | `src/main.py` | CLI argument parser |
| `generate_signals()` | function | `src/strategy.py` | Long/short signal generation (no look-ahead) |
| `run_backtest()` | function | `src/backtest.py` | Bar-by-bar simulation engine |
| `calc_psar() / calc_atr() / calc_macd()` | functions | `src/indicators.py` | Pure NumPy indicator calculations |
| `compute_summary()` | function | `src/reporting.py` | Trade statistics aggregation |
| `create_param_specs()` | function | `src/optimizer.py` | Returns 13-tiered ParamSpec list |

## CONVENTIONS
- **Pure NumPy in indicators/strategy**: No pandas DataFrames in `indicators.py` or `strategy.py`. Data is raw NumPy arrays.
- **All numeric params from config**: Never hardcode numbers. Read from the config dict passed through function signatures.
- **`from __future__ import annotations`** in every module.
- **Chinese docstrings + English code**: Module/class docstrings in Chinese; identifiers and comments in English.
- **Dataclass-based data types**: `Signal`, `Position`, `Trade`, `ParamSpec` are frozen/regular dataclasses.
- **YAML deep-merge**: `config.py` merges user YAML over `DEFAULT_CONFIG` recursively.
- **Bar index is int**: 0-based bar index throughout, not timestamps.
- **No `typing` in runtime paths**: Use `from __future__ import annotations` so type hints don't incur import cost.
- **Output dirs gitignored**: `output/`, `output_*`, `__pycache__/`, `.codex_transcribe/` all in `.gitignore`.
- **Test helpers per-file**: No shared conftest.py — each test file has inline `_make_*()` helpers. Config override via `_make_cfg(**overrides)` with `copy.deepcopy(DEFAULT_CONFIG)`.
- **No linting/formatting configured**: No ruff, black, flake8, or mypy configs exist. Code style is convention-driven.

## ANTI-PATTERNS (THIS PROJECT)
- **DO NOT symmetrize long/short logic**: The asymmetric design (PSAR breakout vs MACD cross, dynamic vs fixed trailing) is intentional — merging them destroys the strategy.
- **DO NOT hardcode numeric parameters**: All values (multipliers, periods, offsets, costs) must route through config.
- **DO NOT use future data**: `generate_signals()` only sees data up to `bar_index`. `run_backtest()` executes on next bar's open.
- **DO NOT use pandas in `indicators.py` or `strategy.py`**: Raw NumPy only.
- **DO NOT skip `PYTHONPATH=.`**: Required for `src.` package resolution. All CLI examples include it.
- **DO NOT modify `src/optimizer.py` tiering without updating Walk-Forward**: ParamSpec tier changes affect grid search granularity and WFA sampling.

## UNIQUE STYLES
- **Asymmetric by design**: Long and short paths are intentionally different — never refactor toward symmetry.
- **Signal-to-execution separation**: `generate_signals()` identifies opportunities; `run_backtest()` executes with cost model, next-bar delay, and pending order expiry.
- **Execution cost model**: Commission, spread, slippage, and swap are all per-lot scaled and configurable.
- **Pending order system**: Buy Stop orders expire after `pending_order_expiry_bars` (default 5) if untriggered.

## COMMANDS
```bash
# Run backtest
PYTHONPATH=. python src/main.py --config config/default.yaml --data data/XAUUSD_H1_data.csv --start 2010-01-01 --end 2025-12-31 --output output/

# Run optimizer (recommended: Optuna + OOS target + auto WFA gating)
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data.csv --start 2010-01-01 --end 2020-12-31 --validate-start 2021-01-01 --validate-end 2023-12-31 --algo optuna --trials 500 --jobs 4 --fitness oos_composite --wf-mode auto --output output_optimize_auto_wf_v1/

# Run all tests (222 tests)
python -m pytest tests/ -v

# Run fast tests only (skip slow optimizer/WFA integration tests)
python -m pytest tests/ -v -m "not slow"

# Run single test file
python -m pytest tests/test_strategy.py -v
```

## NOTES
- `config/default.yaml` is the **primary config** — canonical defaults live here AND in `src/config.py:DEFAULT_CONFIG`. The Python dict is the source of truth for defaults; the YAML documents them.
- README references AGENTS.md but it was previously missing — this file is the first generation.
- `--wf-mode auto` with `--fitness oos_composite` is the recommended one-step optimization workflow. Two-command workflows (grid then optuna separately) may produce inconsistent OOS results.
- `PYTHONPATH=.` is mandatory for all CLI commands. Without it, `src.` imports fail.
- macOS: optimization runs auto-enable `caffeinate -di` to prevent sleep.
