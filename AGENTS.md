# PROJECT KNOWLEDGE BASE

**Updated:** 2026-06-24
**Commit:** 09c59ec
**Branch:** main

## OVERVIEW
XAUUSD H1 量化回测系统 — 非对称双驱策略。Pure Python (NumPy + Pandas), zero-framework, bar-by-bar simulation backtest. 2010–2025, ~93k H1 bars.

## STRUCTURE
```
EA/
├── src/                  # Application code (14 modules, ~7k LOC)
├── tests/                # pytest suite (13 files, ~6k LOC, 241 tests)
├── config/               # YAML strategy config (default.yaml)
├── data/                 # XAUUSD H1 CSV data (two sources)
├── output*/              # Generated backtest/optimization results (gitignored)
├── .omo/                 # Work plans + session continuation (gitignored)
├── pyproject.toml        # Pytest config + project metadata
├── requirements.txt      # 6 core dependencies
└── .codex_transcribe/    # Bundled transcription toolchain (not project code)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Entry point (backtest) | `src/main.py` | CLI, argparse, full pipeline orchestration |
| Entry point (optimize) | `src/optimize_cli.py` | Optuna/grid/exhaustive search CLI |
| Configuration | `config/default.yaml` + `src/config.py` | Default values, YAML deep-merge, validation |
| Strategy signals | `src/strategy.py` | Core: asymmetric long/short signals, trailing stops |
| Backtest engine | `src/backtest.py` | Bar-by-bar simulation, pending orders, cost model |
| Indicators | `src/indicators.py` | PSAR, MACD, ATR (pure NumPy, no pandas) |
| Data loading | `src/data_loader.py` | CSV parsing, date filtering, OHLCV validation |
| Parameter optimization | `src/optimizer.py` | 13-param spec, grid + Optuna TPE, fitness functions |
| Walk-Forward | `src/walk_forward.py` | WFE, param stability, DSR, rolling IS/OOS windows |
| Reports | `src/reporting.py` | Trade CSV, equity CSV, equity curve PNG, summary report |
| Exhaustive search | `src/exhaustive_search.py` | Sobol sequence coverage + multi-seed Optuna TPE |
| Anti-overfitting filter | `src/anti_overfit.py` | 4-layer filter, diversity clustering, holdout validation |
| Parallel backtest runner | `src/parallel_runner.py` | Batch backtest evaluator (multiprocessing) |
| News filter | `config/default.yaml:news_filter` | Time-window-based news avoidance |
| Strategy spec | README §5 | Asymmetric long/short design, entry/exit logic |
| Optimization guide | README §3–4 | CLI recipes, anti-overfit methodology |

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
| `load_csv() / filter_dates()` | functions | `src/data_loader.py` | CSV parsing, date range filtering |
| `compute_summary()` | function | `src/reporting.py` | Trade statistics aggregation |
| `create_param_specs()` | function | `src/optimizer.py` | Returns 13-tiered ParamSpec list |
| `generate_sobol_vectors()` | function | `src/exhaustive_search.py` | Sobol sequence parameter space coverage |
| `run_multi_seed_optuna()` | function | `src/exhaustive_search.py` | Multi-seed TPE optimization orchestrator |
| `apply_four_layer_filter()` | function | `src/anti_overfit.py` | Error→fitness→trades→top-N gate |
| `select_diverse_candidates()` | function | `src/anti_overfit.py` | Ward clustering + greedy diversity selection |
| `BatchBacktestRunner` | dataclass | `src/parallel_runner.py` | Multiprocessing batch evaluator |
| `_evaluate_single()` | function | `src/parallel_runner.py` | Single param-set backtest worker (flattened output) |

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
- **No `__all__`**: Public API is documentation-driven, not explicit.
- **print() not logging**: Uses `print(..., file=sys.stderr)` with `[main]`/`[error]` prefixes. Zero `logging` module usage.
- **Mixed typing styles**: Legacy `typing.Dict/Union/Callable` coexist with PEP 604 `dict[str, X] | None`. Prefer PEP 604 for new code.
- **Google-style docstrings**: `Args:` / `Returns:` / `Raises:` sections in docstrings.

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
# Run backtest (Kaggle data: 2004–2026, 125k bars)
PYTHONPATH=. python src/main.py --config config/default.yaml --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --start 2010-01-01 --end 2025-12-31 --output output/

# Run backtest (MT5 data: 2010–2025, 94k bars)
PYTHONPATH=. python src/main.py --config config/default.yaml --data data/XAUUSD_H1_data_from_MT5_2010_2025.csv --start 2010-01-01 --end 2025-12-31 --output output/

# Run optimizer (recommended: Optuna + OOS target + auto WFA gating)
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --start 2010-01-01 --end 2020-12-31 --validate-start 2021-01-01 --validate-end 2023-12-31 --algo optuna --trials 500 --jobs 4 --fitness oos_composite --wf-mode auto --output output_optimize_auto_wf_v1/

# Run exhaustive search pipeline (6-phase: Sobol + Optuna + filter + cluster + holdout)
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --algo exhaustive --start 2010-01-01 --end 2023-12-31 --sobol-samples 8192 --tpe-seeds 8 --trials 500 --candidates 8 --jobs 8 --output output_exhaustive_v1/

# Cross-validation: train on Kaggle, validate on MT5
PYTHONPATH=. python src/optimize_cli.py --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv --start 2010-01-01 --end 2018-12-31 --validate-start 2019-01-01 --validate-end 2023-12-31 --algo optuna --trials 500 --jobs 4 --fitness oos_composite --wf-mode auto --output output_oos_kaggle_v1/

# Run all tests (241 tests)
python -m pytest tests/ -v

# Run fast tests only (skip slow optimizer/WFA integration tests)
python -m pytest tests/ -v -m "not slow"

# Run single test file
python -m pytest tests/test_strategy.py -v
```

## NOTES
- `config/default.yaml` is the **primary config** — canonical defaults live here AND in `src/config.py:DEFAULT_CONFIG`. The Python dict is the source of truth for defaults; the YAML documents them.
- **Two data sources available**: `data/XAUUSD_H1_data_from_kaggle_2004_2026.csv` (125k bars, 2004–2026, broader coverage) and `data/XAUUSD_H1_data_from_MT5_2010_2025.csv` (94k bars, 2010–2025, broker-native). Volume values are consistent between sources for the same bars. Use Kaggle for maximum date range, MT5 for broker-accurate tick data. Combine both for cross-validation (train on one, validate on the other).
- `--wf-mode auto` with `--fitness oos_composite` is the recommended one-step optimization workflow. Two-command workflows (grid then optuna separately) may produce inconsistent OOS results.
- `PYTHONPATH=.` is mandatory for all CLI commands. Without it, `src.` imports fail.
- macOS: optimization runs auto-enable `caffeinate -di` to prevent sleep.
- **Exhaustive search**: `--sobol-samples` should be a power of 2 for optimal Sobol sequence balance (8192, 16384). Use `--resume` for checkpoint recovery after interruption.
- **Config keys are nested**: `atr.sl_multiplier` NOT flat `atr_sl_multiplier`. All YAML output uses `optimizer.apply_params()` to produce correct nested structure.
- **`_evaluate_single()`**: Returns flat dict only (fitness, sharpe, etc.) — NOT the full `BacktestResult` object — to avoid RAM explosion from 93k-row equity curves in batch evaluation.
- **GPU acceleration** (macOS): MLX is the only viable option (`pip install mlx`), but PSAR/EMA serial loops make `indicators.py` unsuitable for GPU. Use `--gpu` flag placeholder only; real acceleration comes from `parallel_runner.py` multiprocessing.
- **No `__main__.py`**: `python -m src` does not work. Use `PYTHONPATH=. python src/main.py` instead.
- **scipy dependency gap**: README §2 lists `scipy` as a dependency but `requirements.txt` does not include it. `walk_forward.py` imports `scipy.stats` — add `scipy>=1.10.0` to `requirements.txt`.
- **`.ruff_cache/` exists without config**: Ruff has been run but no `.ruff.toml` or `[tool.ruff]` in `pyproject.toml`. Cache is safe to keep or delete.
