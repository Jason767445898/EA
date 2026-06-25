# src/ — Backtest Engine & Optimization Pipeline

**14 Python modules. Pure NumPy + Pandas. Zero framework dependency.**

## STRUCTURE
```
src/
├── main.py               # Backtest CLI entry (argparse → load → compute → backtest → report)
├── config.py              # YAML loader + DEFAULT_CONFIG + validation
├── data_loader.py          # CSV loading, date filtering
├── indicators.py           # PSAR, MACD, ATR, EMA — PURE NUMPY (no pandas)
├── strategy.py             # Asymmetric entry signals (long Buy Stop, short market)
├── backtest.py             # Per-bar simulation engine (orders, SL/TP, trailing, execution costs)
├── reporting.py            # Summary stats, CSV export, equity curve (matplotlib)
├── optimizer.py            # Grid search, Optuna TPE, scoring, result ranking
├── optimize_cli.py         # CLI for grid/optuna/exhaustive optimization modes
├── walk_forward.py         # WFA: WFE, DSR, PSR, parameter stability, bootstrap CI
├── exhaustive_search.py    # Sobol low-discrepancy sampling + multi-seed Optuna TPE
├── parallel_runner.py      # Multiprocessing batch backtest evaluator
├── anti_overfit.py         # 4-layer filter (OOS gate → WFA → stability → DSR) + Ward clustering
└── __init__.py
```

## WHERE TO LOOK
| Module | Purpose | Key Exports |
|--------|---------|-------------|
| `main.py` | Single backtest CLI | `main()`, `parse_args()` |
| `config.py` | Config loading | `load_config()`, `DEFAULT_CONFIG`, `_deep_merge()` |
| `data_loader.py` | CSV I/O | `load_csv()`, `filter_dates()` |
| `indicators.py` | Technical indicators | `calc_psar()`, `calc_atr()`, `calc_macd()`, `calc_ema()` |
| `strategy.py` | Signal generation | `generate_signals()`, `calc_long_trailing_stop()`, `calc_short_trailing_stop()` |
| `backtest.py` | Simulation engine | `run_backtest()`, `Trade`, `BacktestResult` |
| `reporting.py` | Output generation | `compute_summary()`, `plot_equity()`, `generate_trade_csv()` |
| `optimizer.py` | Optimization core | `ParamSpec`, `evaluate_trial()`, `score_trial()`, `run_grid_search()` |
| `optimize_cli.py` | Optimization CLI | `run_exhaustive_pipeline()`, `parse_args()` |
| `walk_forward.py` | Overfit validation | `WalkForwardConfig`, `run_walk_forward()`, `compute_dsr()` |
| `exhaustive_search.py` | Exhaustive pipeline | `generate_sobol_vectors()`, `run_multi_seed_optuna()` |
| `parallel_runner.py` | Parallel execution | `BatchBacktestRunner` |
| `anti_overfit.py` | Candidate filtering | `apply_anti_overfit_filter()`, `select_diverse_candidates()` |

## CONVENTIONS
- **`from __future__ import annotations`** — every module, first non-docstring line
- **Pure NumPy in `indicators.py` and `strategy.py`** — zero pandas imports; use `np.ndarray` only
- **Chinese docstrings + English code** — docstrings in Chinese, everything else in English
- **All params from `config` dict** — no hardcoded magic numbers; read from config
- **No look-ahead bias** — signals use only `data[:i+1]` when computing at bar `i`
- **`PYTHONPATH=.` for imports** — all internal imports use `src.` prefix
- **~250 LOC target per module** — 4 files exceed this (optimizer 1721, optimize_cli 1081, walk_forward 900, backtest 503); known debt

## ANTI-PATTERNS
- **NO pandas in `indicators.py` or `strategy.py`** — breaks the pure NumPy contract
- **NO `bar[i+1]` in signal generation** — look-ahead is a hard bug
- **NO merging long/short signal logic** — the asymmetry (`_generate_short_signals_psar` separate from `generate_signals`) is by design
- **NO hardcoded parameters** — use `DEFAULT_CONFIG` or YAML; expose every tunable value

## NOTES
- **Duplicated param mapping**: `_apply_params()`, `_apply_config_params()`, `_apply_and_copy_config()` exist in 3 files. Consolidate into `config.py` when touching any of them.
- **`optimizer.py` (1721 LOC)**: The largest module. Split points: extract `IndicatorCache` and evaluation pipeline into separate modules if growing further.
- **`optimize_cli.py` (1081 LOC, 0 classes)**: Procedural monolith. The 6-phase exhaustive pipeline is the 237-line `_run_exhaustive_pipeline()`. Consider extracting phases into a `pipeline/` subpackage.
