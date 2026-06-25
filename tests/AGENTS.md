# tests/ — Test Suite

**12 test files, 241 tests, pytest. 1:1 mapping to src/ modules.**

## STRUCTURE
```
tests/
├── test_optimizer.py          # 62 tests — optimizer engine
├── test_backtest.py           # 36 tests — backtest engine
├── test_strategy.py           # 35 tests — signal generation
├── test_config.py             # 30 tests — config loading & validation
├── test_indicators.py         # 22 tests — PSAR/MACD/ATR/EMA
├── test_walk_forward.py       # 13 tests — WFA metrics
├── test_reporting.py          # 13 tests — stats & charts
├── test_data_loader.py        # 8 tests — CSV loading
├── test_exhaustive_search.py  # 8 tests — Sobol + multi-seed Optuna
├── test_parallel_runner.py    # 6 tests — multiprocessing runner
├── test_anti_overfit.py       # 5 tests — 4-layer filter
├── test_integration.py        # 3 tests — end-to-end pipeline
└── __init__.py
```

## WHERE TO LOOK
| Pattern | Example | When to Use |
|---------|---------|-------------|
| `_make_cfg(**overrides)` | `_make_cfg(atr_sl_multiplier=2.0)` | Create config with overrides for test isolation |
| `_make_data(n, ...)` | `_make_data(200, seed=42)` | Synthetic OHLC arrays for deterministic tests |
| `_sig_long(idx, entry, sl, tp)` | `_sig_long(10, 100.0, 99.0, 101.0)` | Factory for long signal fixtures |
| `_sig_short(idx, entry, sl, tp)` | `_sig_short(10, 100.0, 101.0, 99.0)` | Factory for short signal fixtures |
| `_trade(...)` | `_trade(pnl=50.0)` | Factory for Trade objects in reporting/optimizer tests |
| `@pytest.mark.slow` | `@pytest.mark.slow` | Mark slow integration/Optuna tests |

## CONVENTIONS
- **Class-based**: Tests organized in `Test*` classes (e.g., `TestPSAR`, `TestBstExpiry`)
- **1:1 src mapping**: `test_<module>.py` → `src/<module>.py`
- **`from __future__ import annotations`** — in every test file
- **Deterministic**: Use `np.random.seed(42)` / `np.random.default_rng(42)` for reproducibility
- **Chinese docstrings** — class-level docstrings in Chinese, inline comments in English
- **`pytest.approx()` for floats** — never raw float equality
- **No shared `conftest.py`** — all fixtures and helpers are inline per test file
- **Inline factory helpers** — each file defines its own `_make_*` helpers rather than shared fixtures

## COMMANDS
```bash
# All tests (241)
python -m pytest tests/ -v

# Fast mode (skip slow — 229 tests)
python -m pytest tests/ -v -m "not slow"

# Slow tests only
python -m pytest tests/ -v -m "slow"

# Single file
python -m pytest tests/test_strategy.py -v

# Single test
python -m pytest tests/test_indicators.py::TestPSAR::test_psar_returns_array -v

# Collect only (list tests without running)
python -m pytest tests/ --collect-only -q
```

## NOTES
- **`test_backtest.py` and `test_optimizer.py` are >1000 LOC** — known; split by concern (trades/risk/execution) if growing further.
- **`test_integration.py`** contains a known ~1-2% balance drift assertion (see root AGENTS.md NOTES). Tests run against real CSV data from `data/`.
