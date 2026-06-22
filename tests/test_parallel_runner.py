"""Tests for src/parallel_runner.py"""
from __future__ import annotations
import copy
import numpy as np
from src.config import DEFAULT_CONFIG
from src.parallel_runner import BatchBacktestRunner


def _make_data(n_bars: int = 200) -> dict[str, np.ndarray]:
    """Generate synthetic OHLC data for testing."""
    rng = np.random.default_rng(42)
    close = 2000 + np.cumsum(rng.normal(0, 5, n_bars))
    high = close + np.abs(rng.normal(0, 3, n_bars))
    low = close - np.abs(rng.normal(0, 3, n_bars))
    open_ = close - rng.normal(0, 2, n_bars)
    dates = np.array(["2020-01-01"], dtype="datetime64[D]") + np.arange(n_bars, dtype="timedelta64[h]")
    return {"date": dates, "open": open_, "high": high, "low": low, "close": close}


def _make_cfg(**overrides) -> dict:
    """Deep-copy DEFAULT_CONFIG with overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in overrides.items():
        cfg[k] = v
    return cfg


def _make_param_sets(n: int = 10) -> list[dict]:
    """Generate n random param sets for testing."""
    rng = np.random.default_rng(42)
    param_sets = []
    for _ in range(n):
        params = {
            "atr.sl_multiplier": float(rng.uniform(1.0, 2.0)),
            "atr.tp_multiplier": float(rng.uniform(2.0, 4.0)),
            "psar.step": float(rng.uniform(0.01, 0.03)),
            "psar.maximum": float(rng.uniform(0.2, 0.4)),
            "risk.short_fixed_trail_points": int(rng.integers(100, 300)),
        }
        param_sets.append(params)
    return param_sets


class TestBatchBacktestRunner:
    """Tests for BatchBacktestRunner."""

    def test_initialization_default_jobs(self):
        """Runner initializes with default n_jobs=None (all cores)."""
        runner = BatchBacktestRunner()
        assert runner.n_jobs is None or runner.n_jobs > 0

    def test_initialization_explicit_jobs(self):
        """Runner respects explicit n_jobs parameter."""
        runner = BatchBacktestRunner(n_jobs=2)
        assert runner.n_jobs == 2

    def test_evaluate_batch_returns_correct_count(self):
        """evaluate_batch returns one result per input param set."""
        data = _make_data(200)
        cfg = _make_cfg()
        param_sets = _make_param_sets(5)
        runner = BatchBacktestRunner(n_jobs=2)
        results = runner.evaluate_batch(param_sets, data, cfg)
        assert len(results) == 5

    def test_evaluate_batch_results_have_required_keys(self):
        """Each result dict contains expected metric keys."""
        data = _make_data(200)
        cfg = _make_cfg()
        param_sets = _make_param_sets(3)
        runner = BatchBacktestRunner(n_jobs=2)
        results = runner.evaluate_batch(param_sets, data, cfg)
        for r in results:
            assert "params" in r
            assert "sharpe" in r or "fitness" in r or "error" in r

    def test_evaluate_batch_empty_input(self):
        """Empty param_sets returns empty list."""
        runner = BatchBacktestRunner()
        results = runner.evaluate_batch([], _make_data(100), _make_cfg())
        assert results == []

    def test_evaluate_batch_single_job(self):
        """Works with n_jobs=1 (sequential fallback)."""
        data = _make_data(200)
        cfg = _make_cfg()
        param_sets = _make_param_sets(2)
        runner = BatchBacktestRunner(n_jobs=1)
        results = runner.evaluate_batch(param_sets, data, cfg)
        assert len(results) == 2
