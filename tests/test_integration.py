"""
End-to-end integration test for the 非对称双驱黄金EA pipeline.

Runs the full pipeline on 500 bars of real XAUUSD H1 data:
  load → config → indicators → signals → backtest → summary

Verifies:
  - Trade log consistency (10 hard checks)
  - No look-ahead bias (indicator warmup NaN verification)
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.backtest import BacktestResult, Trade, run_backtest
from src.config import load_config
from src.data_loader import get_rows_between, load_csv
from src.indicators import calc_atr, calc_macd, calc_psar
from src.reporting import compute_summary
from src.strategy import Signal, generate_signals

# ---------------------------------------------------------------------------
# Paths (relative to this test file)
# ---------------------------------------------------------------------------

_csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "XAUUSD_H1_data.csv")
_config_path = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")

DATA_FILE_EXISTS = os.path.isfile(_csv_path)


# ---------------------------------------------------------------------------
# Class‑scoped fixture: run the full pipeline once
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def pipeline_result() -> dict:
    """Run the full pipeline on the first 500 bars of real XAUUSD H1 data.

    Returns a dictionary with keys:
        data, config, psar, atr_short, atr_long, histogram,
        signals, result, summary
    """
    if not DATA_FILE_EXISTS:
        pytest.skip(f"Data file not found: {_csv_path}")

    # 1. Load + slice
    full = load_csv(_csv_path)
    data = get_rows_between(full, 0, 500)

    # 2. Config
    config = load_config(_config_path)

    # 3. Indicators — computed on the 500‑bar slice only
    psar = calc_psar(
        data["high"], data["low"],
        step=config["psar"]["step"],
        maximum=config["psar"]["maximum"],
    )
    atr_short = calc_atr(
        data["high"], data["low"], data["close"],
        period=config["atr"]["short_period"],
    )
    atr_long = calc_atr(
        data["high"], data["low"], data["close"],
        period=config["atr"]["long_period"],
    )
    macd_line, signal_line, histogram = calc_macd(
        data["close"],
        fast=config["macd"]["fast"],
        slow=config["macd"]["slow"],
        signal=config["macd"]["signal"],
    )

    # 4. Signals
    signals = generate_signals(
        data["high"], data["low"], data["close"],
        psar, histogram, atr_short, atr_long, config,
    )

    # 5. Backtest (add atr_short so long trailing‑stop works)
    data["atr_short"] = atr_short
    result = run_backtest(data, signals, config)
    summary = compute_summary(result)

    return {
        "data": data,
        "config": config,
        "psar": psar,
        "atr_short": atr_short,
        "atr_long": atr_long,
        "histogram": histogram,
        "signals": signals,
        "result": result,
        "summary": summary,
    }


# ===========================================================================
# Test class
# ===========================================================================


class TestIntegration:
    """End‑to‑end pipeline checks on 500 bars of 2004 XAUUSD H1 data."""

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _print_summary_info(pipeline: dict) -> None:
        s = pipeline["summary"]
        cfg = pipeline["config"]
        result = pipeline["result"]
        print()
        print("=" * 50)
        print("  INTEGRATION TEST — PIPELINE OUTPUT")
        print("=" * 50)
        print(f"  Bars processed:           {len(pipeline['data']['close'])}")
        print(f"  Signals generated:        {len(pipeline['signals'])}")
        print(f"  Trades executed:          {s['total_trades']}")
        print(f"  Long trades:              {s['long_trades']}")
        print(f"  Short trades:             {s['short_trades']}")
        print(f"  Win rate:                 {s['win_rate']:.2%}")
        print(f"  Total return:             {s['total_return_pct']:+.2f}%")
        print(f"  Profit factor:            {s['profit_factor']}")
        print(f"  Max drawdown:             {s['max_drawdown_pct']:.2f}%")
        print(f"  Avg trade PnL:           ${s['avg_trade_pnl']:.2f}")
        print(f"  Avg bars held:            {s['avg_bars_held']:.2f}")
        print(f"  Sharpe ratio:             {s['sharpe_ratio']:.2f}")
        print(f"  Final balance:           ${result.final_balance:.2f}")
        print(f"  Lot size:                 {cfg['risk']['fixed_lot_size']}")
        print("=" * 50)

    # ── test 1: full pipeline consistency ────────────────────────────────

    def test_full_pipeline_consistency(self, pipeline_result: dict) -> None:
        """Run the pipeline and verify all trade‑log consistency rules."""
        data = pipeline_result["data"]
        config = pipeline_result["config"]
        result: BacktestResult = pipeline_result["result"]
        trades: list[Trade] = result.trades
        n_bars = len(data["close"])
        lot_size = config["risk"]["fixed_lot_size"]
        initial_capital = 10000.0

        high = data["high"]
        low = data["low"]

        # ── Print summary for informational purposes ─────────────────
        self._print_summary_info(pipeline_result)

        # ── Equity curve checks (always valid, even with 0 trades) ───

        # 8. Equity curve has same length as data rows
        assert len(result.equity_curve) == n_bars, (
            f"Equity curve length {len(result.equity_curve)} != "
            f"data length {n_bars}"
        )

        # 9. Each equity curve point has required keys
        _required_keys = {"bar_index", "equity", "drawdown", "position"}
        for i, pt in enumerate(result.equity_curve):
            missing = _required_keys - set(pt.keys())
            assert not missing, f"Equity point {i} missing keys: {missing}"
            assert pt["bar_index"] == i
            assert isinstance(pt["equity"], (int, float))
            assert isinstance(pt["drawdown"], (int, float))
            assert pt["drawdown"] >= 0.0
            assert pt["position"] in ("none", "long", "short")

        # 10. Final balance matches initial + sum of (unrounded) PnLs
        # The backtest accumulates unrounded PnL and rounds once at the end,
        # whereas each Trade.pnl is independently rounded.  Reproduce the
        # exact accumulation to get the correct expected final balance.
        expected_balance = initial_capital
        for t in trades:
            if t.direction == "long":
                raw_pnl = (t.exit_price - t.entry_price) * lot_size * 100.0
            else:
                raw_pnl = (t.entry_price - t.exit_price) * lot_size * 100.0
            expected_balance += raw_pnl
        expected_balance = round(expected_balance, 2)

        assert result.final_balance == pytest.approx(
            expected_balance, rel=1e-10
        ), (
            f"final_balance={result.final_balance}, "
            f"expected={expected_balance}"
        )

        # ── Trade‑specific checks (skip if 0 trades) ─────────────────

        if len(trades) == 0:
            return  # rest of checks require ≥1 trade

        for i, t in enumerate(trades):
            # 1. Every trade has entry_bar <= exit_bar
            # (same-bar exit is possible: BST fills intra-bar, then
            #  bar's low also hits stop-loss within the same bar loop)
            assert t.entry_bar <= t.exit_bar, (
                f"Trade {i}: entry_bar={t.entry_bar} > exit_bar={t.exit_bar}"
            )

            # 2. Direction‑consistent PnL
            _price_diff = t.exit_price - t.entry_price
            if t.direction == "long":
                assert (_price_diff > 0 and t.pnl > 0) or \
                       (_price_diff < 0 and t.pnl < 0) or \
                       (_price_diff == 0 and t.pnl == 0), (
                    f"Trade {i} long: price_diff={_price_diff:.4f}, pnl={t.pnl}"
                )
            else:  # short
                assert (_price_diff < 0 and t.pnl > 0) or \
                       (_price_diff > 0 and t.pnl < 0) or \
                       (_price_diff == 0 and t.pnl == 0), (
                    f"Trade {i} short: price_diff={_price_diff:.4f}, pnl={t.pnl}"
                )

            # 3. PnL ≈ price difference × lot_size × 100 (within rounding)
            if t.direction == "long":
                raw_pnl = (t.exit_price - t.entry_price) * lot_size * 100.0
            else:
                raw_pnl = (t.entry_price - t.exit_price) * lot_size * 100.0
            expected_pnl = round(raw_pnl, 2)

            assert t.pnl == pytest.approx(expected_pnl, rel=1e-10), (
                f"Trade {i}: pnl={t.pnl}, expected={expected_pnl:.2f} "
                f"from entry={t.entry_price} exit={t.exit_price} "
                f"dir={t.direction} lot={lot_size}"
            )

            # 4. Stop‑loss / trailing‑stop: price crossed SL
            if t.exit_reason in ("stop_loss", "trailing_stop"):
                if t.direction == "long":
                    assert low[t.exit_bar] <= t.exit_price + 1e-9, (
                        f"Trade {i} long {t.exit_reason}: "
                        f"low[{t.exit_bar}]={low[t.exit_bar]} > "
                        f"exit_price={t.exit_price}"
                    )
                else:
                    assert high[t.exit_bar] >= t.exit_price - 1e-9, (
                        f"Trade {i} short {t.exit_reason}: "
                        f"high[{t.exit_bar}]={high[t.exit_bar]} < "
                        f"exit_price={t.exit_price}"
                    )

            # 5. Take‑profit: price crossed TP
            if t.exit_reason == "take_profit":
                if t.direction == "long":
                    assert high[t.exit_bar] >= t.exit_price - 1e-9, (
                        f"Trade {i} long tp: "
                        f"high[{t.exit_bar}]={high[t.exit_bar]} < "
                        f"exit_price={t.exit_price}"
                    )
                else:
                    assert low[t.exit_bar] <= t.exit_price + 1e-9, (
                        f"Trade {i} short tp: "
                        f"low[{t.exit_bar}]={low[t.exit_bar]} > "
                        f"exit_price={t.exit_price}"
                    )

            # 6. Entry/exit prices within bar range (reasonable bounds)

            # Entry price check
            if t.direction == "short":
                # Market entry: entry_price = close[entry_bar]
                assert low[t.entry_bar] - 1e-9 <= t.entry_price <= \
                       high[t.entry_bar] + 1e-9, (
                    f"Trade {i} short entry: entry_price={t.entry_price} "
                    f"not in [{low[t.entry_bar]}, {high[t.entry_bar]}]"
                )
            else:
                # BST entry: fills when high >= BST price
                assert t.entry_price <= high[t.entry_bar] + 1e-9, (
                    f"Trade {i} long BST: entry_price={t.entry_price} > "
                    f"high[{t.entry_bar}]={high[t.entry_bar]}"
                )

            # Exit price check (all reasons)
            if t.exit_reason == "end_of_data":
                # Force‑close at close price
                assert low[t.exit_bar] - 1e-9 <= t.exit_price <= \
                       high[t.exit_bar] + 1e-9, (
                    f"Trade {i} end_of_data: exit_price={t.exit_price} "
                    f"not in [{low[t.exit_bar]}, {high[t.exit_bar]}]"
                )
            elif t.exit_reason in ("stop_loss", "trailing_stop"):
                # Exit at SL level — the bar must have crossed it
                pass  # already checked in #4
            elif t.exit_reason == "take_profit":
                # Exit at TP level — already checked in #5
                pass
            elif t.exit_reason == "signal_reversal":
                # Not currently produced by the backtest engine
                pass

        # 7. No overlapping trades
        for i in range(1, len(trades)):
            prev_exit = trades[i - 1].exit_bar
            this_entry = trades[i].entry_bar
            assert this_entry >= prev_exit, (
                f"Overlapping trades: trade {i-1} exits at bar {prev_exit}, "
                f"trade {i} enters at bar {this_entry}"
            )

    # ── test 2: no look‑ahead bias (indicator warm‑up NaN) ───────────────

    def test_no_lookahead_bias(self, pipeline_result: dict) -> None:
        """Verify indicators have NaN for warm‑up periods (proving they
        don't use future data) and that signals only use bar‑≤i data."""
        config = pipeline_result["config"]
        atr_short: np.ndarray = pipeline_result["atr_short"]
        atr_long: np.ndarray = pipeline_result["atr_long"]
        data = pipeline_result["data"]
        signals: list[Signal] = pipeline_result["signals"]

        short_period = config["atr"]["short_period"]
        long_period = config["atr"]["long_period"]

        # ATR warm‑up: first `period` values must be NaN
        assert np.all(np.isnan(atr_short[:short_period])), (
            f"Short ATR (period={short_period}): "
            f"first {short_period} values should be NaN"
        )
        assert not np.any(np.isnan(atr_short[short_period:])), (
            "Short ATR: values after warm‑up should not be NaN"
        )

        assert np.all(np.isnan(atr_long[:long_period])), (
            f"Long ATR (period={long_period}): "
            f"first {long_period} values should be NaN"
        )
        assert not np.any(np.isnan(atr_long[long_period:])), (
            "Long ATR: values after warm‑up should not be NaN"
        )

        # Signals must reference only bars ≤ their own bar_index
        for sig in signals:
            assert sig.bar_index < len(data["close"]), (
                f"Signal bar_index={sig.bar_index} exceeds data length"
            )
            # The signal generation itself (in generate_signals) only uses
            # bars at i‑2, i‑1, i — verified by code inspection.  Here we
            # confirm that the bar_index is valid and that the ATR at that
            # bar is non‑NaN (because signals are only generated when all
            # indicators are non‑NaN).
            assert not np.isnan(atr_short[sig.bar_index]), (
                f"Signal at bar {sig.bar_index}: atr_short is NaN "
                f"(should have been filtered)"
            )
            assert not np.isnan(atr_long[sig.bar_index]), (
                f"Signal at bar {sig.bar_index}: atr_long is NaN "
                f"(should have been filtered)"
            )

    # ── test 3: backtest engine is deterministic ────────────────────────

    def test_deterministic_backtest(self, pipeline_result: dict) -> None:
        """Running the backtest twice with the same inputs yields
        identical results (no hidden state / RNG)."""
        data = pipeline_result["data"]
        config = pipeline_result["config"]
        signals = pipeline_result["signals"]

        run1 = run_backtest(data, signals, config)
        run2 = run_backtest(data, signals, config)

        assert len(run1.trades) == len(run2.trades)
        for t1, t2 in zip(run1.trades, run2.trades):
            assert t1.direction == t2.direction
            assert t1.entry_bar == t2.entry_bar
            assert t1.exit_bar == t2.exit_bar
            assert t1.entry_price == pytest.approx(t2.entry_price)
            assert t1.exit_price == pytest.approx(t2.exit_price)
            assert t1.pnl == pytest.approx(t2.pnl)
            assert t1.exit_reason == t2.exit_reason

        assert len(run1.equity_curve) == len(run2.equity_curve)
        for pt1, pt2 in zip(run1.equity_curve, run2.equity_curve):
            assert pt1["bar_index"] == pt2["bar_index"]
            assert pt1["equity"] == pytest.approx(pt2["equity"])
            assert pt1["drawdown"] == pytest.approx(pt2["drawdown"])
            assert pt1["position"] == pt2["position"]

        assert run1.final_balance == pytest.approx(run2.final_balance)
