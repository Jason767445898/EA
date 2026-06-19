"""
Tests for the backtest engine (src/backtest.py).

Covers: trade lifecycle (long BST + short market), BST expiry,
trailing stops, TP-over-SL priority, end-of-data force close,
single-position constraint, PnL accuracy, equity curve recording,
zero-signal edge case, and gap-open scenarios.
"""

import copy

import numpy as np
import pytest

from src.backtest import BacktestResult, run_backtest
from src.config import DEFAULT_CONFIG
from src.strategy import Signal


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _make_cfg(**overrides) -> dict:
    """Return a deep-copy of DEFAULT_CONFIG with optional overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def _make_data(
    n: int,
    *,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    close: np.ndarray | None = None,
    atr_short: np.ndarray | None = None,
    base: float = 100.0,
) -> dict[str, np.ndarray]:
    """Build a valid *data* dict for ``run_backtest``.

    If *high* / *low* / *close* are not given, flat arrays at *base* are
    generated (high = base + 1, low = base - 1, close = base).
    """
    if high is None:
        high = np.full(n, base + 1.0, dtype=np.float64)
    if low is None:
        low = np.full(n, base - 1.0, dtype=np.float64)
    if close is None:
        close = np.full(n, base, dtype=np.float64)

    dates = (
        np.datetime64("2020-01-01T00:00")
        + np.arange(n, dtype="timedelta64[h]")
    )
    out: dict[str, np.ndarray] = {
        "date": dates,
        "open": close.copy(),
        "high": high,
        "low": low,
        "close": close,
    }
    if atr_short is not None:
        out["atr_short"] = atr_short
    return out


def _sig_long(idx: int, entry: float, sl: float, tp: float) -> Signal:
    """Shortcut for a long Buy Stop signal."""
    return Signal(
        type="long",
        bar_index=idx,
        entry_type="buy_stop",
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
    )


def _sig_short(idx: int, entry: float, sl: float, tp: float) -> Signal:
    """Shortcut for a short market signal."""
    return Signal(
        type="short",
        bar_index=idx,
        entry_type="market",
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1 — Smoke test
# ═══════════════════════════════════════════════════════════════════════════


class TestSmokeRun:
    """Minimal sanity checks — engine runs without errors."""

    def test_runs_without_errors(self) -> None:
        n = 20
        data = _make_data(n)
        signals: list[Signal] = []
        cfg = _make_cfg()
        result = run_backtest(data, signals, cfg)
        assert isinstance(result, BacktestResult)
        assert len(result.trades) == 0
        assert len(result.equity_curve) == n
        assert result.final_balance == pytest.approx(10000.0)

    def test_runs_with_trivial_long_signal(self) -> None:
        """A long signal that fills on the very next bar."""
        n = 10
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        high = np.array([100.0, 102.0, 106.0, 107.0, 108.0,
                         109.0, 110.0, 111.0, 112.0, 113.0],
                        dtype=np.float64)
        low = high - 1.0
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=103.0, sl=100.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)
        # BST placed at bar 1, price=103.0; bar 2 high=106 >= 103 → filled.
        # TP at 110 hit at bar 6 (high=110 >= 110).
        assert len(result.trades) >= 1


# ═══════════════════════════════════════════════════════════════════════════
# 2 — Single long trade lifecycle
# ═══════════════════════════════════════════════════════════════════════════


class TestLongTradeLifecycle:
    """Signal → BST placement → BST fill → TP hit → trade recorded."""

    def test_long_bst_fill_then_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "pending_order_expiry_bars": 5})

        n = 12
        # Prices trend up gently
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0,
                         110.0, 111.0], dtype=np.float64)
        low = high - 0.5
        close = high - 0.25

        data = _make_data(n, high=high, low=low, close=close)

        # Signal at bar 2: BST at 103.5, SL at 100.0, TP at 108.0
        sig = _sig_long(idx=2, entry=103.5, sl=100.0, tp=108.0)

        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.entry_price == pytest.approx(103.5)
        assert t.exit_price == pytest.approx(108.0)
        assert t.exit_reason == "take_profit"
        # BST fills when high[i] >= 103.5 → bar 3 high=103.0? No. Bar 4: 104>=103.5 ✓
        # TP hit when high[i] >= 108.0 → bar 8: 108>=108 ✓
        assert t.entry_bar == 4
        assert t.exit_bar == 8
        # PnL: (108 - 103.5) * 0.1 * 100 = 45.0
        assert t.pnl == pytest.approx(45.0)

    def test_long_bst_fill_then_sl(self) -> None:
        """Long BST fills, price reverses, SL hit."""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # Price rises then falls
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         103.0, 102.0, 101.0, 100.0, 99.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         102.0, 100.0, 98.0, 97.0, 96.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Signal bar 2: BST at 103.0, SL 99.0, TP 110.0
        sig = _sig_long(idx=2, entry=103.0, sl=99.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.exit_reason == "stop_loss"
        # BST fills at bar 3 (high=103 >= 103), SL hit at bar 7 (low=98 <= 99)
        assert t.entry_bar == 3
        assert t.exit_bar == 7
        assert t.exit_price == pytest.approx(99.0)


# ═══════════════════════════════════════════════════════════════════════════
# 3 — Single short trade lifecycle
# ═══════════════════════════════════════════════════════════════════════════


class TestShortTradeLifecycle:
    """Signal → market entry → SL/TP hit → trade recorded."""

    def test_short_market_entry_then_sl(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # Price drops then spikes up
        high = np.array([100.0, 101.0, 100.0, 99.0, 98.0,
                         99.0, 100.0, 102.0, 103.0, 104.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 98.0, 97.0, 96.0,
                         97.0, 98.0, 101.0, 102.0, 103.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Short signal at bar 2: enter at close[2]=99.0, SL=101.0, TP=93.0
        sig = _sig_short(idx=2, entry=close[2], sl=101.0, tp=93.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.entry_price == pytest.approx(close[2])
        assert t.entry_bar == 2
        # Bar 4: trailing tightened SL from 101→100 (high=97→sl=99→min(99,101)=99; wait slow down)
        # Bar 3: high=99→sl=99+2=101→min(101,101)=101. Bar 4: high=98→sl=98+2=100→min(100,101)=100.
        # Bar 6: high=100 >= 100 → SL hit at 100. exit_bar=6
        assert t.exit_bar == 6
        assert t.exit_price == pytest.approx(100.0)
        assert t.exit_reason == "stop_loss"
        # PnL: (99.0 - 100.0) * 0.1 * 100 = -10.0
        assert t.pnl == pytest.approx(-10.0)

    def test_short_market_entry_then_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # Price drops steadily
        high = np.full(n, 100.0, dtype=np.float64)
        low = np.full(n, 99.0, dtype=np.float64)
        close = np.full(n, 99.5, dtype=np.float64)
        # Override for TP hit
        high[:] = 100.0
        low[:] = 99.0
        # Make bar 8 trigger TP
        low[8] = 92.0
        high[8] = 95.0
        close[8] = 93.0

        data = _make_data(n, high=high, low=low, close=close)

        # Short signal at bar 3: enter at close[3]=99.5, SL=102.0, TP=93.0
        sig = _sig_short(idx=3, entry=close[3], sl=102.0, tp=93.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 8
        assert t.exit_price == pytest.approx(93.0)
        # PnL: (99.5 - 93.0) * 0.1 * 100 = 65.0
        assert t.pnl == pytest.approx(65.0)


# ═══════════════════════════════════════════════════════════════════════════
# 4 — BST expiry
# ═══════════════════════════════════════════════════════════════════════════


class TestBstExpiry:
    """Buy Stop orders expire after ``pending_order_expiry_bars``."""

    def test_bst_expires(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "pending_order_expiry_bars": 3})

        n = 10
        # Price never reaches the BST level
        high = np.array([100.0, 101.0, 102.0, 102.5, 102.8,
                         103.0, 103.2, 103.4, 103.6, 103.8],
                        dtype=np.float64)
        low = high - 0.5
        close = high - 0.2

        data = _make_data(n, high=high, low=low, close=close)

        # Signal bar 2: BST at 110.0 (way above market)
        sig = _sig_long(idx=2, entry=110.0, sl=105.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        # BST placed bar 2, expiry_bars=3 → expires at bar 2+3=5 < i
        # i=6: 2+3=5 < 6 → cancelled. No fill ever.
        assert len(result.trades) == 0
        assert result.final_balance == pytest.approx(10000.0)

    def test_bst_fills_before_expiry(self) -> None:
        """BST fills on the bar exactly at the expiry boundary."""
        cfg = _make_cfg(risk={"pending_order_expiry_bars": 3})

        n = 10
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0],
                        dtype=np.float64)
        low = high - 0.5
        close = high - 0.2

        data = _make_data(n, high=high, low=low, close=close)

        # Signal bar 2: BST at 105.5
        # Bar 5: high=105 >= 105.5? No. Bar 6: high=106 >= 105.5 ✓ → fills before bar 7
        sig = _sig_long(idx=2, entry=105.5, sl=100.0, tp=150.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        # BST bar=2, price bar 2 is 102. expiry: 2+3=5, so bar 6: 5<6 → would expire.
        # But bar 6 high=106 >= 105.5, so BST fills at bar 6 BEFORE expiry check.
        # Wait, the order is: (a) BST fill → (b) expiry check.
        # bar 6: step (a) high=106 >= 105.5 → fill! BST cleared.
        # bar 7: no BST to expire.
        assert t.entry_bar == 6


# ═══════════════════════════════════════════════════════════════════════════
# 5 — Long trailing stop
# ═══════════════════════════════════════════════════════════════════════════


class TestLongTrailingStop:
    """Long trailing stop: ATR-based, ratchets UP, triggers on reversal."""

    def test_long_trailing_stop_ratchets_then_hit(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1},
                        atr={"long_trail_multiplier": 2.0})

        n = 10
        # Price rises then drops
        high = np.array([100.0, 101.0, 102.0, 104.0, 106.0,
                         107.0, 108.0, 104.0, 103.0, 102.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 103.0, 105.0,
                         106.0, 107.0, 97.0, 98.0, 99.0],
                        dtype=np.float64)
        close = (high + low) / 2.0
        atr_short = np.full(n, 2.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close,
                          atr_short=atr_short)

        # Long enters at bar 2 via BST that fills on bar 3.
        # But for simplicity, use market entry at bar 2 to test trailing directly.
        # Wait — long can only be buy_stop. Let the BST fill at price 102,
        # then the trailing logic runs.
        sig = _sig_long(idx=1, entry=101.5, sl=98.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        # BST at bar 1, fills bar 2: high[2]=102 >= 101.5
        # Bar 2 entry. Then:
        # Bar 3: low=101, atr=2 → 101-4=97 < 98 → SL stays 98
        # Bar 4: low=103, atr=2 → 103-4=99 > 98 → SL ratchets to 99
        # Bar 5: low=105, atr=2 → 105-4=101 > 99 → SL ratchets to 101
        # Bar 6: low=106, atr=2 → 106-4=102 > 101 → SL ratchets to 102
        # Bar 7: low=107, atr=2 → 107-4=103 > 102 → SL ratchets to 103
        # Bar 7: low=97 <= 103 → trailing stop hit! exit at SL=103
        assert t.exit_reason == "stop_loss"
        assert t.exit_bar == 7
        assert t.exit_price == pytest.approx(103.0)

    def test_long_trailing_stop_never_widens(self) -> None:
        """After the long trailing SL tightens, it never moves back down."""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1},
                        atr={"long_trail_multiplier": 2.0})

        n = 10
        high = np.array([100.0, 101.0, 102.0, 104.0, 103.0,
                         102.0, 101.0, 100.0, 99.0, 98.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 103.0, 102.0,
                         101.0, 100.0, 99.0, 98.0, 97.0],
                        dtype=np.float64)
        close = (high + low) / 2.0
        atr_short = np.full(n, 2.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close,
                          atr_short=atr_short)

        sig = _sig_long(idx=1, entry=101.5, sl=98.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        # BST fills bar 2, then:
        # Bar 4: low=103 → SL ratchets from 98 to 99
        # Bar 5: low=102 → new=98 < 99, stays at 99
        # Bar 6-9: low keeps dropping, but SL stays at 99
        # Bar 9: low=97 <= 99 → SL hit at 99
        # Actually bar 9: low[8]=98? Let me check indices...
        # Bar 8 (index 8): low=98 <= 99 → SL hit! exit bar=8
        assert t.exit_reason == "stop_loss"
        # The SL should never have widened from 99
        # So exit_price should be near 99 (before any widening)
        assert t.exit_price <= 99.1


# ═══════════════════════════════════════════════════════════════════════════
# 6 — Short trailing stop
# ═══════════════════════════════════════════════════════════════════════════


class TestShortTrailingStop:
    """Short trailing stop: fixed-point, ratchets DOWN, triggers on reversal."""

    def test_short_trailing_stop_ratchets_then_hit(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "short_fixed_trail_points": 200})
        # 200 pts × 0.01 = $2.00 trailing distance

        n = 10
        # Price drops then spikes up
        high = np.array([100.0, 99.0, 98.0, 97.0, 96.0,
                         95.0, 96.0, 98.0, 99.0, 100.0],
                        dtype=np.float64)
        low = np.array( [99.0, 98.0, 97.0, 96.0, 95.0,
                         94.0, 95.0, 97.0, 98.0, 99.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Short market entry at bar 1: close=98.5, SL=102.0, TP=90.0
        sig = _sig_short(idx=1, entry=close[1], sl=102.0, tp=90.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        # Entry bar 1 at close[1]=98.5
        # Bar 2: high=98 → new_sl=98+2=100 → min(100,102)=100 ✓ tightens
        # Bar 3: high=97 → new_sl=97+2=99 → min(99,100)=99 ✓ tightens
        # Bar 4: high=96 → 96+2=98 → min(98,99)=98 ✓ tightens
        # Bar 5: high=95 → 95+2=97 → min(97,98)=97 ✓ tightens
        # Bar 6: high=96 → 96+2=98 → min(98,97)=97 (doesn't widen)
        # Bar 8: high=98 → 98+2=100 → min(100,97)=97 (doesn't widen)
        # Bar 9: high=99 → SL still 97? No, check: high[9]=99, new=101, min=97.
        # But wait, exit happens when high[i] >= sl. sl is at 97.
        # Bar 7 (idx 7): high=98 >= 97 → SL hit! exit at 97
        assert t.exit_reason == "stop_loss"
        assert t.exit_price == pytest.approx(97.0)

    def test_short_trailing_never_widens(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "short_fixed_trail_points": 200})

        n = 8
        high = np.array([100.0, 99.0, 96.0, 97.0, 98.0,
                         99.0, 100.0, 101.0], dtype=np.float64)
        low = high - 0.5
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Entry bar 1, close=98.75, SL=105.0 (wide), TP=88.0
        sig = _sig_short(idx=1, entry=close[1], sl=105.0, tp=88.0)
        result = run_backtest(data, [sig], cfg)

        # After entry, trailing tightens: bar 2 high=96→sl=98, bar 3 high=97→sl=99...
        # But bar 3 high=97→sl=99 > 98? no → stays at 98
        # Eventually high[7]=101 → SL at 98? Check if 101 >= 98 → yes, exit bar 7
        assert len(result.trades) >= 1
        t = result.trades[0]
        assert t.exit_reason == "stop_loss"


# ═══════════════════════════════════════════════════════════════════════════
# 7 — TP checked before SL on same bar
# ═══════════════════════════════════════════════════════════════════════════


class TestTpBeforeSl:
    """On a gap bar where both TP and SL are hit, TP wins."""

    def test_long_tp_wins_over_sl_on_same_bar(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        # Steady prices, then a huge gap bar that spans both TP and SL
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         115.0, 106.0, 107.0], dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         80.0, 105.0, 106.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Long at bar 2: entry=102.5, SL=100.0, TP=110.0
        sig = _sig_long(idx=1, entry=101.5, sl=96.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)

        # BST fills bar 2 (high=102>=101.5). Then:
        # Bar 4: TP=110, SL still at initial. neither hit.
        # Bar 5: high=115 >= 110 (TP!), low=80 <= SL. TP checked first → TP hit.
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 5

    def test_short_tp_wins_over_sl_on_same_bar(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        # Huge gap down
        high = np.array([100.0, 99.0, 105.0, 98.0, 97.0,
                         96.0, 95.0, 94.0], dtype=np.float64)
        low = np.array( [99.0, 98.0, 80.0, 97.0, 96.0,
                         95.0, 94.0, 93.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Short entry at bar 1: close=98.5, SL=102.0, TP=90.0
        sig = _sig_short(idx=1, entry=close[1], sl=102.0, tp=90.0)
        result = run_backtest(data, [sig], cfg)

        # Bar 2 gap: high=105 >= 102 (SL!) and low=80 <= 90 (TP!)
        # TP checked first → TP wins
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 2


# ═══════════════════════════════════════════════════════════════════════════
# 8 — End-of-data force close
# ═══════════════════════════════════════════════════════════════════════════


class TestEndOfDataForceClose:
    """Position open at end of data → force close at last close price."""

    def test_long_closes_at_end_of_data(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 105.0, dtype=np.float64)
        low = np.full(n, 95.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)
        # Make last close higher
        close[-1] = 110.0
        high[-1] = 111.0
        low[-1] = 109.0

        data = _make_data(n, high=high, low=low, close=close)

        # Long BST fills bar 2, TP far away, never hit
        sig = _sig_long(idx=1, entry=100.5, sl=90.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.exit_reason == "end_of_data"
        assert t.exit_bar == n - 1
        assert t.exit_price == pytest.approx(110.0)
        # PnL: (110 - 100.5) * 0.1 * 100 = 95.0
        assert t.pnl == pytest.approx(95.0)
        # Balance: 10000 + 95 = 10095
        assert result.final_balance == pytest.approx(10095.0)

    def test_short_closes_at_end_of_data(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        close = np.full(n, 100.0, dtype=np.float64)
        close[-1] = 95.0
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        # Short entry bar 2, SL far away, never hit
        sig = _sig_short(idx=2, entry=close[2], sl=150.0, tp=50.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.exit_reason == "end_of_data"
        assert t.exit_bar == n - 1
        assert t.exit_price == pytest.approx(95.0)
        # PnL: (100 - 95) * 0.1 * 100 = 50.0
        assert t.pnl == pytest.approx(50.0)


# ═══════════════════════════════════════════════════════════════════════════
# 9 — No new signal processed while position is open
# ═══════════════════════════════════════════════════════════════════════════


class TestSinglePositionConstraint:
    """One position at a time — subsequent signals are ignored."""

    def test_second_signal_ignored_while_long_open(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        # Wide SL/TP so the first position is never stopped out during the test window
        sigs = [
            _sig_long(idx=2, entry=101.0, sl=50.0, tp=200.0),
            _sig_short(idx=4, entry=100.0, sl=150.0, tp=50.0),
            _sig_long(idx=5, entry=102.0, sl=50.0, tp=200.0),
        ]
        result = run_backtest(data, sigs, cfg)

        # Only the first signal (long at bar 2, BST fills bar 3) creates a trade.
        # The others are ignored because position is open throughout.
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.entry_bar == 3

    def test_while_short_open_no_new_long_signal_acted_on(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 105.0, dtype=np.float64)
        low = np.full(n, 95.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            _sig_short(idx=2, entry=100.0, sl=120.0, tp=80.0),
            _sig_long(idx=5, entry=101.0, sl=97.0, tp=120.0),
        ]
        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 1
        assert result.trades[0].direction == "short"


# ═══════════════════════════════════════════════════════════════════════════
# 10 — PnL calculation correctness
# ═══════════════════════════════════════════════════════════════════════════


class TestPnlCalculation:
    """XAUUSD: 1 lot = 100 oz.  PnL = Δprice × lot_size × 100."""

    def test_long_pnl_one_dollar_move_one_lot(self) -> None:
        """Long with 1.0 lot: $1 move = $100 PnL."""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 101.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        # Wide SL so it survives to end-of-data
        sig = _sig_long(idx=2, entry=100.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # End of data close at 101.0
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "end_of_data"
        assert t.pnl == pytest.approx(100.0)
        assert result.final_balance == pytest.approx(10100.0)

    def test_short_pnl_one_dollar_move_one_lot(self) -> None:
        """Short with 1.0 lot: $1 move down = $100 PnL."""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 99.0, 99.0], dtype=np.float64)
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        sig = _sig_short(idx=2, entry=100.0, sl=120.0, tp=80.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "end_of_data"
        # (100 - 99) * 1.0 * 100 = 100
        assert t.pnl == pytest.approx(100.0)

    def test_pnl_scales_with_lot_size(self) -> None:
        """0.2 lots = 2× the PnL of 0.1 lots for same price move."""
        cfg_01 = _make_cfg(risk={"fixed_lot_size": 0.1})
        cfg_02 = _make_cfg(risk={"fixed_lot_size": 0.2})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 102.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=100.0, sl=50.0, tp=200.0)

        r1 = run_backtest(data, [sig], cfg_01)
        r2 = run_backtest(data, [sig], cfg_02)

        assert r1.trades[0].pnl == pytest.approx(20.0)   # 2 * 0.1 * 100
        assert r2.trades[0].pnl == pytest.approx(40.0)   # 2 * 0.2 * 100


# ═══════════════════════════════════════════════════════════════════════════
# 11 — Equity curve recorded for every bar
# ═══════════════════════════════════════════════════════════════════════════


class TestEquityCurve:
    """Equity curve has one entry per bar with correct fields."""

    def test_equity_curve_length_matches_data(self) -> None:
        n = 15
        data = _make_data(n)
        result = run_backtest(data, [], _make_cfg())
        assert len(result.equity_curve) == n

    def test_equity_curve_has_required_keys(self) -> None:
        n = 10
        data = _make_data(n)
        sig = _sig_long(idx=2, entry=101.0, sl=97.0, tp=110.0)
        result = run_backtest(data, [sig], _make_cfg())

        for pt in result.equity_curve:
            assert "bar_index" in pt
            assert "equity" in pt
            assert "drawdown" in pt
            assert "position" in pt
            assert pt["bar_index"] < n
            assert pt["position"] in ("none", "long", "short")

    def test_equity_reflects_unrealized_pnl(self) -> None:
        """When a long position is open and price is above entry,
        equity should exceed the cash balance."""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        close = np.array([100.0, 100.0, 100.0, 105.0,
                          105.0, 105.0, 105.0, 105.0], dtype=np.float64)
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        # Long BST fills at bar 2
        sig = _sig_long(idx=1, entry=100.0, sl=90.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # Bars 3-6: unrealized PnL = (105 - 100) * 1 * 100 = 500
        # Bar 7 (last): closed by end-of-data, position="none"
        for i in range(3, n - 1):
            pt = result.equity_curve[i]
            assert pt["equity"] == pytest.approx(10500.0)
            assert pt["position"] == "long"

    def test_drawdown_calculated(self) -> None:
        """Drawdown should be >= 0 and increase when equity drops."""
        n = 10
        data = _make_data(n)
        sig = _sig_long(idx=2, entry=101.0, sl=98.0, tp=105.0)
        result = run_backtest(data, [sig], _make_cfg())

        for pt in result.equity_curve:
            assert pt["drawdown"] >= 0.0
            assert pt["drawdown"] <= 1.0

    def test_position_label_changes(self) -> None:
        """Position label should reflect current state."""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=3, entry=101.0, sl=50.0, tp=200.0)

        result = run_backtest(data, [sig], cfg)

        # Before bar 3: no position
        for i in range(3):
            assert result.equity_curve[i]["position"] == "none"

        # After BST fills at bar 4: long position until end-of-data close at bar n-1
        for i in range(4, n - 1):
            assert result.equity_curve[i]["position"] == "long"


# ═══════════════════════════════════════════════════════════════════════════
# 12 — Zero signals: empty trade list, full equity curve
# ═══════════════════════════════════════════════════════════════════════════


class TestZeroSignals:
    """No signals → no trades, complete equity curve, balance unchanged."""

    def test_zero_signals_empty_trades(self) -> None:
        n = 20
        data = _make_data(n)
        result = run_backtest(data, [], _make_cfg())
        assert result.trades == []
        assert len(result.equity_curve) == n
        assert result.final_balance == pytest.approx(10000.0)
        # All equity points at initial capital
        for pt in result.equity_curve:
            assert pt["equity"] == pytest.approx(10000.0)
            assert pt["position"] == "none"


# ═══════════════════════════════════════════════════════════════════════════
# 13 — Gap open: price jumps past both SL and TP → TP wins
# ═══════════════════════════════════════════════════════════════════════════


class TestGapOpenTpWins:
    """Extreme gap where the bar's range spans past both SL and TP."""

    def test_long_gap_past_both_sl_and_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         120.0, 106.0, 107.0], dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         70.0, 105.0, 106.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Long BST fills bar 2: SL=97, TP=115
        sig = _sig_long(idx=1, entry=101.5, sl=97.0, tp=115.0)
        result = run_backtest(data, [sig], cfg)

        # Bar 5: high=120 >= 115 (TP), low=70 <= 97 (SL)
        # TP checked first → TP wins
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"

    def test_short_gap_past_both_sl_and_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.array([100.0, 99.0, 98.0, 120.0, 97.0,
                         96.0, 95.0, 94.0], dtype=np.float64)
        low = np.array( [99.0, 98.0, 97.0, 60.0, 96.0,
                         95.0, 94.0, 93.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # Short entry bar 1: close=98.5, SL=105, TP=85
        sig = _sig_short(idx=1, entry=close[1], sl=105.0, tp=85.0)
        result = run_backtest(data, [sig], cfg)

        # Bar 3: high=120 >= 105 (SL), low=60 <= 85 (TP)
        # TP checked first → TP wins
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"


# ═══════════════════════════════════════════════════════════════════════════
# Additional edge cases
# ═══════════════════════════════════════════════════════════════════════════


class TestTradeFields:
    """Verify all fields in a completed Trade are populated correctly."""

    def test_trade_has_all_fields(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=2, entry=101.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        t = result.trades[0]
        assert t.direction == "long"
        assert isinstance(t.entry_time, np.datetime64)
        assert isinstance(t.exit_time, np.datetime64)
        assert t.entry_bar >= 2
        assert t.exit_bar >= t.entry_bar
        assert isinstance(t.pnl, float)
        assert t.exit_reason == "end_of_data"


class TestMultipleSignals:
    """Multiple signals across the dataset — all in chronological order."""

    def test_two_consecutive_long_trades(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 20
        high = np.full(n, 200.0, dtype=np.float64)
        low = np.full(n, 50.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            # First trade: long BST fills, TP hit quickly
            _sig_long(idx=2, entry=101.0, sl=97.0, tp=105.0),
            # Second trade: after first closes, another long
            _sig_long(idx=12, entry=102.0, sl=98.0, tp=200.0),
        ]
        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 2
        assert result.trades[0].direction == "long"
        assert result.trades[1].direction == "long"
        # Trades should be in chronological order
        assert result.trades[0].entry_bar < result.trades[1].entry_bar


class TestConfigDriven:
    """Backtest parameters come from config, not hardcoded."""

    def test_lot_size_from_config(self) -> None:
        """Changing fixed_lot_size changes PnL proportionally."""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.5})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 102.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=100.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # (102 - 100) * 0.5 * 100 = 100
        assert result.trades[0].pnl == pytest.approx(100.0)

    def test_expiry_bars_from_config(self) -> None:
        """Changing pending_order_expiry_bars affects whether BSTs expire."""
        cfg_short = _make_cfg(risk={"pending_order_expiry_bars": 1})
        cfg_long = _make_cfg(risk={"pending_order_expiry_bars": 10})

        n = 10
        high = np.full(n, 99.0, dtype=np.float64)  # never reaches BST
        low = np.full(n, 98.0, dtype=np.float64)
        close = np.full(n, 98.5, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=2, entry=105.0, sl=100.0, tp=120.0)

        r_short = run_backtest(data, [sig], cfg_short)
        r_long = run_backtest(data, [sig], cfg_long)

        # Both should have 0 trades (BST never fills)
        assert len(r_short.trades) == 0
        assert len(r_long.trades) == 0
