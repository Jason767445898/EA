"""
Tests for the asymmetric strategy signal generation module.

Covers: long/short entry signals, SL/TP calculation, trailing stops,
warmup behaviour, and edge cases.

TDD Approach: Write tests first (RED), then implement (GREEN).
"""

import numpy as np
import pytest

# ── imports from the module under test ────────────────────────────────────
# These will fail until src/strategy.py is implemented (expected RED phase).
from src.strategy import (  # noqa: E402
    Signal,
    generate_signals,
    calc_long_trailing_stop,
    calc_short_trailing_stop,
)
from src.config import DEFAULT_CONFIG


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _make_cfg(**overrides) -> dict:
    """Return a shallow-copy of DEFAULT_CONFIG with optional overrides."""
    import copy
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def _fake_bars(n: int, base: float = 100.0) -> dict:
    """Create flat-ish OHLC arrays of length *n* with tiny noise."""
    rng = np.random.default_rng(42)
    high = np.full(n, base, dtype=np.float64) + rng.uniform(0.5, 1.5, n)
    low = np.full(n, base, dtype=np.float64) - rng.uniform(0.5, 1.5, n)
    close = np.full(n, base, dtype=np.float64) + rng.uniform(-0.3, 0.3, n)
    # Ensure high >= close >= low
    high = np.maximum(high, close + 0.1)
    low = np.minimum(low, close - 0.1)
    return {"high": high, "low": low, "close": close}


# ═══════════════════════════════════════════════════════════════════════════
# Signal dataclass structure
# ═══════════════════════════════════════════════════════════════════════════

class TestSignalStructure:
    """Verify Signal dataclass has the required fields and types."""

    def test_signal_has_all_required_fields(self) -> None:
        """Signal must expose: type, bar_index, entry_type, entry_price,
        sl_price, tp_price."""
        s = Signal(
            type="long",
            bar_index=10,
            entry_type="buy_stop",
            entry_price=100.50,
            sl_price=99.00,
            tp_price=103.00,
        )
        assert s.type == "long"
        assert s.bar_index == 10
        assert s.entry_type == "buy_stop"
        assert s.entry_price == pytest.approx(100.50)
        assert s.sl_price == pytest.approx(99.00)
        assert s.tp_price == pytest.approx(103.00)

    def test_signal_long_type(self) -> None:
        s = Signal(type="long", bar_index=0, entry_type="buy_stop",
                   entry_price=100.0, sl_price=98.0, tp_price=106.0)
        assert s.type == "long"
        assert s.entry_type == "buy_stop"

    def test_signal_short_type(self) -> None:
        s = Signal(type="short", bar_index=0, entry_type="market",
                   entry_price=100.0, sl_price=102.0, tp_price=94.0)
        assert s.type == "short"
        assert s.entry_type == "market"


# ═══════════════════════════════════════════════════════════════════════════
# Long Entry Signal Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestLongSignalPsarCrossAboveHigh:
    """Long entry: PSAR at bar i crosses above prior bar (i-1) high."""

    def test_long_signal_psar_cross_above_high(self) -> None:
        """PSAR crosses above prior high at bar 4 → one long BuyStop signal
        generated at bar 4."""
        cfg = _make_cfg()
        n = 10

        # Price series: mild uptrend
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = np.array([99.0, 100.0, 101.0, 102.0, 103.0,
                        104.0, 105.0, 106.0, 107.0, 108.0], dtype=np.float64)
        close = np.array([99.5, 100.5, 101.5, 102.5, 103.5,
                          104.5, 105.5, 106.5, 107.5, 108.5], dtype=np.float64)

        # PSAR: stays below until bar 4, then crosses above high[3]
        # - psar[3] = 101.5  → <= high[2]=102  ✓
        # - psar[4] = 103.5  → >  high[3]=103  ✓ → CROSS!
        # - psar[5] = 105.5  → >  high[4]=104, but psar[4]=103.5 > high[3]=103
        #   → no cross (second condition fails)
        psar = np.array([np.nan, np.nan, 100.0, 101.5, 103.5, 105.5,
                         107.5, 106.0, 105.0, 104.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)

        assert len(signals) == 1, f"Expected 1 signal, got {len(signals)}"
        s = signals[0]
        assert s.type == "long"
        assert s.bar_index == 4
        assert s.entry_type == "buy_stop"
        # BST price = high[4] + buy_stop_offset_points × 0.01
        offset_dollar = cfg["risk"]["buy_stop_offset_points"] * 0.01
        assert s.entry_price == pytest.approx(high[4] + offset_dollar)

    def test_long_no_signal_psar_below_high(self) -> None:
        """PSAR stays below prior high → no long signal generated."""
        cfg = _make_cfg()
        n = 8

        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR always below prior high
        psar = np.array([95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0],
                        dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 0, (
            f"Expected 0 long signals, got {len(long_signals)}"
        )

    def test_long_no_signal_psar_already_above(self) -> None:
        """PSAR above prior high for multiple bars → only first cross counts;
        no additional long signals after the initial cross."""
        cfg = _make_cfg()
        n = 8

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = np.array([99.0, 100.0, 101.0, 102.0, 103.0,
                        104.0, 105.0, 106.0], dtype=np.float64)
        close = np.array([99.5, 100.5, 101.5, 102.5, 103.5,
                          104.5, 105.5, 106.5], dtype=np.float64)

        # psar crosses at bar 3 (psar[3] > high[2], psar[2] <= high[1])
        # After that, psar stays above — condition 2 (psar[i-1] <= high[i-2])
        # will be false, so no more signals.
        psar = np.array([np.nan, np.nan, 100.0, 103.5, 105.0, 106.0, 107.0,
                         108.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]

        # Should have exactly 1 long signal (the first cross), not multiple
        assert len(long_signals) == 1, (
            f"Expected 1 long signal, got {len(long_signals)}"
        )
        assert long_signals[0].bar_index == 3

    def test_long_buy_stop_price_correct(self) -> None:
        """Buy Stop price = signal_bar_high + buy_stop_offset_points × 0.01."""
        cfg = _make_cfg(risk={"buy_stop_offset_points": 35})

        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # Cross at bar 4: psar[4] > high[3] && psar[3] <= high[2]
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        expected_entry = 104.0 + 35 * 0.01  # high[4] + offset
        assert long_signals[0].entry_price == pytest.approx(expected_entry)


# ═══════════════════════════════════════════════════════════════════════════
# Short Entry Signal Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestShortSignalMacdHistogramCrossBelowZero:
    """Short entry: MACD histogram crosses below zero."""

    def test_short_signal_histogram_cross_below_zero(self) -> None:
        """Histogram at bar i-1 >= 0 and at bar i < 0 → one short market
        signal at bar i."""
        cfg = _make_cfg()
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        # Histogram: positive then crosses below zero at bar 5
        macd_hist = np.array([0.5, 0.3, 0.1, 0.05, 0.01, -0.1,
                              -0.3, -0.5, -0.4, -0.6], dtype=np.float64)

        # PSAR stays below (no long trigger)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1, (
            f"Expected 1 short signal, got {len(short_signals)}"
        )
        s = short_signals[0]
        assert s.type == "short"
        assert s.bar_index == 5
        assert s.entry_type == "market"

    def test_short_no_signal_histogram_stays_positive(self) -> None:
        """Histogram always >= 0 → no short signal."""
        cfg = _make_cfg()
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05,
                              0.01, 0.0, 0.02, 0.01], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 0

    def test_short_no_signal_histogram_stays_negative(self) -> None:
        """Histogram already negative for multiple bars → only first cross
        counts; no new signals after the initial cross."""
        cfg = _make_cfg()
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        # Crosses below zero at bar 3, stays negative thereafter
        macd_hist = np.array([0.5, 0.1, 0.0, -0.2, -0.4,
                              -0.3, -0.5, -0.2, -0.1, -0.3], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1, (
            f"Expected 1 short signal, got {len(short_signals)}"
        )
        assert short_signals[0].bar_index == 3

    def test_short_entry_type_is_market(self) -> None:
        """Short signal entry_type must be 'market' (not pending order)."""
        cfg = _make_cfg()
        n = 8
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.3, 0.2, 0.1, -0.1, -0.2,
                              -0.1, -0.3, -0.4], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1
        assert short_signals[0].entry_type == "market"
        # Entry price for market = close[signal_bar] (proxy for next bar open)
        assert short_signals[0].entry_price == pytest.approx(close[3])


# ═══════════════════════════════════════════════════════════════════════════
# SL / TP Calculation Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestStopLossTakeProfit:
    """Verify initial SL and TP are computed from the correct ATR values."""

    def test_long_initial_sl_correct(self) -> None:
        """Long SL = entry_price - (short_ATR × sl_multiplier)."""
        cfg = _make_cfg(atr={"sl_multiplier": 2.0})
        n = 10
        high = np.arange(100, 110, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # Cross at bar 5
        psar = np.array([90.0, 91.0, 92.0, 93.0, 94.0, 95.0,
                         105.5, 107.0, 108.0, 109.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.array([np.nan, np.nan, 1.0, 1.5, 2.0, 3.0,
                              2.5, 2.0, 1.8, 1.5], dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1, f"Expected 1 long, got {len(long_signals)}"

        s = long_signals[0]
        # entry_price = high[signal_bar] + offset
        expected_entry = high[s.bar_index] + cfg["risk"]["buy_stop_offset_points"] * 0.01
        # SL = entry_price - atr_short[signal_bar] * sl_multiplier
        expected_sl = expected_entry - atr_short[s.bar_index] * 2.0
        assert s.sl_price == pytest.approx(expected_sl)

    def test_short_initial_sl_correct(self) -> None:
        """Short SL = entry_price + (short_ATR × sl_multiplier)."""
        cfg = _make_cfg(atr={"sl_multiplier": 1.5})
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.5, 0.2, 0.0, -0.1, -0.3,
                              -0.2, -0.5, -0.4, -0.3, -0.6], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.array([np.nan, np.nan, 1.0, 2.0, 2.5,
                              3.0, 2.0, 3.5, 2.0, 1.5], dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1

        s = short_signals[0]
        expected_entry = close[s.bar_index]
        expected_sl = expected_entry + atr_short[s.bar_index] * 1.5
        assert s.sl_price == pytest.approx(expected_sl)

    def test_long_tp_correct(self) -> None:
        """Long TP = entry_price + (long_ATR × tp_multiplier)."""
        cfg = _make_cfg(atr={"tp_multiplier": 4.0})
        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar crosses above prior high at bar 5:
        # psar[5]=105.5 > high[4]=104  AND  psar[4]=99.0 <= high[3]=103
        psar = np.array([95.0, 96.0, 97.0, 98.0, 99.0, 105.5,
                         106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.array([np.nan, np.nan, 4.0, 5.0, 6.0,
                             6.5, 5.0, 4.0], dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        s = long_signals[0]
        assert s.bar_index == 5
        expected_entry = high[s.bar_index] + cfg["risk"]["buy_stop_offset_points"] * 0.01
        expected_tp = expected_entry + atr_long[s.bar_index] * 4.0
        assert s.tp_price == pytest.approx(expected_tp)

    def test_short_tp_correct(self) -> None:
        """Short TP = entry_price - (long_ATR × tp_multiplier)."""
        cfg = _make_cfg(atr={"tp_multiplier": 2.5})
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.3, 0.1, 0.0, -0.2, -0.4,
                              -0.3, -0.5, -0.2, -0.1, -0.3], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.array([np.nan, np.nan, 3.0, 4.0, 5.0,
                             6.0, 5.0, 4.0, 3.0, 2.0], dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1

        s = short_signals[0]
        expected_entry = close[s.bar_index]
        expected_tp = expected_entry - atr_long[s.bar_index] * 2.5
        assert s.tp_price == pytest.approx(expected_tp)


# ═══════════════════════════════════════════════════════════════════════════
# Trailing Stop Tests — Long (ATR-based)
# ═══════════════════════════════════════════════════════════════════════════

class TestLongTrailingStop:
    """Long trailing stop: ATR-based, only moves UP, never widens."""

    def test_long_trailing_moves_up(self) -> None:
        """Rising prices → long trailing SL moves UP with the price."""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})

        # Position 1: SL at 100.0
        sl = 100.0

        # Price rises: low=105, ATR=2 → new_sl = 105 - 4 = 101 > 100 ✓
        sl = calc_long_trailing_stop(105.0, 2.0, sl, cfg)
        assert sl == pytest.approx(101.0)

        # Price rises more: low=110, ATR=2 → new_sl = 110 - 4 = 106 > 101 ✓
        sl = calc_long_trailing_stop(110.0, 2.0, sl, cfg)
        assert sl == pytest.approx(106.0)

    def test_long_trailing_never_moves_down(self) -> None:
        """Falling prices → long trailing SL does NOT move down (widen)."""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})

        # SL is already tightened to 106.0
        sl = 106.0

        # Price drops: low=103, ATR=2 → new_sl = 103 - 4 = 99 < 106 → stays
        sl = calc_long_trailing_stop(103.0, 2.0, sl, cfg)
        assert sl == pytest.approx(106.0)

    def test_long_trailing_distance_correct(self) -> None:
        """Long trailing SL = current_low - (short_ATR × long_trail_multiplier),
        clamped to never go below previous SL."""
        cfg = _make_cfg(atr={"long_trail_multiplier": 3.0})

        # current_low=200, ATR=5 → raw = 200 - 15 = 185
        sl = calc_long_trailing_stop(200.0, 5.0, 180.0, cfg)
        assert sl == pytest.approx(185.0)

        # current_low=195, same ATR → raw = 195 - 15 = 180, but prev is 185
        sl = calc_long_trailing_stop(195.0, 5.0, sl, cfg)
        assert sl == pytest.approx(185.0)

    def test_trailing_never_widens_long(self) -> None:
        """After SL tightens, unfavorable price does NOT widen SL."""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})
        sl = 110.0
        # Unfavorable move (price drops sharply)
        sl = calc_long_trailing_stop(90.0, 2.0, sl, cfg)
        # raw = 90 - 4 = 86 < 110, so stays at 110
        assert sl == pytest.approx(110.0)


# ═══════════════════════════════════════════════════════════════════════════
# Trailing Stop Tests — Short (fixed-point)
# ═══════════════════════════════════════════════════════════════════════════

class TestShortTrailingStop:
    """Short trailing stop: fixed-point, only moves DOWN, never widens."""

    def test_short_trailing_moves_down(self) -> None:
        """Falling prices → short trailing SL moves DOWN."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        # 200 points × 0.01 = $2.00 trailing distance

        sl = 155.0
        # Price falls: high=150 → new_sl = 150 + 2.00 = 152.00 < 155 ✓
        sl = calc_short_trailing_stop(150.0, sl, cfg)
        assert sl == pytest.approx(152.00)

        # Price falls more: high=145 → new_sl = 145 + 2.00 = 147.00 < 152 ✓
        sl = calc_short_trailing_stop(145.0, sl, cfg)
        assert sl == pytest.approx(147.00)

    def test_short_trailing_never_moves_up(self) -> None:
        """Rising prices → short trailing SL does NOT move UP (widen)."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})

        sl = 147.0
        # Price rises (unfavorable for short): high=155
        # new_sl = 155 + 2.00 = 157.00 > 147 → stays at 147
        sl = calc_short_trailing_stop(155.0, sl, cfg)
        assert sl == pytest.approx(147.0)

    def test_short_trailing_distance_correct(self) -> None:
        """Short trailing SL = current_high + short_fixed_trail_points × 0.01."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 150})
        expected_dist = 150 * 0.01  # 1.50

        # current_high=200, SL tightening from 205
        sl = calc_short_trailing_stop(200.0, 205.0, cfg)
        assert sl == pytest.approx(200.0 + expected_dist)

        # Less favorable: high rises, don't widen
        sl = calc_short_trailing_stop(210.0, sl, cfg)
        assert sl == pytest.approx(200.0 + expected_dist)

    def test_trailing_never_widens_short(self) -> None:
        """After SL tightens, unfavorable price does NOT widen SL."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        sl = 152.0
        # Price rises against position
        sl = calc_short_trailing_stop(160.0, sl, cfg)
        # raw = 160 + 2 = 162 > 152, so stays at 152
        assert sl == pytest.approx(152.0)


# ═══════════════════════════════════════════════════════════════════════════
# Edge Cases
# ═══════════════════════════════════════════════════════════════════════════

class TestWarmupNoSignals:
    """Ensure no signals are generated during the warmup period where
    indicators are NaN."""

    def test_no_signal_when_atr_is_nan(self) -> None:
        """When ATR values are NaN at the trigger bar, no signal is emitted."""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR crosses above prior high at bar 5
        psar = np.array([90.0, 91.0, 92.0, 93.0, 100.5, 102.0,
                         103.0, 104.0, 105.0, 106.0,
                         107.0, 108.0, 109.0, 110.0, 111.0,
                         112.0, 113.0, 114.0, 115.0, 116.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)

        # ATR short has NaN at bar 5 (only bars >= 14 are valid for period=14)
        atr_short = np.full(n, np.nan, dtype=np.float64)
        atr_short[14:] = 2.0  # valid from bar 14 onward
        atr_long = np.full(n, np.nan, dtype=np.float64)
        atr_long[14:] = 5.0

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        # Bar 5 has NaN atr → no signal
        long_at_5 = [s for s in signals if s.type == "long" and s.bar_index <= 13]
        assert len(long_at_5) == 0, (
            f"Signals should not be generated when ATR is NaN"
        )

    def test_signals_generated_after_warmup(self) -> None:
        """After the warmup period, valid cross conditions DO generate signals."""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR crosses at bar 16
        psar = np.full(n, 50.0, dtype=np.float64)
        psar[15] = 113.0  # <= high[14]=114 ✓
        psar[16] = 116.0  # > high[15]=115 ✓ → cross at bar 16

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) >= 1, (
            f"Signals should be generated after warmup. Got {len(long_signals)}"
        )
        assert any(s.bar_index == 16 for s in long_signals)


class TestPointToDollarConversion:
    """Verify that point values are correctly converted to dollars (× 0.01)."""

    def test_buy_stop_offset_in_dollars(self) -> None:
        """Offset is specified in points; internal price must be in dollars."""
        cfg = _make_cfg(risk={"buy_stop_offset_points": 50})
        n = 10
        high = np.arange(100, 110, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar crosses at bar 6: psar[6]=106.5 > high[5]=105
        # AND psar[5]=93.0 <= high[4]=104
        psar = np.array([90.0, 91.0, 92.0, 93.0, 93.0,
                         93.0, 106.5, 107.0, 108.0, 109.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        s = long_signals[0]
        assert s.bar_index == 6, f"Expected signal at bar 6, got {s.bar_index}"
        # 50 points × $0.01 = $0.50 offset
        assert s.entry_price == pytest.approx(high[s.bar_index] + 0.50)

    def test_short_trailing_points_to_dollars(self) -> None:
        """Fixed trail points convert to dollars: 200 pts → $2.00."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        # 200 × 0.01 = $2.00
        sl = calc_short_trailing_stop(100.0, 105.0, cfg)
        assert sl == pytest.approx(102.00)


class TestAsymmetryPreserved:
    """The long and short logic must remain intentionally asymmetric."""

    def test_long_entry_is_buy_stop(self) -> None:
        """Long entries are always pending Buy Stop orders."""
        cfg = _make_cfg()
        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar crosses at bar 4: psar[4]=104.5 > high[3]=103
        # AND psar[3]=97.0 <= high[2]=102
        psar = np.array([95.0, 96.0, 97.0, 97.0, 104.5,
                         105.0, 106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_sig = [s for s in signals if s.type == "long"]
        assert len(long_sig) >= 1
        for s in long_sig:
            assert s.entry_type == "buy_stop", (
                f"Long signals must be buy_stop, got {s.entry_type}"
            )

    def test_short_entry_is_market(self) -> None:
        """Short entries are always market execution."""
        cfg = _make_cfg()
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.3, 0.1, -0.1, -0.3, -0.2,
                              -0.1, -0.4, -0.3, -0.2, -0.5], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_sig = [s for s in signals if s.type == "short"]
        for s in short_sig:
            assert s.entry_type == "market", (
                f"Short signals must be market, got {s.entry_type}"
            )

    def test_long_trailing_is_atr_based(self) -> None:
        """Long trailing uses ATR; short trailing uses fixed points.
        Verify by checking that long_trail_multiplier affects long but
        short_fixed_trail_points does not."""
        cfg = _make_cfg(atr={"long_trail_multiplier": 5.0},
                        risk={"short_fixed_trail_points": 999})
        # Long: uses atr * multiplier
        sl = calc_long_trailing_stop(100.0, 2.0, 90.0, cfg)
        assert sl == pytest.approx(100.0 - 2.0 * 5.0)

    def test_short_trailing_is_fixed_points(self) -> None:
        """Short trailing uses only fixed trail points, not ATR."""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 300})
        # short_fixed_trail_points=300 → $3.00
        sl = calc_short_trailing_stop(100.0, 110.0, cfg)
        assert sl == pytest.approx(103.00)


class TestNoLookahead:
    """Signals must not use future data — only up to the signal bar index."""

    def test_signal_uses_only_current_and_past(self) -> None:
        """Entry price, SL, TP all use data at or before signal bar index.
        Verify by setting wild future values and confirming they don't
        contaminate the signal."""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        psar = np.full(n, 50.0, dtype=np.float64)
        psar[10] = 110.5  # > high[9]=109 ✓ and psar[9]=50 <= high[8]=108 ✓

        # Cross at bar 10
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        # Set crazy values AFTER the signal bar — should be ignored
        high[11:] = 9999.0
        atr_short[11:] = 9999.0
        atr_long[11:] = 9999.0

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) >= 1

        s = long_signals[0]
        # SL should use atr_short[10]=2.0, NOT 9999.0
        assert s.sl_price < 500.0, "SL should not be based on future (9999) ATR"
        assert s.tp_price < 500.0, "TP should not be based on future (9999) ATR"
        expected_sl = s.entry_price - 2.0 * cfg["atr"]["sl_multiplier"]
        assert s.sl_price == pytest.approx(expected_sl)


class TestConfigDriven:
    """All numeric parameters must come from the config dict, not be hardcoded."""

    def test_sl_changes_with_config(self) -> None:
        """Changing sl_multiplier in config changes the computed SL."""
        cfg_default = _make_cfg(atr={"sl_multiplier": 1.5})
        cfg_wide = _make_cfg(atr={"sl_multiplier": 4.0})

        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar crosses at bar 5: psar[5]=105.5 > high[4]=104
        # AND psar[4]=91.0 <= high[3]=103
        psar = np.array([90.0, 91.0, 91.0, 91.0, 91.0,
                         105.5, 106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        sig_default = generate_signals(high, low, close, psar, macd_hist,
                                       atr_short, atr_long, cfg_default)
        sig_wide = generate_signals(high, low, close, psar, macd_hist,
                                    atr_short, atr_long, cfg_wide)

        long_d = [s for s in sig_default if s.type == "long"]
        long_w = [s for s in sig_wide if s.type == "long"]
        assert len(long_d) >= 1
        assert len(long_w) >= 1

        # Wider multiplier → wider SL distance
        sl_dist_d = long_d[0].entry_price - long_d[0].sl_price
        sl_dist_w = long_w[0].entry_price - long_w[0].sl_price
        assert sl_dist_w > sl_dist_d, (
            f"SL distance should be wider with larger multiplier: "
            f"{sl_dist_d} vs {sl_dist_w}"
        )

    def test_tp_changes_with_config(self) -> None:
        """Changing tp_multiplier in config changes the computed TP."""
        cfg_narrow = _make_cfg(atr={"tp_multiplier": 1.0})
        cfg_wide = _make_cfg(atr={"tp_multiplier": 5.0})

        n = 8
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        macd_hist = np.array([0.5, 0.1, -0.1, -0.3, -0.2,
                              -0.1, -0.4, -0.5], dtype=np.float64)
        psar = np.full(n, 50.0, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        sig_narrow = generate_signals(high, low, close, psar, macd_hist,
                                      atr_short, atr_long, cfg_narrow)
        sig_wide = generate_signals(high, low, close, psar, macd_hist,
                                    atr_short, atr_long, cfg_wide)

        short_n = [s for s in sig_narrow if s.type == "short"]
        short_w = [s for s in sig_wide if s.type == "short"]
        assert len(short_n) >= 1
        assert len(short_w) >= 1

        # Short TP = entry_price - long_ATR * tp_multiplier
        tp_dist_n = short_n[0].entry_price - short_n[0].tp_price
        tp_dist_w = short_w[0].entry_price - short_w[0].tp_price
        assert tp_dist_w > tp_dist_n, (
            f"TP distance should be wider with larger multiplier: "
            f"{tp_dist_n} vs {tp_dist_w}"
        )
