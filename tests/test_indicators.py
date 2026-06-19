"""Tests for indicator calculations: ATR, PSAR, MACD — pure numpy implementations."""

import numpy as np
import pytest

# Functions will be imported after implementation.
# During RED phase, these imports will fail — that's expected.
# Uncomment after src/indicators.py exists:
# from src.indicators import calc_atr, calc_psar, calc_macd, calc_ema


# =============================================================================
# ATR Tests
# =============================================================================

class TestATR:
    """Average True Range — Wilder's smoothing method."""

    def test_atr_constant_prices(self):
        """All OHLC equal → ATR should be 0 for all bars after warmup."""
        from src.indicators import calc_atr
        n = 100
        prices = np.full(n, 10.0)
        result = calc_atr(prices, prices, prices, period=14)
        # First 14 bars should be NaN (Wilder warmup), rest should be 0
        assert np.all(np.isnan(result[:14]))
        assert np.allclose(result[14:], 0.0, atol=1e-10)

    def test_atr_returns_array(self):
        """Input shape (N,) → output shape (N,)."""
        from src.indicators import calc_atr
        n = 50
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        c = (h + l) / 2
        result = calc_atr(h, l, c, period=14)
        assert isinstance(result, np.ndarray)
        assert result.shape == (n,)
        assert result.dtype == np.float64

    def test_atr_first_period_bars_nan(self):
        """Wilder's smoothing needs `period` bars of warmup → NaN."""
        from src.indicators import calc_atr
        n = 30
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        c = (h + l) / 2
        for period in [5, 14, 20]:
            result = calc_atr(h, l, c, period=period)
            assert np.all(np.isnan(result[:period]))
            assert np.all(np.isfinite(result[period:]))

    def test_atr_increasing_volatility(self):
        """ATR should increase when price range expands."""
        from src.indicators import calc_atr
        np.random.seed(42)
        period = 5
        # Low volatility first half, high volatility second half
        n = 100
        low_vol = np.random.randn(n) * 0.5 + 100
        high_vol = np.random.randn(n) * 2.0 + 100
        prices = np.concatenate([low_vol[:50], high_vol[50:]])
        h = prices + 0.2
        l = prices - 0.2
        c = prices

        result = calc_atr(h, l, c, period=period)
        # Average ATR in second half should be higher than first half
        first_half_mean = np.nanmean(result[period:50])
        second_half_mean = np.nanmean(result[50:])
        assert second_half_mean > first_half_mean, (
            f"ATR should be higher in volatile period: "
            f"{first_half_mean:.4f} vs {second_half_mean:.4f}"
        )

    def test_atr_period_14_and_50(self):
        """Longer period gives smoother (less volatile) ATR output."""
        from src.indicators import calc_atr
        np.random.seed(42)
        n = 200
        h = np.random.randn(n) * 2 + 100
        l = h - np.abs(np.random.randn(n) * 1.5)
        c = (h + l) / 2

        atr14 = calc_atr(h, l, c, period=14)
        atr50 = calc_atr(h, l, c, period=50)

        # Compare standard deviation of ATR values (after warmup)
        start = 50  # after both periods have warmed up
        std14 = np.nanstd(atr14[start:])
        std50 = np.nanstd(atr50[start:])

        # Longer period should be smoother = lower standard deviation
        assert std50 < std14, (
            f"ATR(50) should be smoother than ATR(14): "
            f"std50={std50:.4f}, std14={std14:.4f}"
        )

    def test_atr_against_known_values(self):
        """Verify ATR against manually computed Wilder values."""
        from src.indicators import calc_atr
        h = np.array([10.5, 11.0, 10.8, 11.2, 11.5, 11.3, 11.0], dtype=np.float64)
        l = np.array([10.0, 10.3, 10.2, 10.5, 10.7, 10.4, 10.1], dtype=np.float64)
        c = np.array([10.2, 10.8, 10.5, 11.0, 11.2, 10.6, 10.3], dtype=np.float64)
        period = 3

        result = calc_atr(h, l, c, period=period)

        # Manual Wilder ATR computation:
        # TR at bar 1 (uses c[0]): max(h[1]-l[1], |h[1]-c[0]|, |l[1]-c[0]|)
        #   = max(0.7, 0.8, 0.1) = 0.8  (tr index 0)
        # TR at bar 2: max(h[2]-l[2], |h[2]-c[1]|, |l[2]-c[1]|)
        #   = max(0.6, 0.0, 0.6) = 0.6  (tr index 1)
        # TR at bar 3: max(h[3]-l[3], |h[3]-c[2]|, |l[3]-c[2]|)
        #   = max(0.7, |11.2-10.5|, |10.5-10.5|) = max(0.7, 0.7, 0.0) = 0.7  (tr index 2)
        # First ATR at index 3 = mean(0.8, 0.6, 0.7) = 0.7
        # TR at bar 4: max(h[4]-l[4], |h[4]-c[3]|, |l[4]-c[3]|)
        #   = max(0.8, 0.5, 0.3) = 0.8  (tr index 3)
        # ATR at index 4 = (0.7 * 2 + 0.8) / 3 = 0.7333...
        expected_atr_first = 0.7
        expected_atr_next = (0.7 * 2 + 0.8) / 3  # ~0.7333...

        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert np.isnan(result[2])
        assert np.allclose(result[3], expected_atr_first, atol=1e-10)
        assert np.allclose(result[4], expected_atr_next, atol=1e-10)


# =============================================================================
# PSAR Tests
# =============================================================================

class TestPSAR:
    """Parabolic SAR indicator."""

    def test_psar_returns_array(self):
        """Output shape matches input."""
        from src.indicators import calc_psar
        n = 50
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        result = calc_psar(h, l)
        assert isinstance(result, np.ndarray)
        assert result.shape == (n,)

    def test_psar_first_bar_not_nan(self):
        """PSAR has a defined value from the start (no NaN warmup)."""
        from src.indicators import calc_psar
        n = 20
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        result = calc_psar(h, l)
        # PSAR should not start with NaN — it's initialized from the first bars
        assert not np.isnan(result[0]), f"First PSAR value is NaN: {result[0]}"

    def test_psar_uptrend_below_price(self):
        """In a strong uptrend, PSAR values are below the lows."""
        from src.indicators import calc_psar
        n = 50
        # Strong uptrend: monotonically increasing prices
        base = np.linspace(100, 150, n)
        noise = np.random.randn(n) * 0.1
        c = base + noise
        h = c + 0.5
        l = c - 0.3

        result = calc_psar(h, l)

        # After initial stabilization (skip first few bars for trend to establish),
        # in an uptrend PSAR should be below the lows
        start = 5
        below_low = np.sum(result[start:] <= l[start:])
        above_low = np.sum(result[start:] > l[start:])
        # At least 80% of PSAR values should be below the low in an uptrend
        ratio = below_low / (below_low + above_low)
        assert ratio > 0.8, (
            f"PSAR should mostly be below lows in uptrend: ratio={ratio:.2%}"
        )

    def test_psar_downtrend_above_price(self):
        """In a strong downtrend, PSAR values are above the highs."""
        from src.indicators import calc_psar
        n = 50
        # Strong downtrend: monotonically decreasing prices
        base = np.linspace(150, 100, n)
        noise = np.random.randn(n) * 0.1
        c = base + noise
        h = c + 0.5
        l = c - 0.3

        result = calc_psar(h, l)

        start = 5
        above_high = np.sum(result[start:] >= h[start:])
        below_high = np.sum(result[start:] < h[start:])
        ratio = above_high / (above_high + below_high)
        assert ratio > 0.8, (
            f"PSAR should mostly be above highs in downtrend: ratio={ratio:.2%}"
        )

    def test_psar_reversal(self):
        """When price crosses PSAR, the direction reverses."""
        from src.indicators import calc_psar

        # Create data that starts uptrend, then reverses
        n = 40
        # Uptrend for first 15 bars
        uptrend_c = np.linspace(100, 120, 15)
        # Sharp reversal: drop below trend
        reversal_c = np.array([118, 116, 114, 112, 110, 108, 106])
        # Continue downtrend
        downtrend_c = np.linspace(105, 95, n - 15 - len(reversal_c))
        c = np.concatenate([uptrend_c, reversal_c, downtrend_c])
        h = c + 0.5
        l = c - 0.3

        result = calc_psar(h, l)

        # The PSAR should eventually flip from below prices to above prices
        # Check: in the first few bars, PSAR < low (uptrend)
        early_diff = result[5:12] - l[5:12]
        # In the later bars, PSAR should be > high (downtrend)
        late_diff = result[-10:] - h[-10:]

        # At least some early bars should have PSAR below price
        assert np.any(early_diff <= 0), "Early PSAR should be below lows in uptrend"
        # At least some late bars should have PSAR above price
        assert np.any(late_diff >= 0), "Late PSAR should be above highs in downtrend"

    def test_psar_consistent_trending(self):
        """In a pure uptrend, PSAR should not reverse direction."""
        from src.indicators import calc_psar
        n = 100
        # Pure uptrend
        c = np.linspace(100, 200, n) + np.random.randn(n) * 0.2
        h = c + 1.0
        l = c - 0.5

        result = calc_psar(h, l, step=0.02, maximum=0.2)

        # In an unbroken uptrend, all PSAR values after warmup should be below lows
        start = 5
        below_lows = result[start:] <= l[start:]
        assert np.all(below_lows), (
            f"PSAR should stay below all lows in pure uptrend. "
            f"First violation at bar {np.argmin(below_lows) + start}"
        )


# =============================================================================
# MACD Tests
# =============================================================================

class TestMACD:
    """MACD indicator — EMA-based."""

    def test_macd_returns_triple(self):
        """Returns (macd_line, signal_line, histogram) as 3 numpy arrays."""
        from src.indicators import calc_macd
        n = 100
        close = np.random.randn(n).cumsum() + 100
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        assert isinstance(macd_l, np.ndarray)
        assert isinstance(sig_l, np.ndarray)
        assert isinstance(hist, np.ndarray)

        # Histogram = MACD line - signal line (should be close, allowing for some numerical error)
        assert np.allclose(hist, macd_l - sig_l, atol=1e-10)

    def test_macd_constant_prices(self):
        """All prices equal → histogram should converge to 0."""
        from src.indicators import calc_macd
        n = 200
        close = np.full(n, 50.0)
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        # After sufficient warmup, histogram should be ~0
        warmup = 100
        assert np.allclose(hist[warmup:], 0.0, atol=1e-10), (
            f"Histogram should be 0 for constant prices. "
            f"Last value: {hist[-1]:.10f}"
        )
        assert np.allclose(macd_l[warmup:], 0.0, atol=1e-10)
        assert np.allclose(sig_l[warmup:], 0.0, atol=1e-10)

    def test_macd_output_shapes(self):
        """All three output arrays match input length."""
        from src.indicators import calc_macd
        for n in [50, 100, 200]:
            close = np.random.randn(n).cumsum() + 100
            macd_l, sig_l, hist = calc_macd(close)
            assert macd_l.shape == (n,), f"MACD shape mismatch for n={n}"
            assert sig_l.shape == (n,), f"Signal shape mismatch for n={n}"
            assert hist.shape == (n,), f"Hist shape mismatch for n={n}"

    def test_macd_uptrend_positive(self):
        """In a strong uptrend, MACD line should go positive."""
        from src.indicators import calc_macd
        n = 200
        # Strong uptrend: linearly increasing with noise
        close = np.linspace(100, 200, n) + np.random.randn(n) * 0.5
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        # MACD line should become positive after warmup
        warmup = 100
        mean_macd = np.mean(macd_l[warmup:])
        assert mean_macd > 0, (
            f"MACD line should be positive in uptrend. Mean: {mean_macd:.4f}"
        )
        # Histogram should also be mostly positive
        mean_hist = np.mean(hist[warmup:])
        assert mean_hist > 0, (
            f"Histogram should be positive in uptrend. Mean: {mean_hist:.4f}"
        )

    def test_macd_downtrend_negative(self):
        """In a strong downtrend, MACD line should go negative."""
        from src.indicators import calc_macd
        np.random.seed(42)
        # Strong downtrend: linearly decreasing with small noise
        close = np.linspace(200, 100, 200) + np.random.randn(200) * 0.3
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        warmup = 100
        mean_macd = np.mean(macd_l[warmup:])
        assert mean_macd < 0, (
            f"MACD line should be negative in downtrend. Mean: {mean_macd:.4f}"
        )
        # The histogram is MACD - signal; in a downtrend MACD should be
        # below signal on average (or at minimum, MACD line is negative).
        assert np.median(hist[warmup:]) < 0.0, (
            f"Histogram median should be negative in downtrend. Median: "
            f"{np.median(hist[warmup:]):.4f}"
        )

    def test_macd_crossover_detection(self):
        """MACD crossover behavior: when fast catches slow, MACD crosses zero."""
        from src.indicators import calc_macd
        # Price flat, then uptrend
        flat = np.full(50, 100.0)
        uptrend = np.linspace(100, 130, 100) + np.random.randn(100) * 0.3
        close = np.concatenate([flat, uptrend])

        macd_l, sig_l, hist = calc_macd(close, fast=5, slow=20, signal=5)

        # After uptrend starts, MACD should cross above signal line
        # Find where histogram crosses from negative to positive
        hist_sign = np.sign(hist)
        crossovers = np.where(np.diff(hist_sign > 0) & (hist_sign[1:] > 0))[0]
        assert len(crossovers) > 0, (
            "Should detect at least one bullish MACD crossover after uptrend begins"
        )


# =============================================================================
# EMA Tests
# =============================================================================

class TestEMA:
    """Exponential Moving Average helper."""

    def test_ema_returns_array(self):
        """Output shape matches input."""
        from src.indicators import calc_ema
        data = np.random.randn(100)
        result = calc_ema(data, period=10)
        assert result.shape == (100,)
        assert result.dtype == np.float64

    def test_ema_constant_equals_input(self):
        """EMA of constant series equals that constant."""
        from src.indicators import calc_ema
        n = 50
        data = np.full(n, 7.0)
        result = calc_ema(data, period=10)
        # After warmup, EMA should equal 7.0
        assert np.allclose(result[20:], 7.0, atol=1e-10)

    def test_ema_first_value_is_data(self):
        """First EMA value should be the first data point (seed)."""
        from src.indicators import calc_ema
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result = calc_ema(data, period=3)
        assert result[0] == pytest.approx(10.0, abs=1e-10)

    def test_ema_shorter_period_more_responsive(self):
        """Shorter EMA period = more responsive to recent changes."""
        from src.indicators import calc_ema
        n = 100
        # Flat then spike
        data = np.concatenate([np.full(80, 100.0), np.full(20, 150.0)])

        ema5 = calc_ema(data, period=5)
        ema20 = calc_ema(data, period=20)

        # EMA(5) should have risen more toward 150 than EMA(20) at the end
        assert ema5[-1] > ema20[-1], (
            f"EMA(5) should be more responsive: ema5={ema5[-1]:.2f}, ema20={ema20[-1]:.2f}"
        )
