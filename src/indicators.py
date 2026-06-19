"""
Pure NumPy technical indicator calculations.

Indicators:
  calc_ema  — Exponential Moving Average
  calc_atr  — Average True Range (Wilder's smoothing)
  calc_psar — Parabolic SAR
  calc_macd — MACD (Moving Average Convergence Divergence)

All functions accept and return numpy arrays. No pandas dependency.
"""

import numpy as np


# =============================================================================
# EMA — Exponential Moving Average
# =============================================================================

def calc_ema(data: np.ndarray, period: int) -> np.ndarray:
    """
    Exponential Moving Average.

    Uses alpha = 2 / (period + 1).  Seeded with the first data point.

    Args:
        data: 1-D array of prices.
        period: EMA lookback period.

    Returns:
        1-D array same length as input.
    """
    data = np.asarray(data, dtype=np.float64)
    n = len(data)
    result = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return result

    alpha = 2.0 / (period + 1.0)
    result[0] = data[0]

    # Recurrence: EMA_i = alpha * price_i + (1 - alpha) * EMA_{i-1}
    for i in range(1, n):
        result[i] = alpha * data[i] + (1.0 - alpha) * result[i - 1]

    return result


# =============================================================================
# ATR — Average True Range (Wilder's smoothing)
# =============================================================================

def calc_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """
    Average True Range — Wilder's smoothing method.

    True Range:
        TR = max(high - low, |high - prev_close|, |low - prev_close|)

    First ATR value (at index `period - 1`) is the simple mean of the
    first `period` TR values.  Subsequent values use Wilder's smoothing:
        ATR_i = (ATR_{i-1} * (period - 1) + TR_i) / period

    The first `period` bars are **NaN** (warm-up).

    Args:
        high:  1-D array of high prices.
        low:   1-D array of low prices.
        close: 1-D array of closing prices.
        period: ATR lookback period (default 14).

    Returns:
        1-D array same length as input.  First `period` values are NaN.
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = len(high)

    result = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return result

    # True Range — starts at bar 1 (need prev_close).
    # tr[j] corresponds to bar j+1 (j from 0 to n-2).
    prev_close = close[:-1]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - prev_close),
            np.abs(low[1:] - prev_close),
        ),
    )

    # First ATR = simple average of first `period` TR values
    first_atr = np.mean(tr[:period])
    result[period] = first_atr

    # Wilder's smoothing for remaining bars
    for i in range(period + 1, n):
        tr_idx = i - 1  # tr index for bar i
        result[i] = (result[i - 1] * (period - 1) + tr[tr_idx]) / period

    return result


# =============================================================================
# PSAR — Parabolic SAR
# =============================================================================

def calc_psar(
    high: np.ndarray,
    low: np.ndarray,
    step: float = 0.02,
    maximum: float = 0.2,
) -> np.ndarray:
    """
    Parabolic SAR (Stop and Reverse).

    Determines initial trend from the first two closing prices:
        - If close[1] > close[0] → uptrend
        - Otherwise → downtrend

    In an uptrend:
        SAR_new = SAR_prev + AF * (EP - SAR_prev)
        EP = highest high seen in this trend
        On reversal (low < SAR_prev): switch to downtrend, SAR = EP

    In a downtrend:
        SAR_new = SAR_prev - AF * (SAR_prev - EP)
        EP = lowest low seen in this trend
        On reversal (high > SAR_prev): switch to uptrend, SAR = EP

    Acceleration Factor (AF):
        Starts at `step`, increments by `step` each time a new EP is
        reached, capped at `maximum`.

    Acceleration constraint:
        Uptrend:   SAR cannot be above the prior two lows.
        Downtrend: SAR cannot be below the prior two highs.

    Args:
        high: 1-D array of high prices.
        low:  1-D array of low prices.
        step: Acceleration factor step (default 0.02).
        maximum: Maximum acceleration factor (default 0.2).

    Returns:
        1-D array same length as input.
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    n = len(high)

    result = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return result

    # --- Determine initial trend from first two bars ----------------
    # We use high/low to infer "close" direction when close is not
    # available — for robustness, just use the midpoints:
    c0 = (high[0] + low[0]) / 2.0
    c1 = (high[1] + low[1]) / 2.0

    if c1 > c0:
        # Uptrend
        trend = 1
        ep = max(high[0], high[1])  # extreme point (highest high)
        result[0] = min(low[0], low[1])
    else:
        # Downtrend
        trend = -1
        ep = min(low[0], low[1])  # extreme point (lowest low)
        result[0] = max(high[0], high[1])

    af = step  # acceleration factor

    # --- Iterate through remaining bars -----------------------------
    for i in range(1, n):
        prev_sar = result[i - 1]

        if trend == 1:  # ----------- UPTREND ------------------------
            # Compute candidate SAR
            sar_candidate = prev_sar + af * (ep - prev_sar)

            # Acceleration constraint: SAR cannot be above prior two lows
            if i >= 2:
                sar_candidate = min(sar_candidate, low[i - 1], low[i - 2])
            elif i >= 1:
                sar_candidate = min(sar_candidate, low[i - 1])

            # SAR cannot be inside the current bar (more conservative)
            sar_candidate = min(sar_candidate, low[i])

            # Reversal check: did price cross the *previous* SAR?
            if low[i] < prev_sar:
                # REVERSAL → downtrend
                result[i] = ep  # SAR becomes prior uptrend's extreme high
                trend = -1
                ep = low[i]
                af = step
            else:
                result[i] = sar_candidate
                # Update EP and AF
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + step, maximum)

        else:  # trend == -1  ------ DOWNTREND -----------------------
            # Compute candidate SAR
            sar_candidate = prev_sar - af * (prev_sar - ep)

            # Acceleration constraint: SAR cannot be below prior two highs
            if i >= 2:
                sar_candidate = max(sar_candidate, high[i - 1], high[i - 2])
            elif i >= 1:
                sar_candidate = max(sar_candidate, high[i - 1])

            # SAR cannot be inside the current bar
            sar_candidate = max(sar_candidate, high[i])

            # Reversal check
            if high[i] > prev_sar:
                # REVERSAL → uptrend
                result[i] = ep  # SAR becomes prior downtrend's extreme low
                trend = 1
                ep = high[i]
                af = step
            else:
                result[i] = sar_candidate
                # Update EP and AF
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + step, maximum)

    return result


# =============================================================================
# MACD — Moving Average Convergence Divergence
# =============================================================================

def calc_macd(
    close: np.ndarray,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    MACD (Moving Average Convergence Divergence).

        MACD Line  = EMA(close, fast) - EMA(close, slow)
        Signal Line = EMA(MACD Line, signal)
        Histogram   = MACD Line - Signal Line

    All EMAs use the standard alpha = 2 / (period + 1).

    Args:
        close:  1-D array of closing prices.
        fast:   Fast EMA period (default 12).
        slow:   Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        Tuple of three 1-D arrays: (macd_line, signal_line, histogram).
        All have the same length as the input.
    """
    close = np.asarray(close, dtype=np.float64)

    ema_fast = calc_ema(close, fast)
    ema_slow = calc_ema(close, slow)

    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram
