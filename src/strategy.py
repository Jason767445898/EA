"""
Asymmetric strategy signal generation.

This is the **core logic module** of the EA. It generates entry signals,
computes initial stop-loss / take-profit levels, and provides trailing-stop
calculations.

Asymmetry (intentional — do NOT collapse):
  - **Long entry**:  PSAR crosses above prior candle's high → Buy Stop pending order
  - **Short entry**: MACD histogram crosses below zero → market execution
  - **Long trailing**:  ATR-based (dynamic, adapts to volatility)
  - **Short trailing**: Fixed-point (static, in dollars)

Design rules:
  - No look-ahead — all calculations use data up to and including the
    signal bar index.
  - All numeric parameters read from the *config* dict — nothing hardcoded.
  - No pandas dependency — pure NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    """A trading entry signal.

    Attributes:
        type: ``'long'`` or ``'short'``.
        bar_index: 0-based index of the bar where the trigger condition
            was first met.
        entry_type: ``'buy_stop'`` (long, pending) or ``'market'`` (short).
        entry_price: Target entry price in dollars.
        sl_price: Initial stop-loss price in dollars.
        tp_price: Take-profit price in dollars.
    """

    type: str
    bar_index: int
    entry_type: str
    entry_price: float
    sl_price: float
    tp_price: float


# ---------------------------------------------------------------------------
# Public API — signal generation
# ---------------------------------------------------------------------------


def generate_signals(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    psar: np.ndarray,
    macd_histogram: np.ndarray,
    atr_short: np.ndarray,
    atr_long: np.ndarray,
    config: dict,
) -> list[Signal]:
    """Generate entry signals by scanning all bars.

    Long entry (Buy Stop):
        Triggered when **PSAR crosses above the prior candle's high**::

            psar[i] > high[i-1]  AND  psar[i-1] <= high[i-2]

        Buy Stop price = ``high[i] + buy_stop_offset_points × 0.01``.

    Short entry (Market):
        Triggered when **MACD histogram crosses below zero**::

            histogram[i] < 0  AND  histogram[i-1] >= 0

        Entry price = ``close[i]`` (proxy for next bar's open).

    Both entry types compute SL / TP from the ATR values at bar *i*
    (the signal bar), **not** from any future bar.

    Args:
        high:           1-D array of high prices.
        low:            1-D array of low prices (unused except as passthrough).
        close:          1-D array of closing prices.
        psar:           1-D array of Parabolic SAR values.
        macd_histogram: 1-D array of MACD histogram values.
        atr_short:      1-D array of short-period ATR values.
        atr_long:       1-D array of long-period ATR values.
        config:         Merged configuration dict (see :mod:`src.config`).

    Returns:
        List of :class:`Signal` objects in chronological order
        (by ``bar_index``).
    """
    # ── config extraction ─────────────────────────────────────────────────
    sl_mult = config["atr"]["sl_multiplier"]
    tp_mult = config["atr"]["tp_multiplier"]
    offset_pts = config["risk"]["buy_stop_offset_points"]
    offset_dollar = offset_pts * 0.01  # 1 point = $0.01 for XAUUSD

    n = len(high)
    signals: list[Signal] = []

    # Iterate from bar 2 onward — PSAR long condition needs ``high[i-2]``.
    for i in range(2, n):
        # ── skip bars where any required indicator is NaN ──────────────
        if _any_nan(psar[i], psar[i - 1], macd_histogram[i],
                    macd_histogram[i - 1], atr_short[i], atr_long[i]):
            continue

        # ── Long: PSAR crosses above prior candle's high ───────────────
        if psar[i] > high[i - 1] and psar[i - 1] <= high[i - 2]:
            entry_price = high[i] + offset_dollar
            sl_price = entry_price - atr_short[i] * sl_mult
            tp_price = entry_price + atr_long[i] * tp_mult

            signals.append(Signal(
                type="long",
                bar_index=i,
                entry_type="buy_stop",
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
            ))

        # ── Short: MACD histogram crosses below zero ──────────────────
        if macd_histogram[i] < 0 and macd_histogram[i - 1] >= 0:
            entry_price = close[i]  # proxy for next bar's open
            sl_price = entry_price + atr_short[i] * sl_mult
            tp_price = entry_price - atr_long[i] * tp_mult

            signals.append(Signal(
                type="short",
                bar_index=i,
                entry_type="market",
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
            ))

    return signals


# ---------------------------------------------------------------------------
# Public API — trailing stops
# ---------------------------------------------------------------------------


def calc_long_trailing_stop(
    current_low: float,
    atr_short_current: float,
    current_sl: float,
    config: dict,
) -> float:
    """Calculate the new trailing stop for a **long** position.

    Long trailing is **ATR-based**::

        new_sl = current_low - (atr_short_current × long_trail_multiplier)

    The trailing stop **only moves UP** (tightens).  It never moves down
    (widen).  Returns ``max(new_sl, current_sl)``.

    Args:
        current_low:        The low price of the current bar.
        atr_short_current:  Short-period ATR at the current bar.
        current_sl:         The current (previous) stop-loss level.
        config:             Configuration dict.

    Returns:
        The new stop-loss level (in dollars).
    """
    trail_mult = config["atr"]["long_trail_multiplier"]
    new_sl = current_low - atr_short_current * trail_mult
    # Never widen — only tighten
    return max(new_sl, current_sl)


def calc_short_trailing_stop(
    current_high: float,
    current_sl: float,
    config: dict,
) -> float:
    """Calculate the new trailing stop for a **short** position.

    Short trailing is **fixed-point**::

        new_sl = current_high + short_fixed_trail_points × 0.01

    The trailing stop **only moves DOWN** (tightens).  It never moves up
    (widen).  Returns ``min(new_sl, current_sl)``.

    Args:
        current_high:   The high price of the current bar.
        current_sl:     The current (previous) stop-loss level.
        config:         Configuration dict.

    Returns:
        The new stop-loss level (in dollars).
    """
    trail_pts = config["risk"]["short_fixed_trail_points"]
    trail_dollar = trail_pts * 0.01  # 1 point = $0.01
    new_sl = current_high + trail_dollar
    # Never widen — only tighten
    return min(new_sl, current_sl)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _any_nan(*values: float) -> bool:
    """Return ``True`` if any of *values* is NaN."""
    return any(np.isnan(v) for v in values)
