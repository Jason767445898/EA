"""
Bar-by-bar backtest engine.

Simulates trade execution with pending order mechanics, position
management, and equity curve tracking.  Pure NumPy — no pandas.

Design rules:
  - Bar-by-bar loop in a deterministic, prescribed order.
  - TP is checked before SL (same bar gap scenarios: TP wins).
  - One position at a time — no pyramiding, no hedging.
  - Pending Buy Stop orders expire after *pending_order_expiry_bars*.
  - All numeric parameters read from the *config* dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.strategy import (
    Signal,
    calc_long_trailing_stop,
    calc_short_trailing_stop,
)

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Trade:
    """A completed round-trip trade.

    Attributes:
        direction:   ``'long'`` or ``'short'``.
        entry_time:  Datetime64 of the entry bar.
        exit_time:   Datetime64 of the exit bar.
        entry_price: Fill price (dollars).
        exit_price:  Exit price (dollars).
        entry_bar:   0-based index of the entry bar.
        exit_bar:    0-based index of the exit bar.
        pnl:         Profit/loss in **account dollars** (gross, no commission).
        exit_reason: ``'stop_loss'``, ``'take_profit'``, ``'trailing_stop'``,
                     ``'signal_reversal'``, or ``'end_of_data'``.
    """

    direction: str
    entry_time: np.datetime64
    exit_time: np.datetime64
    entry_price: float
    exit_price: float
    entry_bar: int
    exit_bar: int
    pnl: float
    exit_reason: str


@dataclass
class BacktestResult:
    """Aggregate result of a backtest run.

    Attributes:
        trades:        List of :class:`Trade` records, chronologically ordered.
        equity_curve:  List of per-bar dicts with keys ``bar_index``,
                       ``equity``, ``drawdown``, ``position``.
        final_balance: Ending account balance (initial capital ± sum of PnLs).
    """

    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[dict] = field(default_factory=list)
    final_balance: float = 10000.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_backtest(
    data: dict[str, np.ndarray],
    signals: list[Signal],
    config: dict,
) -> BacktestResult:
    """Bar-by-bar backtest engine.

    Processes every bar in *data* using the prescribed order (see module
    docstring).  Signals are consumed as they become actionable.

    Args:
        data:    Dict with keys ``'date'``, ``'open'``, ``'high'``,
                 ``'low'``, ``'close'``, and optionally ``'atr_short'``
                 (required only for long trailing-stop updates).
        signals: Pre-generated list of :class:`Signal` objects from
                 :func:`src.strategy.generate_signals`.
        config:  Merged configuration dict (see :mod:`src.config`).

    Returns:
        A :class:`BacktestResult` with all trades, the equity curve, and
        the final balance.
    """
    # ── unpack arrays ────────────────────────────────────────────────────
    dates = data["date"]
    high = data["high"]
    low = data["low"]
    close = data["close"]
    atr_short = data.get("atr_short", None)

    n = len(high)

    # ── config extras ────────────────────────────────────────────────────
    lot_size = config["risk"]["fixed_lot_size"]
    expiry_bars = config["risk"]["pending_order_expiry_bars"]

    # ── mutable state ────────────────────────────────────────────────────
    balance: float = 10000.0
    position: dict | None = None
    pending_order: dict | None = None
    trades: list[Trade] = []
    equity_curve: list[dict] = []

    # Index signals by their bar_index for O(1) lookup.
    sig_map: dict[int, list[Signal]] = {}
    for s in signals:
        sig_map.setdefault(s.bar_index, []).append(s)

    # ── nested helpers (close over mutable state) ────────────────────────

    def _open_pos(
        direction: str,
        entry_price: float,
        entry_bar: int,
        sl_price: float,
        tp_price: float,
    ) -> None:
        nonlocal position
        position = {
            "direction": direction,
            "entry_price": entry_price,
            "entry_bar": entry_bar,
            "sl": sl_price,
            "tp": tp_price,
        }

    def _close_pos(
        exit_price: float,
        exit_bar: int,
        exit_reason: str,
    ) -> None:
        nonlocal position, balance

        pos = position
        if pos is None:
            return

        if pos["direction"] == "long":
            pnl = (exit_price - pos["entry_price"]) * lot_size * 100.0
        else:
            pnl = (pos["entry_price"] - exit_price) * lot_size * 100.0

        balance += pnl

        trades.append(Trade(
            direction=pos["direction"],
            entry_time=dates[pos["entry_bar"]],
            exit_time=dates[exit_bar],
            entry_price=pos["entry_price"],
            exit_price=exit_price,
            entry_bar=pos["entry_bar"],
            exit_bar=exit_bar,
            pnl=round(pnl, 2),
            exit_reason=exit_reason,
        ))
        position = None

    # ── bar loop ─────────────────────────────────────────────────────────
    peak_equity = balance

    for i in range(n):
        # (a)  Check pending Buy Stop fill
        if pending_order is not None:
            if high[i] >= pending_order["price"]:
                _open_pos(
                    direction="long",
                    entry_price=pending_order["price"],
                    entry_bar=i,
                    sl_price=pending_order["sl_price"],
                    tp_price=pending_order["tp_price"],
                )
                pending_order = None

        _pos = position  # local alias; may be None

        # (b)  Cancel expired pending orders
        if pending_order is not None:
            if pending_order["bar_index"] + expiry_bars < i:
                pending_order = None

        # (c)  Manage open long position
        if _pos is not None and _pos["direction"] == "long":
            if high[i] >= _pos["tp"]:
                _close_pos(exit_price=_pos["tp"], exit_bar=i,
                           exit_reason="take_profit")
            elif low[i] <= _pos["sl"]:
                _close_pos(exit_price=_pos["sl"], exit_bar=i,
                           exit_reason="stop_loss")
            else:
                # Update trailing stop
                if atr_short is not None and not np.isnan(atr_short[i]):
                    new_sl = calc_long_trailing_stop(
                        current_low=low[i],
                        atr_short_current=atr_short[i],
                        current_sl=_pos["sl"],
                        config=config,
                    )
                    if new_sl > _pos["sl"]:
                        _pos["sl"] = new_sl

        # Refresh alias — position may have closed in (c)
        _pos = position

        # (d)  Manage open short position
        if _pos is not None and _pos["direction"] == "short":
            if low[i] <= _pos["tp"]:
                _close_pos(exit_price=_pos["tp"], exit_bar=i,
                           exit_reason="take_profit")
            elif high[i] >= _pos["sl"]:
                _close_pos(exit_price=_pos["sl"], exit_bar=i,
                           exit_reason="stop_loss")
            else:
                # Update trailing stop
                new_sl = calc_short_trailing_stop(
                    current_high=high[i],
                    current_sl=_pos["sl"],
                    config=config,
                )
                if new_sl < _pos["sl"]:
                    _pos["sl"] = new_sl

        # Refresh alias — position may have closed in (d)
        _pos = position

        # (e)  Process new signals at this bar
        for sig in sig_map.get(i, []):
            if position is not None:
                break  # one position at a time
            if sig.type == "long" and sig.entry_type == "buy_stop":
                pending_order = {
                    "bar_index": i,
                    "price": sig.entry_price,
                    "type": "buy_stop",
                    "sl_price": sig.sl_price,
                    "tp_price": sig.tp_price,
                }
            elif sig.type == "short" and sig.entry_type == "market":
                _open_pos(
                    direction="short",
                    entry_price=sig.entry_price,
                    entry_bar=i,
                    sl_price=sig.sl_price,
                    tp_price=sig.tp_price,
                )

        # Refresh alias after possible open in (e)
        _pos = position

        # (f)  Record equity point
        unrealized = 0.0
        if _pos is not None:
            mark = close[i]
            if _pos["direction"] == "long":
                unrealized = (mark - _pos["entry_price"]) * lot_size * 100.0
            else:
                unrealized = (_pos["entry_price"] - mark) * lot_size * 100.0

        equity = balance + unrealized
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

        pos_label = _pos["direction"] if _pos is not None else "none"

        equity_curve.append({
            "bar_index": i,
            "equity": round(equity, 2),
            "drawdown": round(drawdown, 6),
            "position": pos_label,
        })

    # ── end-of-data force close ──────────────────────────────────────────
    if position is not None:
        last_i = n - 1
        _close_pos(
            exit_price=close[last_i],
            exit_bar=last_i,
            exit_reason="end_of_data",
        )
        # Update the last equity point — no unrealized PnL
        equity = balance
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        equity_curve[-1] = {
            "bar_index": last_i,
            "equity": round(equity, 2),
            "drawdown": round(drawdown, 6),
            "position": "none",
        }

    return BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        final_balance=round(balance, 2),
    )
