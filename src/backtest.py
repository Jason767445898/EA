"""
逐K线回测引擎。

模拟交易执行，包含挂单机制、仓位管理和权益曲线追踪。纯NumPy — 无pandas。

设计规则:
  - 按确定的规定顺序逐K线循环。
  - 先检查TP再检查SL（同根K线缺口场景：TP优先）。
  - 一次仅持有一个仓位 — 无金字塔加仓，无对冲。
  - 信号在下一根K线才可执行，避免使用信号K线收盘价成交。
  - 买入止损挂单在 *pending_order_expiry_bars* 后过期。
  - 点差、滑点、手续费、隔夜利息和重要数据过滤均从 *config* 字典读取。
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
# 数据类型
# ---------------------------------------------------------------------------


@dataclass
class Trade:
    """完成的一轮完整交易。

    属性:
        direction:   ``'long'``（多头）或 ``'short'``（空头）。
        entry_time:  入场K线的Datetime64时间。
        exit_time:   出场K线的Datetime64时间。
        entry_price: 成交价格（美元）。
        exit_price:  出场价格（美元）。
        entry_bar:   入场K线的基于零的索引。
        exit_bar:    出场K线的基于零的索引。
        pnl:         **账户美元**净盈亏（已扣除手续费与隔夜利息；点差/滑点通过成交价体现）。
        exit_reason: ``'stop_loss'``（止损）、``'take_profit'``（止盈）、``'trailing_stop'``（移动止损）、
                     ``'signal_reversal'``（信号反转）或 ``'end_of_data'``（数据结束）。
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
    """回测运行的汇总结果。

    属性:
        trades:        按时间顺序排列的 :class:`Trade` 记录列表。
        equity_curve:  每根K线的字典列表，包含键 ``date``、
            ``bar_index``、``equity``、``drawdown``、``position``。
        final_balance: 最终账户余额（初始资金 ± 盈亏总和）。
    """

    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[dict] = field(default_factory=list)
    final_balance: float = 10000.0


# ---------------------------------------------------------------------------
# 公共API
# ---------------------------------------------------------------------------


def run_backtest(
    data: dict[str, np.ndarray],
    signals: list[Signal],
    config: dict,
) -> BacktestResult:
    """逐K线回测引擎。

    使用规定的顺序处理*data*中的每一根K线（参见模块文档字符串）。
    信号在变为可执行时被消耗。

    参数:
        data:    字典，包含键 ``'date'``、``'open'``、``'high'``、
                 ``'low'``、``'close'``，以及可选的 ``'atr_short'``
                 （仅多头移动止损更新时需要）。
        signals: 来自 :func:`src.strategy.generate_signals` 的预生成的 :class:`Signal` 对象列表。
        config:  合并后的配置字典（参见 :mod:`src.config`）。

    返回:
        包含所有交易、权益曲线和最终余额的 :class:`BacktestResult`。
    """
    # ── 解包数组 ────────────────────────────────────────────────────
    dates = data["date"]
    high = data["high"]
    low = data["low"]
    close = data["close"]
    atr_short = data.get("atr_short", None)

    n = len(high)

    # ── 配置扩展 ────────────────────────────────────────────────────
    lot_size = config["risk"]["fixed_lot_size"]
    expiry_bars = config["risk"]["pending_order_expiry_bars"]
    execution = config.get("execution", {})
    entry_commission = float(execution.get("entry_commission", 0.0))
    exit_commission = float(execution.get("exit_commission", 0.0))
    spread_half = float(execution.get("spread_points", 0.0)) * 0.01 / 2.0
    slippage_dollar = float(execution.get("slippage_points", 0.0)) * 0.01
    long_swap = float(execution.get("long_swap_per_lot_per_day", 0.0))
    short_swap = float(execution.get("short_swap_per_lot_per_day", 0.0))

    # ── 可变状态 ────────────────────────────────────────────────────
    balance: float = 10000.0
    position: dict | None = None
    pending_order: dict | None = None
    trades: list[Trade] = []
    equity_curve: list[dict] = []

    # 按bar_index索引信号以实现O(1)查找。
    sig_map: dict[int, list[Signal]] = {}
    for s in signals:
        sig_map.setdefault(s.bar_index, []).append(s)

    # ── 嵌套辅助函数（闭包捕获可变状态） ────────────────────────

    def _hhmm_to_minutes(value: str) -> int:
        hour_s, minute_s = value.split(":", 1)
        return int(hour_s) * 60 + int(minute_s)

    def _is_news_blocked(bar_index: int) -> bool:
        """判断执行K线是否落入重要数据避开窗口。"""
        news_cfg = config.get("news_filter", {})
        if not news_cfg.get("enabled", False):
            return False

        dt = dates[bar_index].astype("datetime64[m]")
        day = dt.astype("datetime64[D]")
        minutes = int((dt - day) / np.timedelta64(1, "m"))
        # numpy day ordinal 1970-01-01 为周四；转成 Monday=0。
        weekday = int((day.astype(int) + 3) % 7)

        for window in news_cfg.get("avoid_windows", []):
            wday = window.get("weekday")
            if wday is not None and int(wday) != weekday:
                continue

            start_min = _hhmm_to_minutes(window.get("start", "00:00"))
            end_min = _hhmm_to_minutes(window.get("end", "00:00"))
            if start_min <= end_min:
                if start_min <= minutes < end_min:
                    return True
            else:
                if minutes >= start_min or minutes < end_min:
                    return True
        return False

    def _entry_fill_price(direction: str, base_price: float) -> float:
        """按方向将点差和滑点计入建仓价。"""
        if direction == "long":
            return base_price + spread_half + slippage_dollar
        return base_price - spread_half - slippage_dollar

    def _exit_fill_price(direction: str, base_price: float) -> float:
        """按方向将点差和滑点计入平仓价。"""
        if direction == "long":
            return base_price - spread_half - slippage_dollar
        return base_price + spread_half + slippage_dollar

    def _swap_pnl(pos: dict, exit_bar: int) -> float:
        """按实际持仓时长折算隔夜利息。"""
        entry_dt = dates[pos["entry_bar"]].astype("datetime64[m]")
        exit_dt = dates[exit_bar].astype("datetime64[m]")
        minutes_held = max(0.0, float((exit_dt - entry_dt) / np.timedelta64(1, "m")))
        days_held = minutes_held / (24.0 * 60.0)
        rate = long_swap if pos["direction"] == "long" else short_swap
        return rate * lot_size * days_held

    def _open_pos(
        direction: str,
        entry_price: float,
        entry_bar: int,
        sl_price: float,
        tp_price: float,
    ) -> None:
        nonlocal position, balance
        position = {
            "direction": direction,
            "entry_price": entry_price,
            "entry_bar": entry_bar,
            "sl": sl_price,
            "tp": tp_price,
        }
        balance -= entry_commission

    def _close_pos(
        exit_price: float,
        exit_bar: int,
        exit_reason: str,
    ) -> None:
        nonlocal position, balance

        pos = position
        if pos is None:
            return

        actual_exit_price = _exit_fill_price(pos["direction"], exit_price)
        if pos["direction"] == "long":
            pnl = (actual_exit_price - pos["entry_price"]) * lot_size * 100.0
        else:
            pnl = (pos["entry_price"] - actual_exit_price) * lot_size * 100.0

        pnl += _swap_pnl(pos, exit_bar) - exit_commission

        balance += pnl

        trades.append(Trade(
            direction=pos["direction"],
            entry_time=dates[pos["entry_bar"]],
            exit_time=dates[exit_bar],
            entry_price=pos["entry_price"],
            exit_price=actual_exit_price,
            entry_bar=pos["entry_bar"],
            exit_bar=exit_bar,
            pnl=round(pnl, 2),
            exit_reason=exit_reason,
        ))
        position = None

    # ── K线循环 ─────────────────────────────────────────────────────────
    peak_equity = balance

    for i in range(n):
        # (a) 检查挂单买入止损是否成交
        if pending_order is not None:
            if high[i] >= pending_order["price"]:
                _open_pos(
                    direction="long",
                    entry_price=_entry_fill_price("long", pending_order["price"]),
                    entry_bar=i,
                    sl_price=pending_order["sl_price"],
                    tp_price=pending_order["tp_price"],
                )
                pending_order = None

        _pos = position  # local alias; may be None

        # (b) 取消过期的挂单
        if pending_order is not None:
            if pending_order["bar_index"] + expiry_bars < i:
                pending_order = None

        # (c) 管理已开多头仓位
        if _pos is not None and _pos["direction"] == "long":
            if high[i] >= _pos["tp"]:
                _close_pos(exit_price=_pos["tp"], exit_bar=i,
                           exit_reason="take_profit")
            elif low[i] <= _pos["sl"]:
                _close_pos(exit_price=_pos["sl"], exit_bar=i,
                           exit_reason="stop_loss")
            else:
                # 更新移动止损
                if atr_short is not None and not np.isnan(atr_short[i]):
                    new_sl = calc_long_trailing_stop(
                        current_low=low[i],
                        atr_short_current=atr_short[i],
                        current_sl=_pos["sl"],
                        config=config,
                    )
                    if new_sl > _pos["sl"]:
                        _pos["sl"] = new_sl

        # 刷新别名 — 仓位可能在(c)中已平仓
        _pos = position

        # (d) 管理已开空头仓位
        if _pos is not None and _pos["direction"] == "short":
            if low[i] <= _pos["tp"]:
                _close_pos(exit_price=_pos["tp"], exit_bar=i,
                           exit_reason="take_profit")
            elif high[i] >= _pos["sl"]:
                _close_pos(exit_price=_pos["sl"], exit_bar=i,
                           exit_reason="stop_loss")
            else:
                # 更新移动止损
                new_sl = calc_short_trailing_stop(
                    current_high=high[i],
                    current_sl=_pos["sl"],
                    config=config,
                )
                if new_sl < _pos["sl"]:
                    _pos["sl"] = new_sl

        # 刷新别名 — 仓位可能在(d)中已平仓
        _pos = position

        # (e) 处理当前K线的新信号
        for sig in sig_map.get(i, []):
            if position is not None:
                break  # 一次仅持有一个仓位
            execution_bar = i + 1
            if execution_bar >= n:
                break
            if _is_news_blocked(execution_bar):
                continue
            if sig.type == "long" and sig.entry_type == "buy_stop":
                pending_order = {
                    "bar_index": execution_bar,
                    "price": sig.entry_price,
                    "type": "buy_stop",
                    "sl_price": sig.sl_price,
                    "tp_price": sig.tp_price,
                }
            elif sig.type == "short" and sig.entry_type == "market":
                _open_pos(
                    direction="short",
                    entry_price=_entry_fill_price("short", data["open"][execution_bar]),
                    entry_bar=execution_bar,
                    sl_price=sig.sl_price,
                    tp_price=sig.tp_price,
                )

        # (e)中可能开仓后刷新别名
        _pos = position

        # (f) 记录权益点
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
            "date": np.datetime_as_string(dates[i], unit="m"),
            "bar_index": i,
            "equity": round(equity, 2),
            "drawdown": round(drawdown, 6),
            "position": pos_label,
        })

    # ── 数据结束时强制平仓 ──────────────────────────────────────────
    if position is not None:
        last_i = n - 1
        _close_pos(
            exit_price=close[last_i],
            exit_bar=last_i,
            exit_reason="end_of_data",
        )
        # 更新最后一个权益点 — 无未实现盈亏
        equity = balance
        if equity > peak_equity:
            peak_equity = equity
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        equity_curve[-1] = {
            "date": np.datetime_as_string(dates[last_i], unit="m"),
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
