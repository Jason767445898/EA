"""
逐K线回测引擎。

模拟交易执行，包含挂单机制、仓位管理和权益曲线追踪。纯NumPy — 无pandas。

设计规则:
  - 按确定的规定顺序逐K线循环。
  - 先检查TP再检查SL（同根K线缺口场景：TP优先）。
  - 一次仅持有一个仓位 — 无金字塔加仓，无对冲。
  - 买入止损挂单在 *pending_order_expiry_bars* 后过期。
  - 所有数值参数从 *config* 字典读取。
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
        pnl:         **账户美元**盈亏（毛值，无佣金）。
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

    # ── K线循环 ─────────────────────────────────────────────────────────
    peak_equity = balance

    for i in range(n):
        # (a) 检查挂单买入止损是否成交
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
