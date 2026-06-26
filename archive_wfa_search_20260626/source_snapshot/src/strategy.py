"""
非对称策略信号生成。

这是EA的**核心逻辑模块**。它生成入场信号，
计算初始止损/止盈水平，并提供移动止损计算。

非对称性（有意为之 — 请勿合并）:
  - **多头入场**:  PSAR上穿前一根K线高点 → 买入止损挂单
  - **空头入场**: PSAR从上穿高点的看跌翻转 → 市价执行
  - **多头移动止损**:  基于ATR（动态，适应波动率）
  - **空头移动止损**:  固定点数（静态，以美元计）

设计规则:
  - 无前视偏差 — 所有计算仅使用截至信号K线索引的数据。
  - 所有数值参数从*config*字典读取 — 无硬编码。
  - 无pandas依赖 — 纯NumPy。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.indicators import calc_ema

# ---------------------------------------------------------------------------
# 数据类型
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    """交易入场信号。

    属性:
        type: ``'long'``（多头）或 ``'short'``（空头）。
        bar_index: 触发条件首次满足的K线的基于零的索引。
        entry_type: ``'buy_stop'``（多头，挂单）或 ``'market'``（空头，市价）。
        entry_price: 目标入场价格（美元）。
        sl_price: 初始止损价格（美元）。
        tp_price: 止盈价格（美元）。
    """

    type: str
    bar_index: int
    entry_type: str
    entry_price: float
    sl_price: float
    tp_price: float


# ---------------------------------------------------------------------------
# 公共API — 信号生成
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
    """通过扫描所有K线生成入场信号。

    多头入场（买入止损单）:
        当 **PSAR上穿前一根K线高点** 时触发::

            psar[i] > high[i-1]  AND  psar[i-1] <= high[i-2]

        买入止损价格默认 = ``high[i] + buy_stop_offset_points × 0.01``。
        若 ``risk.long_entry_price_mode`` 为 ``"sar"``，则使用
        ``psar[i] + buy_stop_offset_points × 0.01``。

     空头入场（市价）:
        当 **PSAR看跌翻转（从下穿上价格）** 时触发::

            psar[i] > high[i]  AND  psar[i-1] < high[i-1]

        入场价格 = ``close[i]``（作为下一根K线开盘价的代理）。

    两种入场类型均使用第*i*根K线（信号K线）的ATR值计算止损/止盈，
    **而非**任何未来K线。

    参数:
        high:           最高价一维数组。
        low:            最低价一维数组（仅作为占位传递）。
        close:          收盘价一维数组。
        psar:           抛物线SAR值一维数组。
        macd_histogram: MACD柱状图值一维数组（保留签名兼容性，空头不再使用）。
        atr_short:      短周期ATR值一维数组。
        atr_long:       长周期ATR值一维数组。
         config:         合并后的配置字典（参见 :mod:`src.config`）。

    返回:
        按时间顺序（``bar_index``）排列的 :class:`Signal` 对象列表。
    """
    # ── 提取配置 ─────────────────────────────────────────────────
    sl_mult = config["atr"]["sl_multiplier"]
    tp_mult = config["atr"]["tp_multiplier"]
    offset_pts = config["risk"]["buy_stop_offset_points"]
    offset_dollar = offset_pts * 0.01  # XAUUSD 1点 = $0.01
    long_entry_mode = config["risk"].get("long_entry_price_mode", "signal_high")
    enable_long = config["risk"].get("enable_long", True)
    enable_short = config["risk"].get("enable_short", True)
    long_macd_filter = config["macd"].get("long_filter_enabled", False)
    long_macd_min = float(config["macd"].get("long_histogram_min", 0.0))
    long_macd_min_bars = int(config["macd"].get("long_histogram_min_bars", 1))
    short_macd_filter = config["macd"].get("short_filter_enabled", False)
    short_macd_max = float(config["macd"].get("short_histogram_max", 0.0))
    short_macd_max_bars = int(config["macd"].get("short_histogram_max_bars", 1))
    trend_config = config.get("trend", {})
    long_ema_filter = trend_config.get("long_ema_filter_enabled", False)
    short_ema_filter = trend_config.get("short_ema_filter_enabled", False)
    ema_distance_filter = trend_config.get("ema_distance_filter_enabled", False)
    long_distance_min = float(trend_config.get("long_close_ema_distance_min", -float("inf")))
    long_distance_max = float(trend_config.get("long_close_ema_distance_max", float("inf")))
    short_distance_min = float(trend_config.get("short_close_ema_distance_min", -float("inf")))
    short_distance_max = float(trend_config.get("short_close_ema_distance_max", float("inf")))
    long_ema = None
    short_ema = None
    if long_ema_filter or ema_distance_filter:
        long_ema = calc_ema(close, int(trend_config.get("long_ema_period", 200)))
    if short_ema_filter or ema_distance_filter:
        short_ema = calc_ema(close, int(trend_config.get("short_ema_period", 200)))
    volatility_config = config.get("volatility", {})
    atr_ratio_filter = volatility_config.get("atr_ratio_filter_enabled", False)
    long_atr_ratio_min = float(volatility_config.get("long_atr_ratio_min", 0.0))
    long_atr_ratio_max = float(volatility_config.get("long_atr_ratio_max", float("inf")))
    short_atr_ratio_min = float(volatility_config.get("short_atr_ratio_min", 0.0))
    short_atr_ratio_max = float(volatility_config.get("short_atr_ratio_max", float("inf")))

    n = len(high)
    signals: list[Signal] = []

    # 从第2根K线开始遍历 — PSAR多头条件需要 ``high[i-2]``。
    if enable_long:
        for i in range(2, n):
            # ── 跳过任一所需指标为NaN的K线 ──────────────
            required_values = [psar[i], psar[i - 1], atr_short[i], atr_long[i]]
            if long_macd_filter:
                start_idx = i - long_macd_min_bars + 1
                if start_idx < 0:
                    continue
                required_values.extend(macd_histogram[start_idx:i + 1])
            if long_ema_filter or ema_distance_filter:
                required_values.extend([close[i], long_ema[i]])
            if _any_nan(*required_values):
                continue

            # ── 多头：PSAR上穿前一根K线高点 ───────────────
            if psar[i] > high[i - 1] and psar[i - 1] <= high[i - 2]:
                if (
                    atr_ratio_filter
                    and not _atr_ratio_in_range(
                        atr_short[i],
                        atr_long[i],
                        long_atr_ratio_min,
                        long_atr_ratio_max,
                    )
                ):
                    continue
                if (
                    long_macd_filter
                    and not _macd_histogram_window_passes(
                        macd_histogram,
                        i,
                        long_macd_min,
                        long_macd_min_bars,
                    )
                ):
                    continue
                if long_ema_filter and close[i] <= long_ema[i]:
                    continue
                if (
                    ema_distance_filter
                    and not _ema_distance_in_range(
                        close[i],
                        long_ema[i],
                        long_distance_min,
                        long_distance_max,
                    )
                ):
                    continue
                entry_base = psar[i] if long_entry_mode == "sar" else high[i]
                entry_price = entry_base + offset_dollar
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

    # 生成空头信号 — PSAR看跌翻转检测（独立遍历）
    if enable_short:
        short_signals = _generate_short_signals_psar(
            high=high,
            close=close,
            psar=psar,
            atr_short=atr_short,
            atr_long=atr_long,
            sl_mult=sl_mult,
            tp_mult=tp_mult,
            macd_histogram=macd_histogram,
            short_macd_filter=short_macd_filter,
            short_macd_max=short_macd_max,
            short_macd_max_bars=short_macd_max_bars,
            short_ema=short_ema,
            short_ema_filter=short_ema_filter,
            ema_distance_filter=ema_distance_filter,
            short_distance_min=short_distance_min,
            short_distance_max=short_distance_max,
            atr_ratio_filter=atr_ratio_filter,
            short_atr_ratio_min=short_atr_ratio_min,
            short_atr_ratio_max=short_atr_ratio_max,
        )
        signals.extend(short_signals)
    return signals


# ---------------------------------------------------------------------------
# 公共API — 移动止损
# ---------------------------------------------------------------------------


def calc_long_trailing_stop(
    current_low: float,
    atr_short_current: float,
    current_sl: float,
    config: dict,
) -> float:
    """计算**多头**仓位的新移动止损。

    多头移动止损**基于ATR**::

        new_sl = current_low - (atr_short_current × long_trail_multiplier)

    移动止损**只能上移**（收紧）。绝不会下移（放宽）。
    返回 ``max(new_sl, current_sl)``。

    参数:
        current_low:        当前K线的最低价。
        atr_short_current:  当前K线的短周期ATR。
        current_sl:         当前（前一个）止损水平。
        config:             配置字典。

    返回:
        新的止损水平（美元）。
    """
    trail_mult = config["atr"]["long_trail_multiplier"]
    new_sl = current_low - atr_short_current * trail_mult
    # 绝不放宽 — 只收紧
    return max(new_sl, current_sl)


def calc_short_trailing_stop(
    current_high: float,
    current_sl: float,
    config: dict,
) -> float:
    """计算**空头**仓位的新移动止损。

    空头移动止损**基于固定点数**::

        new_sl = current_high + short_fixed_trail_points × 0.01

    移动止损**只能下移**（收紧）。绝不会上移（放宽）。
    返回 ``min(new_sl, current_sl)``。

    参数:
        current_high:   当前K线的最高价。
        current_sl:     当前（前一个）止损水平。
        config:         配置字典。

    返回:
        新的止损水平（美元）。
    """
    trail_pts = config["risk"]["short_fixed_trail_points"]
    trail_dollar = trail_pts * 0.01  # 1点 = $0.01
    new_sl = current_high + trail_dollar
    # 绝不放宽 — 只收紧
    return min(new_sl, current_sl)


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _generate_short_signals_psar(
    high: np.ndarray,
    close: np.ndarray,
    psar: np.ndarray,
    atr_short: np.ndarray,
    atr_long: np.ndarray,
    sl_mult: float,
    tp_mult: float,
    macd_histogram: np.ndarray,
    short_macd_filter: bool,
    short_macd_max: float,
    short_macd_max_bars: int,
    short_ema: np.ndarray | None,
    short_ema_filter: bool,
    ema_distance_filter: bool,
    short_distance_min: float,
    short_distance_max: float,
    atr_ratio_filter: bool,
    short_atr_ratio_min: float,
    short_atr_ratio_max: float,
) -> list[Signal]:
    """为PSAR看跌翻转生成空头信号。

    检测条件::

        psar[i] > high[i]  AND  psar[i-1] < high[i-1]

    PSAR从低于K线高点翻转到高于K线高点（看跌翻转），
    发出市价空头入场信号。

    参数:
        high:       最高价一维数组。
        close:      收盘价一维数组。
        psar:       抛物线SAR值一维数组。
        atr_short:  短周期ATR值一维数组。
        atr_long:   长周期ATR值一维数组。
        sl_mult:    止损ATR乘数。
        tp_mult:    止盈ATR乘数。

    返回:
        按时间顺序排列的空头 :class:`Signal` 对象列表。
    """
    n = len(high)
    signals: list[Signal] = []

    for i in range(1, n):
        required_values = [psar[i], psar[i - 1], atr_short[i], atr_long[i]]
        if short_macd_filter:
            start_idx = i - short_macd_max_bars + 1
            if start_idx < 0:
                continue
            required_values.extend(macd_histogram[start_idx:i + 1])
        if (short_ema_filter or ema_distance_filter) and short_ema is not None:
            required_values.extend([close[i], short_ema[i]])
        if _any_nan(*required_values):
            continue

        if psar[i] > high[i] and psar[i - 1] < high[i - 1]:
            if (
                atr_ratio_filter
                and not _atr_ratio_in_range(
                    atr_short[i],
                    atr_long[i],
                    short_atr_ratio_min,
                    short_atr_ratio_max,
                )
            ):
                continue
            if (
                short_macd_filter
                and not _macd_histogram_window_below(
                    macd_histogram,
                    i,
                    short_macd_max,
                    short_macd_max_bars,
                )
            ):
                continue
            if short_ema_filter and short_ema is not None and close[i] >= short_ema[i]:
                continue
            if (
                ema_distance_filter
                and short_ema is not None
                and not _ema_distance_in_range(
                    close[i],
                    short_ema[i],
                    short_distance_min,
                    short_distance_max,
                )
            ):
                continue
            entry_price = close[i]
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


def _any_nan(*values: float) -> bool:
    """如果任一*values*为NaN，返回``True``。"""
    return any(np.isnan(v) for v in values)


def _macd_histogram_window_passes(
    histogram: np.ndarray,
    end_index: int,
    minimum: float,
    bars: int,
) -> bool:
    """检查多头MACD动量过滤窗口是否全部高于阈值。"""
    start_index = end_index - bars + 1
    if start_index < 0:
        return False
    return bool(np.all(histogram[start_index:end_index + 1] > minimum))


def _macd_histogram_window_below(
    histogram: np.ndarray,
    end_index: int,
    maximum: float,
    bars: int,
) -> bool:
    """检查空头MACD动量过滤窗口是否全部低于阈值。"""
    start_index = end_index - bars + 1
    if start_index < 0:
        return False
    return bool(np.all(histogram[start_index:end_index + 1] < maximum))


def _atr_ratio_in_range(
    atr_short_value: float,
    atr_long_value: float,
    minimum: float,
    maximum: float,
) -> bool:
    """检查短ATR/长ATR是否落在指定区间。"""
    if np.isnan(atr_short_value) or np.isnan(atr_long_value):
        return False
    if atr_long_value <= 0:
        return False
    ratio = atr_short_value / atr_long_value
    return minimum <= ratio <= maximum


def _ema_distance_in_range(
    close_value: float,
    ema_value: float,
    minimum: float,
    maximum: float,
) -> bool:
    """检查 close-EMA 是否落在指定区间。"""
    if np.isnan(close_value) or np.isnan(ema_value):
        return False
    distance = close_value - ema_value
    return minimum <= distance <= maximum
