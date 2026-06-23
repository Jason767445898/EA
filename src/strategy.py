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
    adx: np.ndarray | None = None,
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

    市场状态过滤（可选）:
        若提供了*adx*数组，当 ``adx[i] > state_filter.adx_threshold``
        **且** ``ATR/close% > state_filter.atr_pct_threshold`` 时，
        跳过该K线的信号生成（过滤掉强趋势下的高波动行情）。

    参数:
        high:           最高价一维数组。
        low:            最低价一维数组（仅作为占位传递）。
        close:          收盘价一维数组。
        psar:           抛物线SAR值一维数组。
        macd_histogram: MACD柱状图值一维数组（保留签名兼容性，空头不再使用）。
        atr_short:      短周期ATR值一维数组。
        atr_long:       长周期ATR值一维数组。
        config:         合并后的配置字典（参见 :mod:`src.config`）。
        adx:            可选ADX值一维数组。若为None则不启用状态过滤。

    返回:
        按时间顺序（``bar_index``）排列的 :class:`Signal` 对象列表。
    """
    # ── 提取配置 ─────────────────────────────────────────────────
    sl_mult = config["atr"]["sl_multiplier"]
    tp_mult = config["atr"]["tp_multiplier"]
    offset_pts = config["risk"]["buy_stop_offset_points"]
    offset_dollar = offset_pts * 0.01  # XAUUSD 1点 = $0.01
    long_entry_mode = config["risk"].get("long_entry_price_mode", "signal_high")

    n = len(high)
    signals: list[Signal] = []

    # 从第2根K线开始遍历 — PSAR多头条件需要 ``high[i-2]``。
    for i in range(2, n):
        # ── 跳过任一所需指标为NaN的K线 ──────────────
        if _any_nan(psar[i], psar[i - 1], atr_short[i], atr_long[i]):
            continue

        # ── 市场状态过滤（可选）: 高ADX + 高波动 ────
        if adx is not None:
            state_cfg = config.get("state_filter", {})
            adx_thresh = state_cfg.get("adx_threshold", 0)
            atr_pct_thresh = state_cfg.get("atr_pct_threshold", 0.0)
            if adx_thresh > 0 and not np.isnan(adx[i]):
                atr_pct = (atr_short[i] / close[i]) * 100.0
                if adx[i] > adx_thresh and atr_pct > atr_pct_thresh:
                    continue

        # ── 多头：PSAR上穿前一根K线高点 ───────────────
        if psar[i] > high[i - 1] and psar[i - 1] <= high[i - 2]:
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
    short_signals = _generate_short_signals_psar(
        high=high,
        close=close,
        psar=psar,
        atr_short=atr_short,
        atr_long=atr_long,
        sl_mult=sl_mult,
        tp_mult=tp_mult,
    )
    signals.extend(short_signals)
    return signals


# ---------------------------------------------------------------------------
# 公共API — 趋势策略信号生成 (Path A2)
# ---------------------------------------------------------------------------


def generate_signals_trend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    psar: np.ndarray,
    ema_fast: np.ndarray,
    ema_slow: np.ndarray,
    adx: np.ndarray,
    config: dict,
) -> list[Signal]:
    """趋势跟踪策略信号生成。

    用于趋势市（由 :func:`src.regime.detect_regime` 判定）:
      - **多头**: EMA快线上穿EMA慢线 且 收盘价 > PSAR
      - **空头**: EMA快线下穿EMA慢线 且 收盘价 < PSAR

    两种入场类型均使用固定点数止损/止盈（来自 ``regime.sl_points``
    和 ``regime.tp_points``），而非ATR。

    参数:
        high:     最高价一维数组。
        low:      最低价一维数组（仅作为占位传递）。
        close:    收盘价一维数组。
        psar:     抛物线SAR值一维数组。
        ema_fast: 快线EMA一维数组。
        ema_slow: 慢线EMA一维数组。
        adx:      ADX值一维数组。
        config:   合并后的配置字典。

    返回:
        按时间顺序（``bar_index``）排列的 :class:`Signal` 对象列表。
    """
    regime_cfg = config["regime"]
    sl_points = regime_cfg["sl_points"]
    tp_points = regime_cfg["tp_points"]
    sl_dollar = sl_points * 0.01
    tp_dollar = tp_points * 0.01
    offset_pts = config["risk"]["buy_stop_offset_points"]
    offset_dollar = offset_pts * 0.01
    adx_min = regime_cfg["adx_min"]

    n = len(high)
    signals: list[Signal] = []

    for i in range(2, n):
        if _any_nan(psar[i], ema_fast[i], ema_fast[i - 1],
                    ema_slow[i], ema_slow[i - 1], adx[i]):
            continue
        if adx[i] < adx_min:
            continue

        # ── 多头: EMA9上穿EMA21 且 close > PSAR ────
        if (ema_fast[i] > ema_slow[i]
                and ema_fast[i - 1] <= ema_slow[i - 1]
                and close[i] > psar[i]):
            entry_price = high[i] + offset_dollar
            sl_price = entry_price - sl_dollar
            tp_price = entry_price + tp_dollar

            signals.append(Signal(
                type="long",
                bar_index=i,
                entry_type="buy_stop",
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
            ))

        # ── 空头: EMA9下穿EMA21 且 close < PSAR ────
        if (ema_fast[i] < ema_slow[i]
                and ema_fast[i - 1] >= ema_slow[i - 1]
                and close[i] < psar[i]):
            entry_price = close[i]
            sl_price = entry_price + sl_dollar
            tp_price = entry_price - tp_dollar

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
        if _any_nan(psar[i], psar[i - 1], atr_short[i], atr_long[i]):
            continue

        if psar[i] > high[i] and psar[i - 1] < high[i - 1]:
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
