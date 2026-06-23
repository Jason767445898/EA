"""
纯NumPy技术指标计算。

指标:
  calc_ema  — 指数移动平均线
  calc_atr  — 平均真实波幅（Wilder平滑法）
  calc_psar — 抛物线SAR
  calc_macd — MACD（指数平滑异同移动平均线）
  calc_adx  — 平均趋向指数（Wilder平滑法）

所有函数接受并返回numpy数组。无pandas依赖。
"""

import numpy as np


# =============================================================================
# EMA — 指数移动平均线
# =============================================================================

def calc_ema(data: np.ndarray, period: int) -> np.ndarray:
    """
    指数移动平均线。

    使用 alpha = 2 / (period + 1)。以第一个数据点初始化。

    参数:
        data: 一维价格数组。
        period: EMA回溯周期。

    返回:
        与输入等长的一维数组。
    """
    data = np.asarray(data, dtype=np.float64)
    n = len(data)
    result = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return result

    alpha = 2.0 / (period + 1.0)
    result[0] = data[0]

    # 递推公式: EMA_i = alpha * price_i + (1 - alpha) * EMA_{i-1}
    for i in range(1, n):
        result[i] = alpha * data[i] + (1.0 - alpha) * result[i - 1]

    return result


# =============================================================================
# ATR — 平均真实波幅（Wilder平滑法）
# =============================================================================

def calc_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """
    平均真实波幅 — Wilder平滑法。

    真实波幅:
        TR = max(high - low, |high - prev_close|, |low - prev_close|)

    第一个ATR值（位于索引 `period - 1`）是前 `period` 个TR值的简单均值。
    后续值使用Wilder平滑:
        ATR_i = (ATR_{i-1} * (period - 1) + TR_i) / period

    前 `period` 根K线为 **NaN**（预热期）。

    参数:
        high:  最高价一维数组。
        low:   最低价一维数组。
        close: 收盘价一维数组。
        period: ATR回溯周期（默认14）。

    返回:
        与输入等长的一维数组。前 `period` 个值为NaN。
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = len(high)

    result = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return result

    # 真实波幅 — 从第1根K线开始（需要前一收盘价）。
    # tr[j] 对应第 j+1 根K线（j 从0到 n-2）。
    prev_close = close[:-1]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - prev_close),
            np.abs(low[1:] - prev_close),
        ),
    )

    # 第一个ATR = 前 `period` 个TR值的简单平均
    first_atr = np.mean(tr[:period])
    result[period] = first_atr

    # 对剩余K线使用Wilder平滑
    for i in range(period + 1, n):
        tr_idx = i - 1  # tr index for bar i
        result[i] = (result[i - 1] * (period - 1) + tr[tr_idx]) / period

    return result


# =============================================================================
# PSAR — 抛物线SAR
# =============================================================================

def calc_psar(
    high: np.ndarray,
    low: np.ndarray,
    step: float = 0.02,
    maximum: float = 0.2,
) -> np.ndarray:
    """
    抛物线SAR（止损与反转）。

    根据前两根K线的收盘价确定初始趋势:
        - 如果 close[1] > close[0] → 上升趋势
        - 否则 → 下降趋势

    上升趋势中:
        SAR_new = SAR_prev + AF * (EP - SAR_prev)
        EP = 该趋势中出现的最高高点
        反转时（low < SAR_prev）: 切换为下降趋势，SAR = EP

    下降趋势中:
        SAR_new = SAR_prev - AF * (SAR_prev - EP)
        EP = 该趋势中出现的最低低点
        反转时（high > SAR_prev）: 切换为上升趋势，SAR = EP

    加速因子（AF）:
        从 `step` 开始，每次触及新EP时增加 `step`，上限为 `maximum`。

    加速约束:
        上升趋势:   SAR不能高于前两根K线的最低点。
        下降趋势: SAR不能低于前两根K线的最高点。

    参数:
        high: 最高价一维数组。
        low:  最低价一维数组。
        step: 加速因子步长（默认0.02）。
        maximum: 最大加速因子（默认0.2）。

    返回:
        与输入等长的一维数组。
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    n = len(high)

    result = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return result

    # --- 从前两根K线确定初始趋势 ----------------
    # 在没有收盘价时使用高/低价推断方向
    # — 为稳健起见，使用中点:
    c0 = (high[0] + low[0]) / 2.0
    c1 = (high[1] + low[1]) / 2.0

    if c1 > c0:
        # 上升趋势
        trend = 1
        ep = max(high[0], high[1])  # 极点（最高高点）
        result[0] = min(low[0], low[1])
    else:
        # 下降趋势
        trend = -1
        ep = min(low[0], low[1])  # 极点（最低低点）
        result[0] = max(high[0], high[1])

    af = step  # 加速因子

    # --- 遍历剩余K线 -----------------------------
    for i in range(1, n):
        prev_sar = result[i - 1]

        if trend == 1:  # ----------- 上升趋势 ------------------------
            # 计算候选SAR
            sar_candidate = prev_sar + af * (ep - prev_sar)

            # 加速约束：SAR不能高于前两根K线的最低点
            if i >= 2:
                sar_candidate = min(sar_candidate, low[i - 1], low[i - 2])
            elif i >= 1:
                sar_candidate = min(sar_candidate, low[i - 1])

            # SAR不能位于当前K线内部（更保守）
            sar_candidate = min(sar_candidate, low[i])

            # 反转检查：价格是否穿越了*前一根*SAR？
            if low[i] < prev_sar:
                # 反转 → 下降趋势
                result[i] = ep  # SAR变为前上升趋势的极点高点
                trend = -1
                ep = low[i]
                af = step
            else:
                result[i] = sar_candidate
                # 更新EP和AF
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + step, maximum)

        else:  # trend == -1  ------ 下降趋势 -----------------------
            # 计算候选SAR
            sar_candidate = prev_sar - af * (prev_sar - ep)

            # 加速约束：SAR不能低于前两根K线的最高点
            if i >= 2:
                sar_candidate = max(sar_candidate, high[i - 1], high[i - 2])
            elif i >= 1:
                sar_candidate = max(sar_candidate, high[i - 1])

            # SAR不能位于当前K线内部
            sar_candidate = max(sar_candidate, high[i])

            # 反转检查
            if high[i] > prev_sar:
                # 反转 → 上升趋势
                result[i] = ep  # SAR变为前下降趋势的极点低点
                trend = 1
                ep = high[i]
                af = step
            else:
                result[i] = sar_candidate
                # 更新EP和AF
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + step, maximum)

    return result


# =============================================================================
# MACD — 指数平滑异同移动平均线
# =============================================================================

def calc_macd(
    close: np.ndarray,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    MACD（指数平滑异同移动平均线）。

        MACD线 = EMA(close, fast) - EMA(close, slow)
        信号线 = EMA(MACD线, signal)
        柱状图 = MACD线 - 信号线

    所有EMA均使用标准 alpha = 2 / (period + 1)。

    参数:
        close:  收盘价一维数组。
        fast:   快线EMA周期（默认12）。
        slow:   慢线EMA周期（默认26）。
        signal: 信号线EMA周期（默认9）。

    返回:
        三个一维数组的元组：(macd_line, signal_line, histogram)。
        全部与输入等长。
    """
    close = np.asarray(close, dtype=np.float64)

    ema_fast = calc_ema(close, fast)
    ema_slow = calc_ema(close, slow)

    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


# =============================================================================
# ADX — 平均趋向指数（Wilder平滑法）
# =============================================================================

def calc_adx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """
    平均趋向指数 — Wilder平滑法。

    计算步骤:
        1. 真实波幅 TR = max(H-L, |H-prevC|, |L-prevC|)
        2. 方向运动 +DM, -DM (Wilder定义)
        3. Wilder平滑 TR, +DM, -DM
        4. +DI = 100 × 平滑+DM / 平滑TR
        5. -DI = 100 × 平滑-DM / 平滑TR
        6. DX = 100 × |+DI - -DI| / (+DI + -DI)
        7. ADX = Wilder平滑的DX

    前 ``2*period - 1`` 根K线为 **NaN**（双重Wilder预热期）。

    参数:
        high:   最高价一维数组。
        low:    最低价一维数组。
        close:  收盘价一维数组。
        period: ADX回溯周期（默认14）。

    返回:
        与输入等长的一维数组。前 ``2*period - 1`` 个值为NaN。
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = len(high)

    result = np.full(n, np.nan, dtype=np.float64)
    if n < 2 * period:
        return result

    # ── 步骤1: 真实波幅 TR ──────────────────────
    prev_close = close[:-1]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - prev_close),
            np.abs(low[1:] - prev_close),
        ),
    )

    # ── 步骤2: 方向运动 +DM, -DM (Wilder) ──────
    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # ── 步骤3: Wilder平滑 TR, +DM, -DM ─────────
    atr = np.full(n, np.nan, dtype=np.float64)
    smoothed_pdm = np.full(n, np.nan, dtype=np.float64)
    smoothed_mdm = np.full(n, np.nan, dtype=np.float64)

    # 首个平滑值 = 前 period 个值的简单平均
    atr[period] = np.mean(tr[:period])
    smoothed_pdm[period] = np.mean(plus_dm[:period])
    smoothed_mdm[period] = np.mean(minus_dm[:period])

    for i in range(period + 1, n):
        idx = i - 1  # tr/plus_dm/minus_dm index for bar i
        atr[i] = (atr[i - 1] * (period - 1) + tr[idx]) / period
        smoothed_pdm[i] = (smoothed_pdm[i - 1] * (period - 1) + plus_dm[idx]) / period
        smoothed_mdm[i] = (smoothed_mdm[i - 1] * (period - 1) + minus_dm[idx]) / period

    # ── 步骤4-5: +DI, -DI ────────────────────────
    plus_di = np.where(atr > 0, smoothed_pdm / atr * 100.0, 0.0)
    minus_di = np.where(atr > 0, smoothed_mdm / atr * 100.0, 0.0)

    # ── 步骤6: DX ───────────────────────────────
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0, np.abs(plus_di - minus_di) / di_sum * 100.0, 0.0)

    # ── 步骤7: ADX = Wilder平滑的DX ─────────────
    # 首个ADX位于 2*period - 1（需要 period 个DX值）
    first_adx = 2 * period - 1
    if first_adx < n:
        result[first_adx] = np.mean(dx[period:2 * period])

    for i in range(first_adx + 1, n):
        result[i] = (result[i - 1] * (period - 1) + dx[i]) / period

    return result
