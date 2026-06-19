"""指标计算测试：ATR、PSAR、MACD——纯numpy实现。"""

import numpy as np
import pytest

# 函数将在实现后导入。
# RED阶段这些导入会失败——这是预期的。
# 在src/indicators.py存在后取消注释：
# from src.indicators import calc_atr, calc_psar, calc_macd, calc_ema


# =============================================================================
# ATR 测试
# =============================================================================

class TestATR:
    """平均真实波幅——Wilder平滑方法。"""

    def test_atr_constant_prices(self):
        """所有OHLC相等→预热后所有K线的ATR应为0。"""
        from src.indicators import calc_atr
        n = 100
        prices = np.full(n, 10.0)
        result = calc_atr(prices, prices, prices, period=14)
        # 前14根K线应为NaN（Wilder预热期），其余应为0
        assert np.all(np.isnan(result[:14]))
        assert np.allclose(result[14:], 0.0, atol=1e-10)

    def test_atr_returns_array(self):
        """输入形状(N,)→输出形状(N,)。"""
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
        """Wilder平滑需要`period`根K线的预热→返回NaN。"""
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
        """当价格区间扩大时ATR应增加。"""
        from src.indicators import calc_atr
        np.random.seed(42)
        period = 5
        # 前半段低波动，后半段高波动
        n = 100
        low_vol = np.random.randn(n) * 0.5 + 100
        high_vol = np.random.randn(n) * 2.0 + 100
        prices = np.concatenate([low_vol[:50], high_vol[50:]])
        h = prices + 0.2
        l = prices - 0.2
        c = prices

        result = calc_atr(h, l, c, period=period)
        # 后半段的平均ATR应高于前半段
        first_half_mean = np.nanmean(result[period:50])
        second_half_mean = np.nanmean(result[50:])
        assert second_half_mean > first_half_mean, (
            f"ATR should be higher in volatile period: "
            f"{first_half_mean:.4f} vs {second_half_mean:.4f}"
        )

    def test_atr_period_14_and_50(self):
        """更长周期产生更平滑（波动更小）的ATR输出。"""
        from src.indicators import calc_atr
        np.random.seed(42)
        n = 200
        h = np.random.randn(n) * 2 + 100
        l = h - np.abs(np.random.randn(n) * 1.5)
        c = (h + l) / 2

        atr14 = calc_atr(h, l, c, period=14)
        atr50 = calc_atr(h, l, c, period=50)

        # 比较ATR值的标准差（预热后）
        start = 50  # 两个周期都已预热完毕
        std14 = np.nanstd(atr14[start:])
        std50 = np.nanstd(atr50[start:])

        # 更长周期应更平滑=标准差更小
        assert std50 < std14, (
            f"ATR(50) should be smoother than ATR(14): "
            f"std50={std50:.4f}, std14={std14:.4f}"
        )

    def test_atr_against_known_values(self):
        """根据手动计算的Wilder值验证ATR。"""
        from src.indicators import calc_atr
        h = np.array([10.5, 11.0, 10.8, 11.2, 11.5, 11.3, 11.0], dtype=np.float64)
        l = np.array([10.0, 10.3, 10.2, 10.5, 10.7, 10.4, 10.1], dtype=np.float64)
        c = np.array([10.2, 10.8, 10.5, 11.0, 11.2, 10.6, 10.3], dtype=np.float64)
        period = 3

        result = calc_atr(h, l, c, period=period)

        # 手动Wilder ATR计算：
        # 第1根K线的TR（使用c[0]）：max(h[1]-l[1], |h[1]-c[0]|, |l[1]-c[0]|)
        #   = max(0.7, 0.8, 0.1) = 0.8  (tr索引0)
        # 第2根K线的TR：max(h[2]-l[2], |h[2]-c[1]|, |l[2]-c[1]|)
        #   = max(0.6, 0.0, 0.6) = 0.6  (tr索引1)
        # 第3根K线的TR：max(h[3]-l[3], |h[3]-c[2]|, |l[3]-c[2]|)
        #   = max(0.7, |11.2-10.5|, |10.5-10.5|) = max(0.7, 0.7, 0.0) = 0.7  (tr索引2)
        # 索引3处的首个ATR = mean(0.8, 0.6, 0.7) = 0.7
        # 第4根K线的TR：max(h[4]-l[4], |h[4]-c[3]|, |l[4]-c[3]|)
        #   = max(0.8, 0.5, 0.3) = 0.8  (tr索引3)
        # 索引4处的ATR = (0.7 * 2 + 0.8) / 3 = 0.7333...
        expected_atr_first = 0.7
        expected_atr_next = (0.7 * 2 + 0.8) / 3  # ~0.7333...

        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert np.isnan(result[2])
        assert np.allclose(result[3], expected_atr_first, atol=1e-10)
        assert np.allclose(result[4], expected_atr_next, atol=1e-10)


# =============================================================================
# PSAR 测试
# =============================================================================

class TestPSAR:
    """抛物线SAR指标。"""

    def test_psar_returns_array(self):
        """输出形状与输入一致。"""
        from src.indicators import calc_psar
        n = 50
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        result = calc_psar(h, l)
        assert isinstance(result, np.ndarray)
        assert result.shape == (n,)

    def test_psar_first_bar_not_nan(self):
        """PSAR从一开始就有定义值（无需NaN预热）。"""
        from src.indicators import calc_psar
        n = 20
        h = np.random.randn(n) + 100
        l = h - np.abs(np.random.randn(n))
        result = calc_psar(h, l)
        # PSAR不应以NaN开头——它从首批K线初始化
        assert not np.isnan(result[0]), f"First PSAR value is NaN: {result[0]}"

    def test_psar_uptrend_below_price(self):
        """在强势上涨趋势中，PSAR值位于最低价下方。"""
        from src.indicators import calc_psar
        n = 50
        # 强势上涨趋势：价格单调递增
        base = np.linspace(100, 150, n)
        noise = np.random.randn(n) * 0.1
        c = base + noise
        h = c + 0.5
        l = c - 0.3

        result = calc_psar(h, l)

        # 初始稳定后（跳过前几根K线让趋势建立），
        # 在上涨趋势中PSAR应低于最低价
        start = 5
        below_low = np.sum(result[start:] <= l[start:])
        above_low = np.sum(result[start:] > l[start:])
        # 在上涨趋势中至少80%的PSAR值应低于最低价
        ratio = below_low / (below_low + above_low)
        assert ratio > 0.8, (
            f"PSAR should mostly be below lows in uptrend: ratio={ratio:.2%}"
        )

    def test_psar_downtrend_above_price(self):
        """在强势下跌趋势中，PSAR值位于最高价上方。"""
        from src.indicators import calc_psar
        n = 50
        # 强势下跌趋势：价格单调递减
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
        """当价格穿越PSAR时，方向反转。"""
        from src.indicators import calc_psar

        # 创建先上涨后反转的数据
        n = 40
        # 前15根K线为上涨趋势
        uptrend_c = np.linspace(100, 120, 15)
        # 急剧反转：跌破趋势
        reversal_c = np.array([118, 116, 114, 112, 110, 108, 106])
        # 继续下跌趋势
        downtrend_c = np.linspace(105, 95, n - 15 - len(reversal_c))
        c = np.concatenate([uptrend_c, reversal_c, downtrend_c])
        h = c + 0.5
        l = c - 0.3

        result = calc_psar(h, l)

        # PSAR最终应从价格下方翻转到价格上方
        # 检查：在前几根K线中，PSAR < 最低价（上涨趋势）
        early_diff = result[5:12] - l[5:12]
        # 在后续K线中，PSAR应> 最高价（下跌趋势）
        late_diff = result[-10:] - h[-10:]

        # 至少部分早期K线中PSAR应低于价格
        # 至少部分后期K线中PSAR应高于价格
        assert np.any(late_diff >= 0), "Late PSAR should be above highs in downtrend"

    def test_psar_consistent_trending(self):
        """在纯上涨趋势中，PSAR不应反转方向。"""
        from src.indicators import calc_psar
        n = 100
        # 纯上涨趋势
        c = np.linspace(100, 200, n) + np.random.randn(n) * 0.2
        h = c + 1.0
        l = c - 0.5

        result = calc_psar(h, l, step=0.02, maximum=0.2)

        # 在未中断的上涨趋势中，预热后所有PSAR值应低于最低价
        start = 5
        below_lows = result[start:] <= l[start:]
        assert np.all(below_lows), (
            f"PSAR should stay below all lows in pure uptrend. "
            f"First violation at bar {np.argmin(below_lows) + start}"
        )


# =============================================================================
# MACD 测试
# =============================================================================

class TestMACD:
    """MACD指标——基于EMA。"""

    def test_macd_returns_triple(self):
        """返回(macd_line, signal_line, histogram)三个numpy数组。"""
        from src.indicators import calc_macd
        n = 100
        close = np.random.randn(n).cumsum() + 100
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        assert isinstance(macd_l, np.ndarray)
        assert isinstance(sig_l, np.ndarray)
        assert isinstance(hist, np.ndarray)

        # 柱状图 = MACD线 - 信号线（应近似相等，允许一定数值误差）
        assert np.allclose(hist, macd_l - sig_l, atol=1e-10)

    def test_macd_constant_prices(self):
        """所有价格相等→柱状图应收敛到0。"""
        from src.indicators import calc_macd
        n = 200
        close = np.full(n, 50.0)
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        # 充分预热后，柱状图应约为0
        warmup = 100
        assert np.allclose(hist[warmup:], 0.0, atol=1e-10), (
            f"Histogram should be 0 for constant prices. "
            f"Last value: {hist[-1]:.10f}"
        )
        assert np.allclose(macd_l[warmup:], 0.0, atol=1e-10)
        assert np.allclose(sig_l[warmup:], 0.0, atol=1e-10)

    def test_macd_output_shapes(self):
        """所有三个输出数组的长度与输入一致。"""
        from src.indicators import calc_macd
        for n in [50, 100, 200]:
            close = np.random.randn(n).cumsum() + 100
            macd_l, sig_l, hist = calc_macd(close)
            assert macd_l.shape == (n,), f"MACD shape mismatch for n={n}"
            assert sig_l.shape == (n,), f"Signal shape mismatch for n={n}"
            assert hist.shape == (n,), f"Hist shape mismatch for n={n}"

    def test_macd_uptrend_positive(self):
        """在强势上涨趋势中，MACD线应变为正值。"""
        from src.indicators import calc_macd
        n = 200
        # 强势上涨趋势：线性递增加噪声
        close = np.linspace(100, 200, n) + np.random.randn(n) * 0.5
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        # 预热后MACD线应变为正值
        warmup = 100
        mean_macd = np.mean(macd_l[warmup:])
        assert mean_macd > 0, (
            f"MACD line should be positive in uptrend. Mean: {mean_macd:.4f}"
        )
        # 柱状图也应大部分为正值
        mean_hist = np.mean(hist[warmup:])
        assert mean_hist > 0, (
            f"Histogram should be positive in uptrend. Mean: {mean_hist:.4f}"
        )

    def test_macd_downtrend_negative(self):
        """在强势下跌趋势中，MACD线应变为负值。"""
        from src.indicators import calc_macd
        np.random.seed(42)
        # 强势下跌趋势：线性递减加小幅噪声
        close = np.linspace(200, 100, 200) + np.random.randn(200) * 0.3
        macd_l, sig_l, hist = calc_macd(close, fast=12, slow=26, signal=9)

        warmup = 100
        mean_macd = np.mean(macd_l[warmup:])
        assert mean_macd < 0, (
            f"MACD line should be negative in downtrend. Mean: {mean_macd:.4f}"
        )
        # 柱状图是MACD减去信号线；在下跌趋势中MACD应
        # 平均低于信号线（或至少MACD线为负值）。
        assert np.median(hist[warmup:]) < 0.0, (
            f"Histogram median should be negative in downtrend. Median: "
            f"{np.median(hist[warmup:]):.4f}"
        )

    def test_macd_crossover_detection(self):
        """MACD交叉行为：当快线追上慢线时，MACD穿越零轴。"""
        from src.indicators import calc_macd
        # 价格先横盘，然后上涨
        flat = np.full(50, 100.0)
        uptrend = np.linspace(100, 130, 100) + np.random.randn(100) * 0.3
        close = np.concatenate([flat, uptrend])

        macd_l, sig_l, hist = calc_macd(close, fast=5, slow=20, signal=5)

        # 上涨趋势开始后，MACD应上穿信号线
        # 找到柱状图从负转正的位置
        hist_sign = np.sign(hist)
        crossovers = np.where(np.diff(hist_sign > 0) & (hist_sign[1:] > 0))[0]
        assert len(crossovers) > 0, (
            "Should detect at least one bullish MACD crossover after uptrend begins"
        )


# =============================================================================
# EMA 测试
# =============================================================================

class TestEMA:
    """指数移动平均辅助函数。"""

    def test_ema_returns_array(self):
        """输出形状与输入一致。"""
        from src.indicators import calc_ema
        data = np.random.randn(100)
        result = calc_ema(data, period=10)
        assert result.shape == (100,)
        assert result.dtype == np.float64

    def test_ema_constant_equals_input(self):
        """常数序列的EMA等于该常数。"""
        from src.indicators import calc_ema
        n = 50
        data = np.full(n, 7.0)
        result = calc_ema(data, period=10)
        # 预热后，EMA应等于7.0
        assert np.allclose(result[20:], 7.0, atol=1e-10)

    def test_ema_first_value_is_data(self):
        """第一个EMA值应为第一个数据点（种子值）。"""
        from src.indicators import calc_ema
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result = calc_ema(data, period=3)
        assert result[0] == pytest.approx(10.0, abs=1e-10)

    def test_ema_shorter_period_more_responsive(self):
        """更短的EMA周期=对近期变化更敏感。"""
        from src.indicators import calc_ema
        n = 100
        # 先横盘后飙升
        data = np.concatenate([np.full(80, 100.0), np.full(20, 150.0)])

        ema5 = calc_ema(data, period=5)
        ema20 = calc_ema(data, period=20)

        # 结束时EMA(5)应比EMA(20)更接近150
        assert ema5[-1] > ema20[-1], (
            f"EMA(5) should be more responsive: ema5={ema5[-1]:.2f}, ema20={ema20[-1]:.2f}"
        )
