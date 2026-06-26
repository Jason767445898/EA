"""
非对称策略信号生成模块的测试。

覆盖范围：多/空入场信号、止损/止盈计算、追踪止损、
预热行为及边界情况。

TDD方法：先写测试（RED），再实现（GREEN）。
"""

import numpy as np
import pytest

# ── 从被测模块导入 ─────────────────────────────────────────────────────────
# 在src/strategy.py实现之前这些导入会失败（RED阶段预期行为）。
from src.strategy import (  # noqa: E402
    Signal,
    generate_signals,
    calc_long_trailing_stop,
    calc_short_trailing_stop,
)
from src.config import DEFAULT_CONFIG


# ═══════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════

def _make_cfg(**overrides) -> dict:
    """返回DEFAULT_CONFIG的浅拷贝，可带可选覆盖参数。"""
    import copy
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    has_news_override = "news_filter" in overrides
    has_execution_override = "execution" in overrides
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    if not has_news_override:
        cfg["news_filter"]["enabled"] = False
    if "risk" not in overrides or "position_sizing" not in overrides.get("risk", {}):
        cfg["risk"]["position_sizing"] = "fixed"
    if not has_execution_override:
        cfg["execution"].update({
            "entry_commission": 0.0,
            "exit_commission": 0.0,
            "spread_points": 0,
            "slippage_points": 0,
            "long_swap_per_lot_per_day": 0.0,
            "short_swap_per_lot_per_day": 0.0,
        })
    return cfg


def _fake_bars(n: int, base: float = 100.0) -> dict:
    """创建长度为*n*的扁平OHLC数组，带微小噪声。"""
    rng = np.random.default_rng(42)
    high = np.full(n, base, dtype=np.float64) + rng.uniform(0.5, 1.5, n)
    low = np.full(n, base, dtype=np.float64) - rng.uniform(0.5, 1.5, n)
    close = np.full(n, base, dtype=np.float64) + rng.uniform(-0.3, 0.3, n)
    # 确保最高价 >= 收盘价 >= 最低价
    high = np.maximum(high, close + 0.1)
    low = np.minimum(low, close - 0.1)
    return {"high": high, "low": low, "close": close}


# ═══════════════════════════════════════════════════════════════════════════
# Signal数据类结构
# ═══════════════════════════════════════════════════════════════════════════

class TestSignalStructure:
    """验证Signal数据类具有必要的字段和类型。"""

    def test_signal_has_all_required_fields(self) -> None:
        """Signal必须包含：type、bar_index、entry_type、entry_price、
        sl_price、tp_price。"""
        s = Signal(
            type="long",
            bar_index=10,
            entry_type="buy_stop",
            entry_price=100.50,
            sl_price=99.00,
            tp_price=103.00,
        )
        assert s.type == "long"
        assert s.bar_index == 10
        assert s.entry_type == "buy_stop"
        assert s.entry_price == pytest.approx(100.50)
        assert s.sl_price == pytest.approx(99.00)
        assert s.tp_price == pytest.approx(103.00)

    def test_signal_long_type(self) -> None:
        s = Signal(type="long", bar_index=0, entry_type="buy_stop",
                   entry_price=100.0, sl_price=98.0, tp_price=106.0)
        assert s.type == "long"
        assert s.entry_type == "buy_stop"

    def test_signal_short_type(self) -> None:
        s = Signal(type="short", bar_index=0, entry_type="market",
                   entry_price=100.0, sl_price=102.0, tp_price=94.0)
        assert s.type == "short"
        assert s.entry_type == "market"


# ═══════════════════════════════════════════════════════════════════════════
# 多头入场信号测试
# ═══════════════════════════════════════════════════════════════════════════

class TestLongSignalPsarCrossAboveHigh:
    """多头入场：第i根K线的PSAR向上穿越前一根K线(i-1)的最高价。"""

    def test_long_signal_psar_cross_above_high(self) -> None:
        """PSAR在第4根K线向上穿越前高→在第4根K线产生一个多头BuyStop信号。"""
        cfg = _make_cfg()
        n = 10

        # 价格序列：温和上涨趋势
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = np.array([99.0, 100.0, 101.0, 102.0, 103.0,
                        104.0, 105.0, 106.0, 107.0, 108.0], dtype=np.float64)
        close = np.array([99.5, 100.5, 101.5, 102.5, 103.5,
                          104.5, 105.5, 106.5, 107.5, 108.5], dtype=np.float64)

        # PSAR：在第4根K线之前保持低位，然后上穿high[3]
        # - psar[3] = 101.5  → <= high[2]=102  ✓
        # - psar[4] = 103.5  → >  high[3]=103  ✓ → 穿越！
        # - psar[5] = 105.5  → >  high[4]=104, 但psar[4]=103.5 > high[3]=103
        #   → 不穿越（第二个条件不成立）
        psar = np.array([np.nan, np.nan, 100.0, 101.5, 103.5, 105.5,
                         107.5, 106.0, 105.0, 104.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)

        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1, f"Expected 1 long signal, got {len(long_signals)}"
        s = long_signals[0]
        assert s.type == "long"
        assert s.bar_index == 4
        assert s.entry_type == "buy_stop"
        # 默认旧口径：BST价格 = high[4] + buy_stop_offset_points × 0.01
        offset_dollar = cfg["risk"]["buy_stop_offset_points"] * 0.01
        assert s.entry_price == pytest.approx(high[4] + offset_dollar)

    def test_long_no_signal_psar_below_high(self) -> None:
        """PSAR保持在前高下方→不产生多头信号。"""
        cfg = _make_cfg()
        n = 8

        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR始终低于前高
        psar = np.array([95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0],
                        dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 0, (
            f"Expected 0 long signals, got {len(long_signals)}"
        )

    def test_long_no_signal_psar_already_above(self) -> None:
        """PSAR连续多根K线高于前高→只有首次穿越有效；
        首次穿越后不再产生额外多头信号。"""
        cfg = _make_cfg()
        n = 8

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = np.array([99.0, 100.0, 101.0, 102.0, 103.0,
                        104.0, 105.0, 106.0], dtype=np.float64)
        close = np.array([99.5, 100.5, 101.5, 102.5, 103.5,
                          104.5, 105.5, 106.5], dtype=np.float64)

        # psar在第3根K线穿越（psar[3] > high[2], psar[2] <= high[1]）
        # 此后psar保持在上方——条件2（psar[i-1] <= high[i-2]）
        # 将为假，因此不再产生信号。
        psar = np.array([np.nan, np.nan, 100.0, 103.5, 105.0, 106.0, 107.0,
                         108.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]

        # 应恰好有1个多头信号（首次穿越），不是多个
        assert len(long_signals) == 1, (
            f"Expected 1 long signal, got {len(long_signals)}"
        )
        assert long_signals[0].bar_index == 3

    def test_long_buy_stop_price_correct(self) -> None:
        """默认Buy Stop价格 = 信号K线最高价 + buy_stop_offset_points × 0.01。"""
        cfg = _make_cfg(risk={"buy_stop_offset_points": 35})

        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # 在第4根K线穿越：psar[4] > high[3] && psar[3] <= high[2]
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        expected_entry = high[4] + 35 * 0.01
        assert long_signals[0].entry_price == pytest.approx(expected_entry)

    def test_long_buy_stop_price_can_use_sar_mode(self) -> None:
        """显式配置sar模式时，Buy Stop价格可使用SAR点位加偏移。"""
        cfg = _make_cfg(risk={
            "buy_stop_offset_points": 35,
            "long_entry_price_mode": "sar",
        })

        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        expected_entry = psar[4] + 35 * 0.01
        assert long_signals[0].entry_price == pytest.approx(expected_entry)


# ═══════════════════════════════════════════════════════════════════════════
# 空头入场信号测试
# ═══════════════════════════════════════════════════════════════════════════

class TestShortSignalPsarBearishFlip:
    """空头入场：PSAR看跌翻转（从下穿上价格）。"""

    def test_short_signal_psar_bearish_flip(self) -> None:
        """PSAR从低于高点翻转到高于高点→产生一个空头市价单信号。"""
        cfg = _make_cfg()
        n = 10

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第5根K线看跌翻转:
        # psar[4]=101.0 < high[4]=104 ✓
        # psar[5]=105.5 > high[5]=105 ✓ → 翻转！
        psar = np.array([np.nan, np.nan, 95.0, 96.0, 101.0, 105.5,
                         107.0, 108.0, 109.0, 110.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1, (
            f"Expected 1 short signal, got {len(short_signals)}"
        )
        s = short_signals[0]
        assert s.type == "short"
        assert s.bar_index == 5
        assert s.entry_type == "market"

    def test_short_no_signal_psar_stays_below_high(self) -> None:
        """PSAR始终低于K线高点→不产生空头信号。"""
        cfg = _make_cfg()
        n = 10
        bars = _fake_bars(n, base=100.0)
        high, low, close = bars["high"], bars["low"], bars["close"]

        # PSAR始终低于所有K线高点 — 无看跌翻转
        psar = np.full(n, 50.0, dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 0

    def test_short_no_signal_psar_already_above(self) -> None:
        """PSAR已经位于高点上方→只有首次翻转有效；
        首次翻转后不再产生新信号。"""
        cfg = _make_cfg()
        n = 10

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # 在第3根K线翻转（psar[3]>high[3], psar[2]<high[2]），
        # 之后psar保持在上方 — 不再产生新信号
        psar = np.array([np.nan, np.nan, 100.0, 104.0, 106.0,
                         107.0, 108.0, 109.0, 110.0, 111.0], dtype=np.float64)

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1, (
            f"Expected 1 short signal, got {len(short_signals)}"
        )
        assert short_signals[0].bar_index == 3

    def test_short_entry_type_is_market(self) -> None:
        """空头信号的entry_type必须为'market'（非挂单）。"""
        cfg = _make_cfg()
        n = 8

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第3根K线看跌翻转: psar[3]=103.5 > high[3]=103, psar[2]=100 < high[2]=102
        psar = np.array([np.nan, np.nan, 100.0, 103.5, 105.0,
                         106.0, 107.0, 108.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1
        assert short_signals[0].entry_type == "market"
        # 信号层仅记录信号K线close；回测层负责下一根开盘执行。
        assert short_signals[0].entry_price == pytest.approx(close[3])


class TestDirectionSignalSwitches:
    """验证多空方向开关只影响对应方向信号。"""

    def test_can_disable_long_signals(self) -> None:
        cfg = _make_cfg(risk={"enable_long": False, "enable_short": True})
        n = 8
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([np.nan, np.nan, 100.0, 101.0, 103.5, 105.5,
                         107.0, 108.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]
        assert [s for s in signals if s.type == "short"]

    def test_can_disable_short_signals(self) -> None:
        cfg = _make_cfg(risk={"enable_long": True, "enable_short": False})
        n = 8
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([np.nan, np.nan, 100.0, 101.0, 103.5, 105.5,
                         107.0, 108.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "long"]
        assert not [s for s in signals if s.type == "short"]


class TestLongMacdFilter:
    """验证可选MACD多头过滤。"""

    def test_long_signal_ignored_when_macd_histogram_below_threshold(self) -> None:
        cfg = _make_cfg(macd={
            "long_filter_enabled": True,
            "long_histogram_min": 0.0,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]

    def test_long_signal_allowed_when_macd_histogram_above_threshold(self) -> None:
        cfg = _make_cfg(macd={
            "long_filter_enabled": True,
            "long_histogram_min": 0.0,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "long"]

    def test_long_signal_requires_consecutive_macd_histogram_bars(self) -> None:
        cfg = _make_cfg(macd={
            "long_filter_enabled": True,
            "long_histogram_min": 0.0,
            "long_histogram_min_bars": 3,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.array([0.1, 0.1, 0.1, -0.1, 0.1, 0.1],
                             dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]

    def test_long_ema_filter_blocks_close_below_ema(self) -> None:
        cfg = _make_cfg(trend={
            "long_ema_filter_enabled": True,
            "long_ema_period": 3,
        })
        n = 6
        high = np.array([104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
                        dtype=np.float64)
        low = high - 20.0
        close = np.array([103.0, 103.0, 103.0, 90.0, 90.0, 90.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 97.0, 106.0, 108.5, 109.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]

    def test_long_ema_filter_allows_close_above_ema(self) -> None:
        cfg = _make_cfg(trend={
            "long_ema_filter_enabled": True,
            "long_ema_period": 3,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 10.0
        close = np.array([95.0, 95.0, 95.0, 103.5, 103.5, 103.5],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "long"]


class TestShortMacdFilter:
    """验证可选MACD空头过滤。"""

    def test_short_signal_ignored_when_macd_histogram_above_threshold(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            macd={
                "short_filter_enabled": True,
                "short_histogram_max": 0.0,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "short"]

    def test_short_signal_allowed_when_macd_histogram_below_threshold(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            macd={
                "short_filter_enabled": True,
                "short_histogram_max": 0.0,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "short"]

    def test_short_signal_requires_consecutive_macd_histogram_bars(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            macd={
                "short_filter_enabled": True,
                "short_histogram_max": 0.0,
                "short_histogram_max_bars": 3,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.array([-0.1, 0.1, -0.1, -0.1, -0.1, -0.1],
                             dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "short"]

    def test_short_ema_filter_blocks_close_above_ema(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            trend={
                "short_ema_filter_enabled": True,
                "short_ema_period": 3,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 10.0
        close = np.array([95.0, 95.0, 103.0, 103.0, 103.0, 103.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "short"]

    def test_short_ema_filter_allows_close_below_ema(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            trend={
                "short_ema_filter_enabled": True,
                "short_ema_period": 3,
            },
        )
        n = 6
        high = np.array([104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
                        dtype=np.float64)
        low = high - 20.0
        close = np.array([103.0, 103.0, 90.0, 90.0, 90.0, 90.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 108.0, 109.0, 110.0, 111.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "short"]


class TestAtrRatioFilter:
    """验证可选ATR ratio波动率过滤。"""

    def test_long_signal_blocked_when_atr_ratio_outside_range(self) -> None:
        cfg = _make_cfg(volatility={
            "atr_ratio_filter_enabled": True,
            "long_atr_ratio_min": 0.8,
            "long_atr_ratio_max": 1.2,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 1.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]

    def test_long_signal_allowed_when_atr_ratio_inside_range(self) -> None:
        cfg = _make_cfg(volatility={
            "atr_ratio_filter_enabled": True,
            "long_atr_ratio_min": 0.8,
            "long_atr_ratio_max": 1.2,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 1.0, dtype=np.float64)
        atr_long = np.full(n, 1.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "long"]

    def test_short_signal_blocked_when_atr_ratio_outside_range(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            volatility={
                "atr_ratio_filter_enabled": True,
                "short_atr_ratio_min": 0.8,
                "short_atr_ratio_max": 1.2,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 0.5, dtype=np.float64)
        atr_long = np.full(n, 1.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "short"]

    def test_short_signal_allowed_when_atr_ratio_inside_range(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            volatility={
                "atr_ratio_filter_enabled": True,
                "short_atr_ratio_min": 0.8,
                "short_atr_ratio_max": 1.2,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 1.0
        close = high - 0.5
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 1.0, dtype=np.float64)
        atr_long = np.full(n, 1.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "short"]


class TestEmaDistanceFilter:
    """验证可选EMA距离过滤。"""

    def test_long_signal_blocked_when_close_too_far_below_ema(self) -> None:
        cfg = _make_cfg(trend={
            "ema_distance_filter_enabled": True,
            "long_ema_period": 3,
            "long_close_ema_distance_min": -5.0,
            "long_close_ema_distance_max": 10.0,
        })
        n = 6
        high = np.array([104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
                        dtype=np.float64)
        low = high - 30.0
        close = np.array([103.0, 103.0, 103.0, 80.0, 80.0, 80.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 97.0, 106.0, 108.5, 109.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "long"]

    def test_long_signal_allowed_when_close_ema_distance_inside_range(self) -> None:
        cfg = _make_cfg(trend={
            "ema_distance_filter_enabled": True,
            "long_ema_period": 3,
            "long_close_ema_distance_min": -10.0,
            "long_close_ema_distance_max": 10.0,
        })
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 10.0
        close = np.array([95.0, 95.0, 95.0, 96.0, 96.0, 96.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 97.0, 101.0, 103.5, 105.0],
                        dtype=np.float64)
        macd_hist = np.full(n, 0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "long"]

    def test_short_signal_blocked_when_close_too_far_above_ema(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            trend={
                "ema_distance_filter_enabled": True,
                "short_ema_period": 3,
                "short_close_ema_distance_min": -10.0,
                "short_close_ema_distance_max": 5.0,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 120.0, 121.0, 122.0],
                        dtype=np.float64)
        low = high - 10.0
        close = np.array([95.0, 95.0, 118.0, 118.0, 118.0, 118.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 104.0, 122.0, 123.0, 124.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert not [s for s in signals if s.type == "short"]

    def test_short_signal_allowed_when_close_ema_distance_inside_range(self) -> None:
        cfg = _make_cfg(
            risk={"enable_long": False, "enable_short": True},
            trend={
                "ema_distance_filter_enabled": True,
                "short_ema_period": 3,
                "short_close_ema_distance_min": -10.0,
                "short_close_ema_distance_max": 10.0,
            },
        )
        n = 6
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                        dtype=np.float64)
        low = high - 10.0
        close = np.array([95.0, 95.0, 96.0, 96.0, 96.0, 96.0],
                         dtype=np.float64)
        psar = np.array([95.0, 96.0, 104.0, 105.0, 106.0, 107.0],
                        dtype=np.float64)
        macd_hist = np.full(n, -0.1, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(
            high, low, close, psar, macd_hist, atr_short, atr_long, cfg,
        )

        assert [s for s in signals if s.type == "short"]


# ═══════════════════════════════════════════════════════════════════════════
# 止损/止盈计算测试
# ═══════════════════════════════════════════════════════════════════════════

class TestStopLossTakeProfit:
    """验证初始止损和止盈从正确的ATR值计算得出。"""

    def test_long_initial_sl_correct(self) -> None:
        """多头止损 = 入场价 - (短期ATR × sl_multiplier)。"""
        cfg = _make_cfg(atr={"sl_multiplier": 2.0})
        n = 10
        high = np.arange(100, 110, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # 在第5根K线穿越
        psar = np.array([90.0, 91.0, 92.0, 93.0, 94.0, 95.0,
                         105.5, 107.0, 108.0, 109.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.array([np.nan, np.nan, 1.0, 1.5, 2.0, 3.0,
                              2.5, 2.0, 1.8, 1.5], dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1, f"Expected 1 long, got {len(long_signals)}"

        s = long_signals[0]
        # 入场价 = high[信号K线] + 偏移量
        expected_entry = high[s.bar_index] + cfg["risk"]["buy_stop_offset_points"] * 0.01
        # 止损 = 入场价 - atr_short[信号K线] * sl_multiplier
        expected_sl = expected_entry - atr_short[s.bar_index] * 2.0
        assert s.sl_price == pytest.approx(expected_sl)

    def test_short_initial_sl_correct(self) -> None:
        """空头止损 = 入场价 + (短期ATR × sl_multiplier)。"""
        cfg = _make_cfg(atr={"sl_multiplier": 1.5})
        n = 10

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第3根K线看跌翻转: psar[3]=103.5 > high[3]=103, psar[2]=100 < high[2]=102
        psar = np.array([95.0, 96.0, 100.0, 103.5, 105.0,
                         106.0, 107.0, 108.0, 109.0, 110.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.array([np.nan, np.nan, 1.0, 2.0, 2.5,
                              3.0, 2.0, 3.5, 2.0, 1.5], dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1

        s = short_signals[0]
        expected_entry = close[s.bar_index]
        expected_sl = expected_entry + atr_short[s.bar_index] * 1.5
        assert s.sl_price == pytest.approx(expected_sl)

    def test_long_tp_correct(self) -> None:
        """多头止盈 = 入场价 + (长期ATR × tp_multiplier)。"""
        cfg = _make_cfg(atr={"tp_multiplier": 4.0})
        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar在第5根K线上穿前高：
        # psar[5]=105.5 > high[4]=104  且  psar[4]=99.0 <= high[3]=103
        psar = np.array([95.0, 96.0, 97.0, 98.0, 99.0, 105.5,
                         106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.array([np.nan, np.nan, 4.0, 5.0, 6.0,
                             6.5, 5.0, 4.0], dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        s = long_signals[0]
        assert s.bar_index == 5
        expected_entry = high[s.bar_index] + cfg["risk"]["buy_stop_offset_points"] * 0.01
        expected_tp = expected_entry + atr_long[s.bar_index] * 4.0
        assert s.tp_price == pytest.approx(expected_tp)

    def test_short_tp_correct(self) -> None:
        """空头止盈 = 入场价 - (长期ATR × tp_multiplier)。"""
        cfg = _make_cfg(atr={"tp_multiplier": 2.5})
        n = 10

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第3根K线看跌翻转: psar[3]=103.5 > high[3]=103, psar[2]=100 < high[2]=102
        psar = np.array([95.0, 96.0, 100.0, 103.5, 105.0,
                         106.0, 107.0, 108.0, 109.0, 110.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.array([np.nan, np.nan, 3.0, 4.0, 5.0,
                             6.0, 5.0, 4.0, 3.0, 2.0], dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_signals = [s for s in signals if s.type == "short"]
        assert len(short_signals) == 1

        s = short_signals[0]
        expected_entry = close[s.bar_index]
        expected_tp = expected_entry - atr_long[s.bar_index] * 2.5
        assert s.tp_price == pytest.approx(expected_tp)


# ═══════════════════════════════════════════════════════════════════════════
# 追踪止损测试——多头（基于ATR）
# ═══════════════════════════════════════════════════════════════════════════

class TestLongTrailingStop:
    """多头追踪止损：基于ATR，仅向上移动，永不扩大。"""

    def test_long_trailing_moves_up(self) -> None:
        """价格上涨→多头追踪止损随价格上移。"""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})

        # 持仓1：止损在100.0
        sl = 100.0

        # 价格上涨：最低价=105, ATR=2 → 新止损 = 105 - 4 = 101 > 100 ✓
        sl = calc_long_trailing_stop(105.0, 2.0, sl, cfg)
        assert sl == pytest.approx(101.0)

        # 价格继续上涨：最低价=110, ATR=2 → 新止损 = 110 - 4 = 106 > 101 ✓
        sl = calc_long_trailing_stop(110.0, 2.0, sl, cfg)
        assert sl == pytest.approx(106.0)

    def test_long_trailing_never_moves_down(self) -> None:
        """价格下跌→多头追踪止损不向下移动（不扩大）。"""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})

        # 止损已收紧到106.0
        sl = 106.0

        # 价格下跌：最低价=103, ATR=2 → 新止损 = 103 - 4 = 99 < 106 → 保持
        sl = calc_long_trailing_stop(103.0, 2.0, sl, cfg)
        assert sl == pytest.approx(106.0)

    def test_long_trailing_distance_correct(self) -> None:
        """多头追踪止损 = 当前最低价 - (短期ATR × long_trail_multiplier)，
        限制为永不低于前次止损。"""
        cfg = _make_cfg(atr={"long_trail_multiplier": 3.0})

        # 当前最低价=200, ATR=5 → 原始值 = 200 - 15 = 185
        sl = calc_long_trailing_stop(200.0, 5.0, 180.0, cfg)
        assert sl == pytest.approx(185.0)

        # 当前最低价=195, 相同ATR → 原始值 = 195 - 15 = 180, 但前值是185
        sl = calc_long_trailing_stop(195.0, 5.0, sl, cfg)
        assert sl == pytest.approx(185.0)

    def test_trailing_never_widens_long(self) -> None:
        """止损收紧后，不利价格不扩大止损。"""
        cfg = _make_cfg(atr={"long_trail_multiplier": 2.0})
        sl = 110.0
        # 不利变动（价格急剧下跌）
        sl = calc_long_trailing_stop(90.0, 2.0, sl, cfg)
        # 原始值 = 90 - 4 = 86 < 110, 所以保持在110
        assert sl == pytest.approx(110.0)


# ═══════════════════════════════════════════════════════════════════════════
# 追踪止损测试——空头（固定点数）
# ═══════════════════════════════════════════════════════════════════════════

class TestShortTrailingStop:
    """空头追踪止损：固定点数，仅向下移动，永不扩大。"""

    def test_short_trailing_moves_down(self) -> None:
        """价格下跌→空头追踪止损下移。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        # 200点 × 0.01 = 2.00美元追踪距离

        sl = 155.0
        # 价格下跌：最高价=150 → 新止损 = 150 + 2.00 = 152.00 < 155 ✓
        sl = calc_short_trailing_stop(150.0, sl, cfg)
        assert sl == pytest.approx(152.00)

        # 价格继续下跌：最高价=145 → 新止损 = 145 + 2.00 = 147.00 < 152 ✓
        sl = calc_short_trailing_stop(145.0, sl, cfg)
        assert sl == pytest.approx(147.00)

    def test_short_trailing_never_moves_up(self) -> None:
        """价格上涨→空头追踪止损不向上移动（不扩大）。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})

        sl = 147.0
        # 价格上涨（对空头不利）：最高价=155
        # 新止损 = 155 + 2.00 = 157.00 > 147 → 保持在147
        sl = calc_short_trailing_stop(155.0, sl, cfg)
        assert sl == pytest.approx(147.0)

    def test_short_trailing_distance_correct(self) -> None:
        """空头追踪止损 = 当前最高价 + short_fixed_trail_points × 0.01。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 150})
        expected_dist = 150 * 0.01  # 1.50

        # 当前最高价=200, 止损从205收紧
        sl = calc_short_trailing_stop(200.0, 205.0, cfg)
        assert sl == pytest.approx(200.0 + expected_dist)

        # 更不利：最高价上涨，不扩大
        sl = calc_short_trailing_stop(210.0, sl, cfg)
        assert sl == pytest.approx(200.0 + expected_dist)

    def test_trailing_never_widens_short(self) -> None:
        """止损收紧后，不利价格不扩大止损。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        sl = 152.0
        # 价格朝不利方向上涨
        sl = calc_short_trailing_stop(160.0, sl, cfg)
        # 原始值 = 160 + 2 = 162 > 152, 所以保持在152
        assert sl == pytest.approx(152.0)


# ═══════════════════════════════════════════════════════════════════════════
# 边界情况
# ═══════════════════════════════════════════════════════════════════════════

class TestWarmupNoSignals:
    """确保在指标为NaN的预热期间不生成信号。"""

    def test_no_signal_when_atr_is_nan(self) -> None:
        """当触发K线的ATR值为NaN时，不发出信号。"""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第5根K线上穿前高
        psar = np.array([90.0, 91.0, 92.0, 93.0, 100.5, 102.0,
                         103.0, 104.0, 105.0, 106.0,
                         107.0, 108.0, 109.0, 110.0, 111.0,
                         112.0, 113.0, 114.0, 115.0, 116.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)

        # 短期ATR在第5根K线为NaN（周期=14时仅K线>=14有效）
        atr_short = np.full(n, np.nan, dtype=np.float64)
        atr_short[14:] = 2.0  # 从第14根K线起有效
        atr_long = np.full(n, np.nan, dtype=np.float64)
        atr_long[14:] = 5.0

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        # 第5根K线的ATR为NaN→无信号
        long_at_5 = [s for s in signals if s.type == "long" and s.bar_index <= 13]
        assert len(long_at_5) == 0, (
            f"Signals should not be generated when ATR is NaN"
        )

    def test_signals_generated_after_warmup(self) -> None:
        """预热期后，有效的穿越条件确实生成信号。"""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第16根K线穿越
        psar = np.full(n, 50.0, dtype=np.float64)
        psar[15] = 113.0  # <= high[14]=114 ✓
        psar[16] = 116.0  # > high[15]=115 ✓ → 在第16根K线穿越

        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) >= 1, (
            f"Signals should be generated after warmup. Got {len(long_signals)}"
        )
        assert any(s.bar_index == 16 for s in long_signals)


class TestPointToDollarConversion:
    """验证点数是否正确转换为美元（× 0.01）。"""

    def test_buy_stop_offset_in_dollars(self) -> None:
        """偏移量以点数指定；内部价格必须为美元。"""
        cfg = _make_cfg(risk={"buy_stop_offset_points": 50})
        n = 10
        high = np.arange(100, 110, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar在第6根K线穿越：psar[6]=106.5 > high[5]=105
        # 且 psar[5]=93.0 <= high[4]=104
        psar = np.array([90.0, 91.0, 92.0, 93.0, 93.0,
                         93.0, 106.5, 107.0, 108.0, 109.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) == 1

        s = long_signals[0]
        assert s.bar_index == 6, f"Expected signal at bar 6, got {s.bar_index}"
        # 50点 × 0.01美元 = 0.50美元偏移量
        assert s.entry_price == pytest.approx(high[s.bar_index] + 0.50)

    def test_short_trailing_points_to_dollars(self) -> None:
        """固定追踪点数转换为美元：200点→2.00美元。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 200})
        # 200 × 0.01 = 2.00美元
        sl = calc_short_trailing_stop(100.0, 105.0, cfg)
        assert sl == pytest.approx(102.00)


class TestAsymmetryPreserved:
    """多空逻辑必须保持有意的不对称性。"""

    def test_long_entry_is_buy_stop(self) -> None:
        """多头入场始终为挂单Buy Stop订单。"""
        cfg = _make_cfg()
        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar在第4根K线穿越：psar[4]=104.5 > high[3]=103
        # 且 psar[3]=97.0 <= high[2]=102
        psar = np.array([95.0, 96.0, 97.0, 97.0, 104.5,
                         105.0, 106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_sig = [s for s in signals if s.type == "long"]
        assert len(long_sig) >= 1
        for s in long_sig:
            assert s.entry_type == "buy_stop", (
                f"Long signals must be buy_stop, got {s.entry_type}"
            )

    def test_short_entry_is_market(self) -> None:
        """空头入场始终为市价执行。"""
        cfg = _make_cfg()
        n = 10

        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第3根K线看跌翻转: psar[3]=103.5 > high[3]=103, psar[2]=100 < high[2]=102
        psar = np.array([95.0, 96.0, 100.0, 103.5, 105.0,
                         106.0, 107.0, 108.0, 109.0, 110.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        short_sig = [s for s in signals if s.type == "short"]
        for s in short_sig:
            assert s.entry_type == "market", (
                f"Short signals must be market, got {s.entry_type}"
            )

    def test_long_trailing_is_atr_based(self) -> None:
        """多头追踪使用ATR；空头追踪使用固定点数。
        通过验证long_trail_multiplier影响多头但
        short_fixed_trail_points不影响多头来确认。"""
        cfg = _make_cfg(atr={"long_trail_multiplier": 5.0},
                        risk={"short_fixed_trail_points": 999})
        # 多头：使用 atr * 乘数
        sl = calc_long_trailing_stop(100.0, 2.0, 90.0, cfg)
        assert sl == pytest.approx(100.0 - 2.0 * 5.0)

    def test_short_trailing_is_fixed_points(self) -> None:
        """空头追踪仅使用固定追踪点数，不使用ATR。"""
        cfg = _make_cfg(risk={"short_fixed_trail_points": 300})
        # short_fixed_trail_points=300 → 3.00美元
        sl = calc_short_trailing_stop(100.0, 110.0, cfg)
        assert sl == pytest.approx(103.00)


class TestNoLookahead:
    """信号不得使用未来数据——仅使用到信号K线索引为止的数据。"""

    def test_signal_uses_only_current_and_past(self) -> None:
        """入场价、止损、止盈均使用信号K线索引处或之前的数据。
        通过设置极端未来值并确认它们不污染信号来验证。"""
        cfg = _make_cfg()
        n = 20
        high = np.arange(100, 120, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        psar = np.full(n, 50.0, dtype=np.float64)
        psar[10] = 110.5  # > high[9]=109 ✓ 且 psar[9]=50 <= high[8]=108 ✓

        # 在第10根K线穿越
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        # 在信号K线之后设置极端值——应被忽略
        high[11:] = 9999.0
        atr_short[11:] = 9999.0
        atr_long[11:] = 9999.0

        signals = generate_signals(high, low, close, psar, macd_hist,
                                   atr_short, atr_long, cfg)
        long_signals = [s for s in signals if s.type == "long"]
        assert len(long_signals) >= 1

        s = long_signals[0]
        # 止损应使用atr_short[10]=2.0，而非9999.0
        assert s.sl_price < 500.0, "SL should not be based on future (9999) ATR"
        assert s.tp_price < 500.0, "TP should not be based on future (9999) ATR"
        expected_sl = s.entry_price - 2.0 * cfg["atr"]["sl_multiplier"]
        assert s.sl_price == pytest.approx(expected_sl)


class TestConfigDriven:
    """所有数值参数必须来自配置字典，而非硬编码。"""

    def test_sl_changes_with_config(self) -> None:
        """更改配置中的sl_multiplier会改变计算的止损。"""
        cfg_default = _make_cfg(atr={"sl_multiplier": 1.5})
        cfg_wide = _make_cfg(atr={"sl_multiplier": 4.0})

        n = 8
        high = np.arange(100, 108, dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # psar在第5根K线穿越：psar[5]=105.5 > high[4]=104
        # 且 psar[4]=91.0 <= high[3]=103
        psar = np.array([90.0, 91.0, 91.0, 91.0, 91.0,
                         105.5, 106.0, 107.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        sig_default = generate_signals(high, low, close, psar, macd_hist,
                                       atr_short, atr_long, cfg_default)
        sig_wide = generate_signals(high, low, close, psar, macd_hist,
                                    atr_short, atr_long, cfg_wide)

        long_d = [s for s in sig_default if s.type == "long"]
        long_w = [s for s in sig_wide if s.type == "long"]
        assert len(long_d) >= 1
        assert len(long_w) >= 1

        # 更大的乘数→更宽的止损距离
        sl_dist_d = long_d[0].entry_price - long_d[0].sl_price
        sl_dist_w = long_w[0].entry_price - long_w[0].sl_price
        assert sl_dist_w > sl_dist_d, (
            f"SL distance should be wider with larger multiplier: "
            f"{sl_dist_d} vs {sl_dist_w}"
        )

    def test_tp_changes_with_config(self) -> None:
        """更改配置中的tp_multiplier会改变计算的止盈。"""
        cfg_narrow = _make_cfg(atr={"tp_multiplier": 1.0})
        cfg_wide = _make_cfg(atr={"tp_multiplier": 5.0})

        n = 8
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0], dtype=np.float64)
        low = high - 1.0
        close = high - 0.5

        # PSAR在第3根K线看跌翻转: psar[3]=103.5 > high[3]=103, psar[2]=100 < high[2]=102
        psar = np.array([95.0, 96.0, 100.0, 103.5, 105.0,
                         106.0, 107.0, 108.0], dtype=np.float64)
        macd_hist = np.zeros(n, dtype=np.float64)
        atr_short = np.full(n, 2.0, dtype=np.float64)
        atr_long = np.full(n, 5.0, dtype=np.float64)

        sig_narrow = generate_signals(high, low, close, psar, macd_hist,
                                      atr_short, atr_long, cfg_narrow)
        sig_wide = generate_signals(high, low, close, psar, macd_hist,
                                    atr_short, atr_long, cfg_wide)

        short_n = [s for s in sig_narrow if s.type == "short"]
        short_w = [s for s in sig_wide if s.type == "short"]
        assert len(short_n) >= 1
        assert len(short_w) >= 1

        # 空头止盈 = 入场价 - 长期ATR * tp_multiplier
        tp_dist_n = short_n[0].entry_price - short_n[0].tp_price
        tp_dist_w = short_w[0].entry_price - short_w[0].tp_price
        assert tp_dist_w > tp_dist_n, (
            f"TP distance should be wider with larger multiplier: "
            f"{tp_dist_n} vs {tp_dist_w}"
        )
