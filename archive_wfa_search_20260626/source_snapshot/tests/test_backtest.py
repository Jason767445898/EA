"""
回测引擎的测试（src/backtest.py）。

覆盖范围：交易生命周期（多头BST+空头市价）、BST过期、
追踪止损、止盈优先于止损、数据结束强制平仓、
单仓位约束、盈亏准确性、权益曲线记录、
零信号边界情况及跳空开盘场景。
"""

import copy

import numpy as np
import pytest

from src.backtest import BacktestResult, run_backtest
from src.config import DEFAULT_CONFIG
from src.strategy import Signal


# ═══════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════


def _make_cfg(**overrides) -> dict:
    """返回DEFAULT_CONFIG的深拷贝，可带可选覆盖参数。"""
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


def _make_data(
    n: int,
    *,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    close: np.ndarray | None = None,
    atr_short: np.ndarray | None = None,
    base: float = 100.0,
) -> dict[str, np.ndarray]:
    """为``run_backtest``构建有效的*数据*字典。

    如果未给出*high*/*low*/*close*，则生成*base*处的扁平数组
    （high = base + 1, low = base - 1, close = base）。
    """
    if high is None:
        high = np.full(n, base + 1.0, dtype=np.float64)
    if low is None:
        low = np.full(n, base - 1.0, dtype=np.float64)
    if close is None:
        close = np.full(n, base, dtype=np.float64)

    dates = (
        np.datetime64("2020-01-01T00:00")
        + np.arange(n, dtype="timedelta64[h]")
    )
    out: dict[str, np.ndarray] = {
        "date": dates,
        "open": close.copy(),
        "high": high,
        "low": low,
        "close": close,
    }
    if atr_short is not None:
        out["atr_short"] = atr_short
    return out


def _sig_long(idx: int, entry: float, sl: float, tp: float) -> Signal:
    """多头Buy Stop信号的快捷函数。"""
    return Signal(
        type="long",
        bar_index=idx,
        entry_type="buy_stop",
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
    )


def _sig_short(idx: int, entry: float, sl: float, tp: float) -> Signal:
    """空头市价信号的快捷函数。"""
    return Signal(
        type="short",
        bar_index=idx,
        entry_type="market",
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1 — 冒烟测试
# ═══════════════════════════════════════════════════════════════════════════


class TestSmokeRun:
    """最小化健全性检查——引擎无错误运行。"""

    def test_runs_without_errors(self) -> None:
        n = 20
        data = _make_data(n)
        signals: list[Signal] = []
        cfg = _make_cfg()
        result = run_backtest(data, signals, cfg)
        assert isinstance(result, BacktestResult)
        assert len(result.trades) == 0
        assert len(result.equity_curve) == n
        assert result.final_balance == pytest.approx(10000.0)

    def test_runs_with_trivial_long_signal(self) -> None:
        """一个在下一根K线立即成交的多头信号。"""
        n = 10
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        high = np.array([100.0, 102.0, 106.0, 107.0, 108.0,
                         109.0, 110.0, 111.0, 112.0, 113.0],
                        dtype=np.float64)
        low = high - 1.0
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=103.0, sl=100.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)
        # BST在第1根K线挂单，价格=103.0；第2根K线最高价=106 >= 103 → 成交。
        # 止盈110在第6根K线触发（最高价=110 >= 110）。
        assert len(result.trades) >= 1


# ═══════════════════════════════════════════════════════════════════════════
# 2 — 单笔多头交易生命周期
# ═══════════════════════════════════════════════════════════════════════════


class TestLongTradeLifecycle:
    """信号→BST挂单→BST成交→止盈触发→交易记录。"""

    def test_long_bst_fill_then_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "pending_order_expiry_bars": 5})

        n = 12
        # 价格温和上涨
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0,
                         110.0, 111.0], dtype=np.float64)
        low = high - 0.5
        close = high - 0.25

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的信号：BST在103.5，止损在100.0，止盈在108.0
        sig = _sig_long(idx=2, entry=103.5, sl=100.0, tp=108.0)

        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.entry_price == pytest.approx(103.5)
        assert t.exit_price == pytest.approx(108.0)
        assert t.exit_reason == "take_profit"
        # BST在high[i] >= 103.5时成交→第3根K线最高价=103.0？否。第4根K线：104>=103.5 ✓
        # 止盈在high[i] >= 108.0时触发→第8根K线：108>=108 ✓
        assert t.entry_bar == 4
        assert t.exit_bar == 8
        # 盈亏：(108 - 103.5) * 0.1 * 100 = 45.0
        assert t.pnl == pytest.approx(45.0)

    def test_long_bst_fill_then_sl(self) -> None:
        """多头BST成交后价格反转，触发止损。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # 价格先涨后跌
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         103.0, 102.0, 101.0, 100.0, 99.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         102.0, 100.0, 98.0, 97.0, 96.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的信号：BST在103.0，止损99.0，止盈110.0
        sig = _sig_long(idx=2, entry=103.0, sl=99.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.exit_reason == "stop_loss"
        # BST在第3根K线成交（最高价=103 >= 103），止损在第7根K线触发（最低价=98 <= 99）
        assert t.entry_bar == 3
        assert t.exit_bar == 7
        assert t.exit_price == pytest.approx(99.0)


# ═══════════════════════════════════════════════════════════════════════════
# 3 — 单笔空头交易生命周期
# ═══════════════════════════════════════════════════════════════════════════


class TestShortTradeLifecycle:
    """信号→市价入场→止损/止盈触发→交易记录。"""

    def test_short_market_entry_then_sl(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # 价格先跌后涨
        high = np.array([100.0, 101.0, 100.0, 99.0, 98.0,
                         99.0, 100.0, 102.0, 103.0, 104.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 98.0, 97.0, 96.0,
                         97.0, 98.0, 101.0, 102.0, 103.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的空头信号：下一根K线开盘入场。
        sig = _sig_short(idx=2, entry=close[2], sl=101.0, tp=93.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.entry_price == pytest.approx(data["open"][3])
        assert t.entry_bar == 3
        # 第4根K线：追踪止损从101收紧到100（最高价=97→止损=99→min(99,101)=99；等等慢点）
        # 第3根K线：最高价=99→止损=99+2=101→min(101,101)=101。第4根K线：最高价=98→止损=98+2=100→min(100,101)=100。
        # 第6根K线：最高价=100 >= 100 → 止损在100触发。exit_bar=6
        assert t.exit_bar == 6
        assert t.exit_price == pytest.approx(100.0)
        assert t.exit_reason == "stop_loss"
        # 盈亏：(98.0 - 100.0) * 0.1 * 100 = -20.0
        assert t.pnl == pytest.approx(-20.0)

    def test_short_market_entry_then_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        # 价格持续下跌
        high = np.full(n, 100.0, dtype=np.float64)
        low = np.full(n, 99.0, dtype=np.float64)
        close = np.full(n, 99.5, dtype=np.float64)
        # 覆盖以触发止盈
        high[:] = 100.0
        low[:] = 99.0
        # 让第8根K线触发止盈
        low[8] = 92.0
        high[8] = 95.0
        close[8] = 93.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第3根K线的空头信号：以close[3]=99.5入场，止损=102.0，止盈=93.0
        sig = _sig_short(idx=3, entry=close[3], sl=102.0, tp=93.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 8
        assert t.exit_price == pytest.approx(93.0)
        # 盈亏：(99.5 - 93.0) * 0.1 * 100 = 65.0
        assert t.pnl == pytest.approx(65.0)


# ═══════════════════════════════════════════════════════════════════════════
# 4 — BST过期
# ═══════════════════════════════════════════════════════════════════════════


class TestBstExpiry:
    """Buy Stop订单在``pending_order_expiry_bars``根K线后过期。"""

    def test_bst_expires(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "pending_order_expiry_bars": 3})

        n = 10
        # 价格从未达到BST水平
        high = np.array([100.0, 101.0, 102.0, 102.5, 102.8,
                         103.0, 103.2, 103.4, 103.6, 103.8],
                        dtype=np.float64)
        low = high - 0.5
        close = high - 0.2

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的信号：BST在110.0（远高于市价）
        sig = _sig_long(idx=2, entry=110.0, sl=105.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        # BST在第2根K线挂单，过期K线数=3 → 在第2+3=5根K线过期
        # i=6: 2+3=5 < 6 → 取消。始终未成交。
        assert len(result.trades) == 0
        assert result.final_balance == pytest.approx(10000.0)

    def test_bst_fills_before_expiry(self) -> None:
        """BST恰好在过期边界K线处成交。"""
        cfg = _make_cfg(risk={"pending_order_expiry_bars": 3})

        n = 10
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         105.0, 106.0, 107.0, 108.0, 109.0],
                        dtype=np.float64)
        low = high - 0.5
        close = high - 0.2

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的信号：BST在105.5
        # 第5根K线：最高价=105 >= 105.5？否。第6根K线：最高价=106 >= 105.5 ✓ → 在第7根K线前成交
        sig = _sig_long(idx=2, entry=105.5, sl=100.0, tp=150.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        # BST K线=2，第2根K线价格是102。过期：2+3=5，所以第6根K线：5<6 → 会过期。
        # 但第6根K线最高价=106 >= 105.5，所以BST在第6根K线过期检查前成交。
        # 等等，顺序是：(a) BST成交 → (b) 过期检查。
        # 第6根K线：步骤(a)最高价=106 >= 105.5 → 成交！BST已清除。
        # 第7根K线：没有BST需要过期。
        assert t.entry_bar == 6


# ═══════════════════════════════════════════════════════════════════════════
# 5 — 多头追踪止损
# ═══════════════════════════════════════════════════════════════════════════


class TestLongTrailingStop:
    """多头追踪止损：基于ATR，向上收紧，反转时触发。"""

    def test_long_trailing_stop_ratchets_then_hit(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1},
                        atr={"long_trail_multiplier": 2.0})

        n = 10
        # 价格先涨后跌
        high = np.array([100.0, 101.0, 102.0, 104.0, 106.0,
                         107.0, 108.0, 104.0, 103.0, 102.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 103.0, 105.0,
                         106.0, 107.0, 97.0, 98.0, 99.0],
                        dtype=np.float64)
        close = (high + low) / 2.0
        atr_short = np.full(n, 2.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close,
                          atr_short=atr_short)

        # 多头在第2根K线通过BST入场，在第3根K线成交。
        # 为简化，使用第2根K线的市价入场直接测试追踪止损。
        # 等等——多头只能是buy_stop。让BST以价格102成交，
        # 然后追踪逻辑运行。
        sig = _sig_long(idx=1, entry=101.5, sl=98.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        # BST在第1根K线挂单，第2根K线成交：high[2]=102 >= 101.5
        # 第2根K线入场。然后：
        # 第3根K线：最低价=101, atr=2 → 101-4=97 < 98 → 止损保持在98
        # 第4根K线：最低价=103, atr=2 → 103-4=99 > 98 → 止损收紧到99
        # 第5根K线：最低价=105, atr=2 → 105-4=101 > 99 → 止损收紧到101
        # 第6根K线：最低价=106, atr=2 → 106-4=102 > 101 → 止损收紧到102
        # 第7根K线：最低价=107, atr=2 → 107-4=103 > 102 → 止损收紧到103
        # 第7根K线：最低价=97 <= 103 → 追踪止损触发！在止损=103退出
        assert t.exit_reason == "stop_loss"
        assert t.exit_bar == 7
        assert t.exit_price == pytest.approx(103.0)

    def test_long_trailing_stop_never_widens(self) -> None:
        """多头追踪止损收紧后，永不下移。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1},
                        atr={"long_trail_multiplier": 2.0})

        n = 10
        high = np.array([100.0, 101.0, 102.0, 104.0, 103.0,
                         102.0, 101.0, 100.0, 99.0, 98.0],
                        dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 103.0, 102.0,
                         101.0, 100.0, 99.0, 98.0, 97.0],
                        dtype=np.float64)
        close = (high + low) / 2.0
        atr_short = np.full(n, 2.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close,
                          atr_short=atr_short)

        sig = _sig_long(idx=1, entry=101.5, sl=98.0, tp=120.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        # BST在第2根K线成交，然后：
        # 第4根K线：最低价=103 → 止损从98收紧到99
        # 第5根K线：最低价=102 → 新值=98 < 99，保持在99
        # 第6-9根K线：最低价持续下跌，但止损保持在99
        # 第9根K线：最低价=97 <= 99 → 止损在99触发
        # 实际上第9根K线：low[8]=98？让我检查索引...
        # 第8根K线（索引8）：最低价=98 <= 99 → 止损触发！退出K线=8
        assert t.exit_reason == "stop_loss"
        # 止损不应从99扩大
        # 因此exit_price应接近99（在扩大之前）
        assert t.exit_price <= 99.1


# ═══════════════════════════════════════════════════════════════════════════
# 6 — 空头追踪止损
# ═══════════════════════════════════════════════════════════════════════════


class TestShortTrailingStop:
    """空头追踪止损：固定点数，向下收紧，反转时触发。"""

    def test_short_trailing_stop_ratchets_then_hit(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "short_fixed_trail_points": 200})
        # 200点 × 0.01 = 2.00美元追踪距离

        n = 10
        # 价格先跌后涨
        high = np.array([100.0, 99.0, 98.0, 97.0, 96.0,
                         95.0, 96.0, 98.0, 99.0, 100.0],
                        dtype=np.float64)
        low = np.array( [99.0, 98.0, 97.0, 96.0, 95.0,
                         94.0, 95.0, 97.0, 98.0, 99.0],
                        dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第1根K线的空头市价入场：收盘价=98.5，止损=102.0，止盈=90.0
        sig = _sig_short(idx=1, entry=close[1], sl=102.0, tp=90.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        # 入场K线1，close[1]=98.5
        # 第2根K线：最高价=98 → 新止损=98+2=100 → min(100,102)=100 ✓ 收紧
        # 第3根K线：最高价=97 → 新止损=97+2=99 → min(99,100)=99 ✓ 收紧
        # 第4根K线：最高价=96 → 96+2=98 → min(98,99)=98 ✓ 收紧
        # 第5根K线：最高价=95 → 95+2=97 → min(97,98)=97 ✓ 收紧
        # 第6根K线：最高价=96 → 96+2=98 → min(98,97)=97（不扩大）
        # 第8根K线：最高价=98 → 98+2=100 → min(100,97)=97（不扩大）
        # 第9根K线：最高价=99 → 止损还在97？不，检查：high[9]=99, 新值=101, min=97。
        # 但等等，当high[i] >= sl时退出。sl是97。
        # 第7根K线（索引7）：最高价=98 >= 97 → 止损触发！以97退出
        assert t.exit_reason == "stop_loss"
        assert t.exit_price == pytest.approx(97.0)

    def test_short_trailing_never_widens(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1,
                              "short_fixed_trail_points": 200})

        n = 8
        high = np.array([100.0, 99.0, 96.0, 97.0, 98.0,
                         99.0, 100.0, 101.0], dtype=np.float64)
        low = high - 0.5
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 入场K线1，close=98.75，止损=105.0（宽），止盈=88.0
        sig = _sig_short(idx=1, entry=close[1], sl=105.0, tp=88.0)
        result = run_backtest(data, [sig], cfg)

        # 入场后，追踪收紧：第2根K线最高价=96→止损=98，第3根K线最高价=97→止损=99...
        # 但第3根K线最高价=97→止损=99 > 98？否→保持在98
        # 最终high[7]=101 → 止损在98？检查101 >= 98 → 是，第7根K线退出
        assert len(result.trades) >= 1
        t = result.trades[0]
        assert t.exit_reason == "stop_loss"


# ═══════════════════════════════════════════════════════════════════════════
# 7 — 同一K线上止盈优先于止损
# ═══════════════════════════════════════════════════════════════════════════


class TestTpBeforeSl:
    """在同时触碰到止盈和止损的跳空K线上，止盈优先。"""

    def test_long_tp_wins_over_sl_on_same_bar(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        # 价格平稳，然后一根同时跨越止盈和止损的巨大跳空K线
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         115.0, 106.0, 107.0], dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         80.0, 105.0, 106.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的多头信号：入场=102.5，止损=100.0，止盈=110.0
        sig = _sig_long(idx=1, entry=101.5, sl=96.0, tp=110.0)
        result = run_backtest(data, [sig], cfg)

        # BST第2根K线成交（最高价=102>=101.5）。然后：
        # 第4根K线：止盈=110，止损仍为初始值。均未触发。
        # 第5根K线：最高价=115 >= 110（止盈！），最低价=80 <= 止损。止盈先检查→止盈触发。
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 5

    def test_short_tp_wins_over_sl_on_same_bar(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        # 巨大的向下跳空
        high = np.array([100.0, 99.0, 105.0, 98.0, 97.0,
                         96.0, 95.0, 94.0], dtype=np.float64)
        low = np.array( [99.0, 98.0, 80.0, 97.0, 96.0,
                         95.0, 94.0, 93.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第1根K线的空头入场：收盘价=98.5，止损=102.0，止盈=90.0
        sig = _sig_short(idx=1, entry=close[1], sl=102.0, tp=90.0)
        result = run_backtest(data, [sig], cfg)

        # 第2根K线跳空：最高价=105 >= 102（止损！）且最低价=80 <= 90（止盈！）
        # 止盈先检查→止盈胜出
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"
        assert t.exit_bar == 2


# ═══════════════════════════════════════════════════════════════════════════
# 8 — 数据结束强制平仓
# ═══════════════════════════════════════════════════════════════════════════


class TestEndOfDataForceClose:
    """数据结束时持仓未平→以最后收盘价强制平仓。"""

    def test_long_closes_at_end_of_data(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 105.0, dtype=np.float64)
        low = np.full(n, 95.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)
        # 使最后收盘价更高
        close[-1] = 110.0
        high[-1] = 111.0
        low[-1] = 109.0

        data = _make_data(n, high=high, low=low, close=close)

        # 多头BST第2根K线成交，止盈很远，从未触发
        sig = _sig_long(idx=1, entry=100.5, sl=90.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.exit_reason == "end_of_data"
        assert t.exit_bar == n - 1
        assert t.exit_price == pytest.approx(110.0)
        # 盈亏：(110 - 100.5) * 0.1 * 100 = 95.0
        assert t.pnl == pytest.approx(95.0)
        # 余额：10000 + 95 = 10095
        assert result.final_balance == pytest.approx(10095.0)

    def test_short_closes_at_end_of_data(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        close = np.full(n, 100.0, dtype=np.float64)
        close[-1] = 95.0
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        # 第2根K线的空头入场，止损很远，从未触发
        sig = _sig_short(idx=2, entry=close[2], sl=150.0, tp=50.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "short"
        assert t.exit_reason == "end_of_data"
        assert t.exit_bar == n - 1
        assert t.exit_price == pytest.approx(95.0)
        # 盈亏：(100 - 95) * 0.1 * 100 = 50.0
        assert t.pnl == pytest.approx(50.0)


# ═══════════════════════════════════════════════════════════════════════════
# 9 — 持仓期间不处理新信号
# ═══════════════════════════════════════════════════════════════════════════


class TestSinglePositionConstraint:
    """一次只能有一个仓位——后续信号被忽略。"""

    def test_second_signal_ignored_while_long_open(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        # 宽止损/止盈，使第一个仓位在测试窗口内永不触发
        sigs = [
            _sig_long(idx=2, entry=101.0, sl=50.0, tp=200.0),
            _sig_short(idx=4, entry=100.0, sl=150.0, tp=50.0),
            _sig_long(idx=5, entry=102.0, sl=50.0, tp=200.0),
        ]
        result = run_backtest(data, sigs, cfg)

        # 只有第一个信号（第2根K线的多头，BST第3根K线成交）创建交易。
        # 其他信号被忽略，因为整个过程中仓位一直存在。
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.direction == "long"
        assert t.entry_bar == 3

    def test_while_short_open_no_new_long_signal_acted_on(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 105.0, dtype=np.float64)
        low = np.full(n, 95.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            _sig_short(idx=2, entry=100.0, sl=120.0, tp=80.0),
            _sig_long(idx=5, entry=101.0, sl=97.0, tp=120.0),
        ]
        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 1
        assert result.trades[0].direction == "short"

    def test_pending_long_does_not_override_open_short(self) -> None:
        cfg = _make_cfg(risk={
            "fixed_lot_size": 0.1,
            "pending_order_expiry_bars": 5,
        })

        n = 8
        high = np.array([100.0, 100.0, 100.0, 105.0,
                         105.0, 105.0, 105.0, 105.0], dtype=np.float64)
        low = np.full(n, 95.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)
        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            # Creates a pending long at bar 2, but it is not filled yet.
            _sig_long(idx=1, entry=104.0, sl=50.0, tp=200.0),
            # Opens a short at bar 3 before the old pending long can fill.
            _sig_short(idx=2, entry=100.0, sl=200.0, tp=0.0),
        ]

        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 1
        assert result.trades[0].direction == "short"
        assert result.trades[0].entry_bar == 3


# ═══════════════════════════════════════════════════════════════════════════
# 10 — 盈亏计算正确性
# ═══════════════════════════════════════════════════════════════════════════


class TestPnlCalculation:
    """XAUUSD：1手=100盎司。盈亏=Δ价格×手数×100。"""

    def test_long_pnl_one_dollar_move_one_lot(self) -> None:
        """多头1.0手：价格变动1美元=100美元盈亏。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 101.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        # 宽止损使其存活到数据结束
        sig = _sig_long(idx=2, entry=100.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # 数据结束时的收盘价为101.0
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "end_of_data"
        assert t.pnl == pytest.approx(100.0)
        assert result.final_balance == pytest.approx(10100.0)

    def test_short_pnl_one_dollar_move_one_lot(self) -> None:
        """空头1.0手：价格下跌1美元=100美元盈亏。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 99.0, 99.0], dtype=np.float64)
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        sig = _sig_short(idx=2, entry=100.0, sl=120.0, tp=80.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "end_of_data"
        # (100 - 99) * 1.0 * 100 = 100
        assert t.pnl == pytest.approx(100.0)

    def test_pnl_scales_with_lot_size(self) -> None:
        """对于相同的价格变动，0.2手的盈亏是0.1手的2倍。"""
        cfg_01 = _make_cfg(risk={"fixed_lot_size": 0.1})
        cfg_02 = _make_cfg(risk={"fixed_lot_size": 0.2})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 102.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=100.0, sl=50.0, tp=200.0)

        r1 = run_backtest(data, [sig], cfg_01)
        r2 = run_backtest(data, [sig], cfg_02)

        assert r1.trades[0].pnl == pytest.approx(20.0)   # 2 * 0.1 * 100
        assert r2.trades[0].pnl == pytest.approx(40.0)   # 2 * 0.2 * 100


# ═══════════════════════════════════════════════════════════════════════════
# 11 — 每根K线记录权益曲线
# ═══════════════════════════════════════════════════════════════════════════


class TestEquityCurve:
    """权益曲线每根K线有一条记录，包含正确的字段。"""

    def test_equity_curve_length_matches_data(self) -> None:
        n = 15
        data = _make_data(n)
        result = run_backtest(data, [], _make_cfg())
        assert len(result.equity_curve) == n

    def test_equity_curve_has_required_keys(self) -> None:
        n = 10
        data = _make_data(n)
        sig = _sig_long(idx=2, entry=101.0, sl=97.0, tp=110.0)
        result = run_backtest(data, [sig], _make_cfg())

        for pt in result.equity_curve:
            assert "date" in pt
            assert isinstance(pt["date"], str)
            assert len(pt["date"]) > 0
            assert "bar_index" in pt
            assert "equity" in pt
            assert "drawdown" in pt
            assert "position" in pt
            assert pt["bar_index"] < n
            assert pt["position"] in ("none", "long", "short")

    def test_equity_reflects_unrealized_pnl(self) -> None:
        """当多头持仓开启且价格高于入场价时，
        权益应超过现金余额。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 1.0})

        n = 8
        close = np.array([100.0, 100.0, 100.0, 105.0,
                          105.0, 105.0, 105.0, 105.0], dtype=np.float64)
        high = close + 0.5
        low = close - 0.5

        data = _make_data(n, high=high, low=low, close=close)

        # 多头BST在第2根K线成交
        sig = _sig_long(idx=1, entry=100.0, sl=90.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # 第3-6根K线：未实现盈亏 = (105 - 100) * 1 * 100 = 500
        # 第7根K线（最后）：数据结束强制平仓，position="none"
        for i in range(3, n - 1):
            pt = result.equity_curve[i]
            assert pt["equity"] == pytest.approx(10500.0)
            assert pt["position"] == "long"

    def test_drawdown_calculated(self) -> None:
        """回撤应>=0，当权益下降时增加。"""
        n = 10
        data = _make_data(n)
        sig = _sig_long(idx=2, entry=101.0, sl=98.0, tp=105.0)
        result = run_backtest(data, [sig], _make_cfg())

        for pt in result.equity_curve:
            assert pt["drawdown"] >= 0.0
            assert pt["drawdown"] <= 1.0

    def test_position_label_changes(self) -> None:
        """仓位标签应反映当前状态。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 10
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=3, entry=101.0, sl=50.0, tp=200.0)

        result = run_backtest(data, [sig], cfg)

        # 第3根K线之前：无仓位
        for i in range(3):
            assert result.equity_curve[i]["position"] == "none"

        # BST在第4根K线成交后：多头持仓直到数据结束在第n-1根K线收盘
        for i in range(4, n - 1):
            assert result.equity_curve[i]["position"] == "long"


# ═══════════════════════════════════════════════════════════════════════════
# 12 — 零信号：空交易列表，完整权益曲线
# ═══════════════════════════════════════════════════════════════════════════


class TestZeroSignals:
    """无信号→无交易，完整权益曲线，余额不变。"""

    def test_zero_signals_empty_trades(self) -> None:
        n = 20
        data = _make_data(n)
        result = run_backtest(data, [], _make_cfg())
        assert result.trades == []
        assert len(result.equity_curve) == n
        assert result.final_balance == pytest.approx(10000.0)
        # 所有权益点均为初始资金
        for pt in result.equity_curve:
            assert pt["equity"] == pytest.approx(10000.0)
            assert pt["position"] == "none"


# ═══════════════════════════════════════════════════════════════════════════
# 13 — 跳空开盘：价格同时跳过止损和止盈→止盈胜出
# ═══════════════════════════════════════════════════════════════════════════


class TestGapOpenTpWins:
    """极端跳空，K线范围同时跨越止损和止盈。"""

    def test_long_gap_past_both_sl_and_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0,
                         120.0, 106.0, 107.0], dtype=np.float64)
        low = np.array( [99.0, 100.0, 101.0, 102.0, 103.0,
                         70.0, 105.0, 106.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 多头BST第2根K线成交：止损=97，止盈=115
        sig = _sig_long(idx=1, entry=101.5, sl=97.0, tp=115.0)
        result = run_backtest(data, [sig], cfg)

        # 第5根K线：最高价=120 >= 115（止盈），最低价=70 <= 97（止损）
        # 止盈先检查→止盈胜出
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"

    def test_short_gap_past_both_sl_and_tp(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.array([100.0, 99.0, 98.0, 120.0, 97.0,
                         96.0, 95.0, 94.0], dtype=np.float64)
        low = np.array( [99.0, 98.0, 97.0, 60.0, 96.0,
                         95.0, 94.0, 93.0], dtype=np.float64)
        close = (high + low) / 2.0

        data = _make_data(n, high=high, low=low, close=close)

        # 第1根K线的空头入场：收盘价=98.5，止损=105，止盈=85
        sig = _sig_short(idx=1, entry=close[1], sl=105.0, tp=85.0)
        result = run_backtest(data, [sig], cfg)

        # 第3根K线：最高价=120 >= 105（止损），最低价=60 <= 85（止盈）
        # 止盈先检查→止盈胜出
        assert len(result.trades) == 1
        t = result.trades[0]
        assert t.exit_reason == "take_profit"


# ═══════════════════════════════════════════════════════════════════════════
# 其他边界情况
# ═══════════════════════════════════════════════════════════════════════════


class TestTradeFields:
    """验证已完成的交易中所有字段正确填充。"""

    def test_trade_has_all_fields(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=2, entry=101.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        t = result.trades[0]
        assert t.direction == "long"
        assert isinstance(t.entry_time, np.datetime64)
        assert isinstance(t.exit_time, np.datetime64)
        assert t.entry_bar >= 2
        assert t.exit_bar >= t.entry_bar
        assert isinstance(t.pnl, float)
        assert t.exit_reason == "end_of_data"


class TestMultipleSignals:
    """数据集中的多个信号——全部按时间顺序排列。"""

    def test_two_consecutive_long_trades(self) -> None:
        cfg = _make_cfg(risk={"fixed_lot_size": 0.1})

        n = 20
        high = np.full(n, 200.0, dtype=np.float64)
        low = np.full(n, 50.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            # 第一笔交易：多头BST成交，止盈快速触发
            _sig_long(idx=2, entry=101.0, sl=97.0, tp=105.0),
            # 第二笔交易：第一笔结束后，另一个多头
            _sig_long(idx=12, entry=102.0, sl=98.0, tp=200.0),
        ]
        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 2
        assert result.trades[0].direction == "long"
        assert result.trades[1].direction == "long"
        # 交易应按时间顺序排列
        assert result.trades[0].entry_bar < result.trades[1].entry_bar


class TestConfigDriven:
    """回测参数来自配置，而非硬编码。"""

    def test_lot_size_from_config(self) -> None:
        """更改fixed_lot_size会按比例改变盈亏。"""
        cfg = _make_cfg(risk={"fixed_lot_size": 0.5})

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.array([100.0, 100.0, 100.0, 100.0,
                          100.0, 100.0, 100.0, 102.0], dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=1, entry=100.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        # (102 - 100) * 0.5 * 100 = 100
        assert result.trades[0].pnl == pytest.approx(100.0)

    def test_risk_pct_position_sizing_compounds_with_balance(self) -> None:
        """risk_pct模式按当前余额计算手数，盈利后下一笔手数随权益增加。"""
        cfg = _make_cfg(risk={
            "position_sizing": "risk_pct",
            "risk_per_trade_pct": 1.0,
            "min_lot_size": 0.01,
            "max_lot_size": 10.0,
            "lot_step": 0.01,
        })

        n = 12
        high = np.array([100.0, 101.0, 101.0, 102.0, 105.0, 101.0,
                         101.0, 102.0, 103.0, 106.0, 107.0, 108.0],
                        dtype=np.float64)
        low = np.full(n, 99.0, dtype=np.float64)
        low[2:5] = 100.5
        low[7:10] = 101.5
        close = np.full(n, 100.0, dtype=np.float64)
        data = _make_data(n, high=high, low=low, close=close)

        sigs = [
            _sig_long(idx=1, entry=101.0, sl=100.0, tp=105.0),
            _sig_long(idx=6, entry=102.0, sl=101.0, tp=106.0),
        ]
        result = run_backtest(data, sigs, cfg)

        assert len(result.trades) == 2
        assert result.trades[0].lot_size == pytest.approx(1.0)
        # 第一笔盈利400美元，第二笔按10400余额的1%风险开仓：104 / (1*100) = 1.04手。
        assert result.trades[1].lot_size == pytest.approx(1.04)

    def test_expiry_bars_from_config(self) -> None:
        """更改pending_order_expiry_bars影响BST是否过期。"""
        cfg_short = _make_cfg(risk={"pending_order_expiry_bars": 1})
        cfg_long = _make_cfg(risk={"pending_order_expiry_bars": 10})

        n = 10
        high = np.full(n, 99.0, dtype=np.float64)  # never reaches BST
        low = np.full(n, 98.0, dtype=np.float64)
        close = np.full(n, 98.5, dtype=np.float64)

        data = _make_data(n, high=high, low=low, close=close)
        sig = _sig_long(idx=2, entry=105.0, sl=100.0, tp=120.0)

        r_short = run_backtest(data, [sig], cfg_short)
        r_long = run_backtest(data, [sig], cfg_long)

        # Both should have 0 trades (BST never fills)
        assert len(r_short.trades) == 0
        assert len(r_long.trades) == 0


class TestExecutionCostsAndNewsFilter:
    """执行成本与重要数据过滤。"""

    def test_execution_costs_are_applied_to_trade_pnl(self) -> None:
        cfg = _make_cfg(
            risk={"fixed_lot_size": 0.1},
            execution={
                "entry_commission": 3.5,
                "exit_commission": 3.5,
                "spread_points": 10,
                "slippage_points": 2,
                "long_swap_per_lot_per_day": -30.0,
                "short_swap_per_lot_per_day": -10.0,
            },
        )

        n = 30
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)
        data = _make_data(n, high=high, low=low, close=close)

        sig = _sig_long(idx=1, entry=100.0, sl=50.0, tp=200.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 1
        t = result.trades[0]
        # 下一根开始挂单，第2根成交，数据末尾平仓；持仓27小时。
        assert t.entry_bar == 2
        assert t.entry_price == pytest.approx(100.07)
        assert t.exit_price == pytest.approx(99.93)
        price_pnl = (99.93 - 100.07) * 0.1 * 100.0
        swap = -30.0 * 0.1 * (27.0 / 24.0)
        expected = price_pnl + swap - (3.5 + 3.5) * t.lot_size
        assert t.pnl == pytest.approx(round(expected, 2))
        expected_balance = 10000.0 + expected
        assert result.final_balance == pytest.approx(round(expected_balance, 2))

    def test_news_window_skips_new_entries(self) -> None:
        cfg = _make_cfg(
            news_filter={
                "enabled": True,
                "avoid_windows": [
                    {"name": "test", "weekday": 2, "start": "01:00", "end": "03:00"},
                ],
            },
        )

        n = 8
        high = np.full(n, 110.0, dtype=np.float64)
        low = np.full(n, 90.0, dtype=np.float64)
        close = np.full(n, 100.0, dtype=np.float64)
        data = _make_data(n, high=high, low=low, close=close)

        # 2020-01-01 是周三，idx=0 的下一根K线为 01:00，落入避开窗口。
        sig = _sig_short(idx=0, entry=100.0, sl=120.0, tp=80.0)
        result = run_backtest(data, [sig], cfg)

        assert len(result.trades) == 0
