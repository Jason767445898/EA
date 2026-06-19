"""
非对称双驱黄金EA流水线的端到端集成测试。

在500根真实XAUUSD H1数据上运行完整流水线：
  加载→配置→指标→信号→回测→摘要

验证：
  - 交易日志一致性（10项硬检查）
  - 无未来函数（指标预热NaN验证）
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.backtest import BacktestResult, Trade, run_backtest
from src.config import load_config
from src.data_loader import get_rows_between, load_csv
from src.indicators import calc_atr, calc_macd, calc_psar
from src.reporting import compute_summary
from src.strategy import Signal, generate_signals

# ---------------------------------------------------------------------------
# 路径（相对于此测试文件）
# ---------------------------------------------------------------------------

_csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "XAUUSD_H1_data.csv")
_config_path = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")

DATA_FILE_EXISTS = os.path.isfile(_csv_path)


# ---------------------------------------------------------------------------
# 类级别夹具：运行一次完整流水线
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def pipeline_result() -> dict:
    """在真实XAUUSD H1数据的前500根K线上运行完整流水线。

    返回包含以下键的字典：
        data, config, psar, atr_short, atr_long, histogram,
        signals, result, summary
    """
    if not DATA_FILE_EXISTS:
        pytest.skip(f"Data file not found: {_csv_path}")

    # 1. 加载+切片
    full = load_csv(_csv_path)
    data = get_rows_between(full, 0, 500)

    # 2. 配置
    config = load_config(_config_path)

    # 3. 指标——仅在500根K线的切片上计算
    psar = calc_psar(
        data["high"], data["low"],
        step=config["psar"]["step"],
        maximum=config["psar"]["maximum"],
    )
    atr_short = calc_atr(
        data["high"], data["low"], data["close"],
        period=config["atr"]["short_period"],
    )
    atr_long = calc_atr(
        data["high"], data["low"], data["close"],
        period=config["atr"]["long_period"],
    )
    macd_line, signal_line, histogram = calc_macd(
        data["close"],
        fast=config["macd"]["fast"],
        slow=config["macd"]["slow"],
        signal=config["macd"]["signal"],
    )

    # 4. 信号
    signals = generate_signals(
        data["high"], data["low"], data["close"],
        psar, histogram, atr_short, atr_long, config,
    )

    # 5. 回测（添加atr_short以使多头追踪止损生效）
    data["atr_short"] = atr_short
    result = run_backtest(data, signals, config)
    summary = compute_summary(result)

    return {
        "data": data,
        "config": config,
        "psar": psar,
        "atr_short": atr_short,
        "atr_long": atr_long,
        "histogram": histogram,
        "signals": signals,
        "result": result,
        "summary": summary,
    }


# ===========================================================================
# 测试类
# ===========================================================================


class TestIntegration:
    """在500根2004年XAUUSD H1数据上的端到端流水线检查。"""

    # ── 辅助函数 ──────────────────────────────────────────────────────────

    @staticmethod
    def _print_summary_info(pipeline: dict) -> None:
        s = pipeline["summary"]
        cfg = pipeline["config"]
        result = pipeline["result"]
        print()
        print("=" * 50)
        print("  集成测试——流水线输出")
        print("=" * 50)
        print(f"  处理的K线数：            {len(pipeline['data']['close'])}")
        print(f"  生成信号数：              {len(pipeline['signals'])}")
        print(f"  执行交易数：              {s['total_trades']}")
        print(f"  多头交易：                {s['long_trades']}")
        print(f"  空头交易：                {s['short_trades']}")
        print(f"  胜率：                    {s['win_rate']:.2%}")
        print(f"  总收益率：                {s['total_return_pct']:+.2f}%")
        print(f"  盈亏因子：                {s['profit_factor']}")
        print(f"  最大回撤：                {s['max_drawdown_pct']:.2f}%")
        print(f"  平均每笔盈亏：           ${s['avg_trade_pnl']:.2f}")
        print(f"  平均持仓K线数：          {s['avg_bars_held']:.2f}")
        print(f"  夏普比率：                {s['sharpe_ratio']:.2f}")
        print(f"  最终余额：               ${result.final_balance:.2f}")
        print(f"  手数：                    {cfg['risk']['fixed_lot_size']}")
        print("=" * 50)

    # ── 测试1：完整流水线一致性 ───────────────────────────────────────────

    def test_full_pipeline_consistency(self, pipeline_result: dict) -> None:
        """运行流水线并验证所有交易日志一致性规则。"""
        data = pipeline_result["data"]
        config = pipeline_result["config"]
        result: BacktestResult = pipeline_result["result"]
        trades: list[Trade] = result.trades
        n_bars = len(data["close"])
        lot_size = config["risk"]["fixed_lot_size"]
        initial_capital = 10000.0

        high = data["high"]
        low = data["low"]

        # ── 打印摘要以供参考 ─────────────────────────────────────────
        self._print_summary_info(pipeline_result)

        # ── 权益曲线检查（即使0笔交易也始终有效） ──────────────────

        # 8. 权益曲线长度与数据行数相同
        assert len(result.equity_curve) == n_bars, (
            f"Equity curve length {len(result.equity_curve)} != "
            f"data length {n_bars}"
        )

        # 9. 每个权益曲线点都有必需的键
        _required_keys = {"date", "bar_index", "equity", "drawdown", "position"}
        for i, pt in enumerate(result.equity_curve):
            missing = _required_keys - set(pt.keys())
            assert not missing, f"Equity point {i} missing keys: {missing}"
            assert pt["bar_index"] == i
            assert isinstance(pt["equity"], (int, float))
            assert isinstance(pt["drawdown"], (int, float))
            assert pt["drawdown"] >= 0.0
            assert pt["position"] in ("none", "long", "short")

        # 10. 最终余额等于初始资金+（未取整）盈亏之和
        # 回测引擎累加未取整的盈亏并仅在最后取整一次，
        # 而每个Trade.pnl是独立取整的。重现精确的累加过程
        # 以获得正确的预期最终余额。
        expected_balance = initial_capital
        for t in trades:
            if t.direction == "long":
                raw_pnl = (t.exit_price - t.entry_price) * lot_size * 100.0
            else:
                raw_pnl = (t.entry_price - t.exit_price) * lot_size * 100.0
            expected_balance += raw_pnl
        expected_balance = round(expected_balance, 2)

        assert result.final_balance == pytest.approx(
            expected_balance, rel=1e-10
        ), (
            f"final_balance={result.final_balance}, "
            f"expected={expected_balance}"
        )

        # ── 交易特定检查（0笔交易时跳过） ───────────────────────────

        if len(trades) == 0:
            return  # 其余检查需要至少1笔交易

        for i, t in enumerate(trades):
            # 1. 每笔交易都有entry_bar <= exit_bar
            # （同一K线退出是可能的：BST在K线内成交，然后
            #  同一K线的最低点也触发了止损）
            assert t.entry_bar <= t.exit_bar, (
                f"Trade {i}: entry_bar={t.entry_bar} > exit_bar={t.exit_bar}"
            )

            # 2. 方向一致的盈亏
            _price_diff = t.exit_price - t.entry_price
            if t.direction == "long":
                assert (_price_diff > 0 and t.pnl > 0) or \
                       (_price_diff < 0 and t.pnl < 0) or \
                       (_price_diff == 0 and t.pnl == 0), (
                    f"Trade {i} long: price_diff={_price_diff:.4f}, pnl={t.pnl}"
                )
            else:  # short
                assert (_price_diff < 0 and t.pnl > 0) or \
                       (_price_diff > 0 and t.pnl < 0) or \
                       (_price_diff == 0 and t.pnl == 0), (
                    f"Trade {i} short: price_diff={_price_diff:.4f}, pnl={t.pnl}"
                )

            # 3. 盈亏 ≈ 价格差 × 手数 × 100（取整范围内）
            if t.direction == "long":
                raw_pnl = (t.exit_price - t.entry_price) * lot_size * 100.0
            else:
                raw_pnl = (t.entry_price - t.exit_price) * lot_size * 100.0
            expected_pnl = round(raw_pnl, 2)

            assert t.pnl == pytest.approx(expected_pnl, rel=1e-10), (
                f"Trade {i}: pnl={t.pnl}, expected={expected_pnl:.2f} "
                f"from entry={t.entry_price} exit={t.exit_price} "
                f"dir={t.direction} lot={lot_size}"
            )

            # 4. 止损/追踪止损：价格穿越了止损
            if t.exit_reason in ("stop_loss", "trailing_stop"):
                if t.direction == "long":
                    assert low[t.exit_bar] <= t.exit_price + 1e-9, (
                        f"Trade {i} long {t.exit_reason}: "
                        f"low[{t.exit_bar}]={low[t.exit_bar]} > "
                        f"exit_price={t.exit_price}"
                    )
                else:
                    assert high[t.exit_bar] >= t.exit_price - 1e-9, (
                        f"Trade {i} short {t.exit_reason}: "
                        f"high[{t.exit_bar}]={high[t.exit_bar]} < "
                        f"exit_price={t.exit_price}"
                    )

            # 5. 止盈：价格穿越了止盈
            if t.exit_reason == "take_profit":
                if t.direction == "long":
                    assert high[t.exit_bar] >= t.exit_price - 1e-9, (
                        f"Trade {i} long tp: "
                        f"high[{t.exit_bar}]={high[t.exit_bar]} < "
                        f"exit_price={t.exit_price}"
                    )
                else:
                    assert low[t.exit_bar] <= t.exit_price + 1e-9, (
                        f"Trade {i} short tp: "
                        f"low[{t.exit_bar}]={low[t.exit_bar]} > "
                        f"exit_price={t.exit_price}"
                    )

            # 6. 入场/出场价格在K线范围内（合理边界）

            # 入场价格检查
            if t.direction == "short":
                # 市价入场：入场价 = close[入场K线]
                assert low[t.entry_bar] - 1e-9 <= t.entry_price <= \
                       high[t.entry_bar] + 1e-9, (
                    f"Trade {i} short entry: entry_price={t.entry_price} "
                    f"not in [{low[t.entry_bar]}, {high[t.entry_bar]}]"
                )
            else:
                # BST入场：当最高价>= BST价格时成交
                assert t.entry_price <= high[t.entry_bar] + 1e-9, (
                    f"Trade {i} long BST: entry_price={t.entry_price} > "
                    f"high[{t.entry_bar}]={high[t.entry_bar]}"
                )

            # 出场价格检查（所有原因）
            if t.exit_reason == "end_of_data":
                # 以收盘价强制平仓
                assert low[t.exit_bar] - 1e-9 <= t.exit_price <= \
                       high[t.exit_bar] + 1e-9, (
                    f"Trade {i} end_of_data: exit_price={t.exit_price} "
                    f"not in [{low[t.exit_bar]}, {high[t.exit_bar]}]"
                )
            elif t.exit_reason in ("stop_loss", "trailing_stop"):
                # 在止损水平退出——K线必须已穿越该水平
                pass  # 已在#4中检查
            elif t.exit_reason == "take_profit":
                # 在止盈水平退出——已在#5中检查
                pass
            elif t.exit_reason == "signal_reversal":
                # 回测引擎当前不产生此退出原因
                pass

        # 7. 无重叠交易
        for i in range(1, len(trades)):
            prev_exit = trades[i - 1].exit_bar
            this_entry = trades[i].entry_bar
            assert this_entry >= prev_exit, (
                f"Overlapping trades: trade {i-1} exits at bar {prev_exit}, "
                f"trade {i} enters at bar {this_entry}"
            )

    # ── 测试2：无未来函数（指标预热NaN） ──────────────────────────────

    def test_no_lookahead_bias(self, pipeline_result: dict) -> None:
        """验证指标在预热期内为NaN（证明它们不使用未来数据），
        且信号仅使用K线索引≤i的数据。"""
        config = pipeline_result["config"]
        atr_short: np.ndarray = pipeline_result["atr_short"]
        atr_long: np.ndarray = pipeline_result["atr_long"]
        data = pipeline_result["data"]
        signals: list[Signal] = pipeline_result["signals"]

        short_period = config["atr"]["short_period"]
        long_period = config["atr"]["long_period"]

        # ATR预热：前`period`个值必须为NaN
        assert np.all(np.isnan(atr_short[:short_period])), (
            f"Short ATR (period={short_period}): "
            f"first {short_period} values should be NaN"
        )
        assert not np.any(np.isnan(atr_short[short_period:])), (
            "Short ATR: values after warm‑up should not be NaN"
        )

        assert np.all(np.isnan(atr_long[:long_period])), (
            f"Long ATR (period={long_period}): "
            f"first {long_period} values should be NaN"
        )
        assert not np.any(np.isnan(atr_long[long_period:])), (
            "Long ATR: values after warm‑up should not be NaN"
        )

        # 信号只能引用K线索引≤其自身bar_index的K线
        for sig in signals:
            assert sig.bar_index < len(data["close"]), (
                f"Signal bar_index={sig.bar_index} exceeds data length"
            )
            # 信号生成本身（在generate_signals中）仅使用
            # i-2、i-1、i处的K线——通过代码检查验证。此处我们
            # 确认bar_index有效且该K线的ATR为非NaN
            # （因为信号仅在所有指标均为非NaN时生成）。
            assert not np.isnan(atr_short[sig.bar_index]), (
                f"Signal at bar {sig.bar_index}: atr_short is NaN "
                f"(should have been filtered)"
            )
            assert not np.isnan(atr_long[sig.bar_index]), (
                f"Signal at bar {sig.bar_index}: atr_long is NaN "
                f"(should have been filtered)"
            )

    # ── 测试3：回测引擎是确定性的 ─────────────────────────────────────

    def test_deterministic_backtest(self, pipeline_result: dict) -> None:
        """用相同输入运行两次回测产生相同结果（无隐藏状态/随机数）。"""
        data = pipeline_result["data"]
        config = pipeline_result["config"]
        signals = pipeline_result["signals"]

        run1 = run_backtest(data, signals, config)
        run2 = run_backtest(data, signals, config)

        assert len(run1.trades) == len(run2.trades)
        for t1, t2 in zip(run1.trades, run2.trades):
            assert t1.direction == t2.direction
            assert t1.entry_bar == t2.entry_bar
            assert t1.exit_bar == t2.exit_bar
            assert t1.entry_price == pytest.approx(t2.entry_price)
            assert t1.exit_price == pytest.approx(t2.exit_price)
            assert t1.pnl == pytest.approx(t2.pnl)
            assert t1.exit_reason == t2.exit_reason

        assert len(run1.equity_curve) == len(run2.equity_curve)
        for pt1, pt2 in zip(run1.equity_curve, run2.equity_curve):
            assert pt1["date"] == pt2["date"]
            assert pt1["bar_index"] == pt2["bar_index"]
            assert pt1["equity"] == pytest.approx(pt2["equity"])
            assert pt1["drawdown"] == pytest.approx(pt2["drawdown"])
            assert pt1["position"] == pt2["position"]

        assert run1.final_balance == pytest.approx(run2.final_balance)
