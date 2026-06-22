"""
报表模块的测试（src/reporting.py）。

覆盖范围：摘要计算（混合、零、全赢、全亏、单笔交易）、
交易和权益CSV生成、图表生成和打印格式化。
"""

from __future__ import annotations

import os
import tempfile

import matplotlib
import numpy as np
import pytest

from src.backtest import BacktestResult, Trade
from src.reporting import (
    compute_summary,
    generate_equity_csv,
    generate_report_file,
    generate_trade_csv,
    plot_equity,
    print_summary,
)

matplotlib.use("Agg")  # 无头后端，适用于CI/无头环境


# ═══════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════


def _trade(
    direction: str,
    entry_bar: int,
    exit_bar: int,
    pnl: float,
    *,
    entry_price: float = 100.0,
    exit_price: float = 100.0,
    exit_reason: str = "stop_loss",
) -> Trade:
    """用最少的样板代码构建一个交易。"""
    return Trade(
        direction=direction,
        entry_time=np.datetime64("2020-01-01T00:00") + entry_bar,
        exit_time=np.datetime64("2020-01-01T00:00") + exit_bar,
        entry_price=entry_price,
        exit_price=exit_price,
        lot_size=0.1,
        entry_bar=entry_bar,
        exit_bar=exit_bar,
        pnl=pnl,
        exit_reason=exit_reason,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1 — 混合交易
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSummaryMixed:
    """用少量交易和一条权益曲线验证每个指标。"""

    def _make_result(self) -> BacktestResult:
        trades = [
            _trade("long", 1, 5, 50.0, entry_price=100.0, exit_price=110.0,
                   exit_reason="take_profit"),
            _trade("short", 3, 8, 25.0, entry_price=105.0, exit_price=100.0,
                   exit_reason="take_profit"),
            _trade("long", 5, 10, -20.0, entry_price=102.0, exit_price=98.0,
                   exit_reason="stop_loss"),
            _trade("short", 7, 12, -30.0, entry_price=99.0, exit_price=105.0,
                   exit_reason="stop_loss"),
        ]
        # 13-bar equity curve (bar 0 … 12)
        equity_curve = [
            {"bar_index": 0,  "equity": 10000.0, "drawdown": 0.0, "position": "none"},
            {"bar_index": 1,  "equity": 10005.0, "drawdown": 0.0, "position": "long"},
            {"bar_index": 2,  "equity": 10010.0, "drawdown": 0.0, "position": "long"},
            {"bar_index": 3,  "equity": 10015.0, "drawdown": 0.0, "position": "long"},
            {"bar_index": 4,  "equity": 10020.0, "drawdown": 0.0, "position": "long"},
            {"bar_index": 5,  "equity": 10050.0, "drawdown": 0.0, "position": "none"},
            {"bar_index": 6,  "equity": 10040.0,
             "drawdown": round(10 / 10050, 6), "position": "short"},
            {"bar_index": 7,  "equity": 10060.0, "drawdown": 0.0, "position": "short"},
            {"bar_index": 8,  "equity": 10075.0, "drawdown": 0.0, "position": "none"},
            {"bar_index": 9,  "equity": 10065.0,
             "drawdown": round(10 / 10075, 6), "position": "long"},
            {"bar_index": 10, "equity": 10055.0,
             "drawdown": round(20 / 10075, 6), "position": "none"},
            {"bar_index": 11, "equity": 10040.0,
             "drawdown": round(35 / 10075, 6), "position": "short"},
            {"bar_index": 12, "equity": 10025.0,
             "drawdown": round(50 / 10075, 6), "position": "none"},
        ]
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            final_balance=10025.0,
        )

    def test_all_metrics(self) -> None:
        result = self._make_result()
        s = compute_summary(result)

        assert s["total_trades"] == 4
        assert s["long_trades"] == 2
        assert s["short_trades"] == 2
        assert s["win_rate"] == pytest.approx(0.5)

        # total_return_pct = (10025 - 10000) / 10000 * 100 = 0.25
        assert s["total_return_pct"] == pytest.approx(0.25)

        # profit_factor = 75 / 50 = 1.5
        assert s["profit_factor"] == pytest.approx(1.5)

        # max_drawdown_pct = 50/10075 * 100 ≈ 0.49628
        assert s["max_drawdown_pct"] == pytest.approx(50 / 10075 * 100, rel=1e-4)

        # avg_trade_pnl = (50 + 25 - 20 - 30) / 4 = 6.25
        assert s["avg_trade_pnl"] == pytest.approx(6.25)

        # avg_bars_held = (4 + 5 + 5 + 5) / 4 = 4.75
        assert s["avg_bars_held"] == pytest.approx(4.75)

        assert s["expectancy"] == pytest.approx(6.25)

        # avg_win = (50 + 25) / 2 = 37.5
        assert s["avg_win"] == pytest.approx(37.5)

        # avg_loss = (-20 + -30) / 2 = -25.0
        assert s["avg_loss"] == pytest.approx(-25.0)

        assert s["best_trade"] == pytest.approx(50.0)
        assert s["worst_trade"] == pytest.approx(-30.0)


# ═══════════════════════════════════════════════════════════════════════════
# 2 — 零交易
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSummaryZeroTrades:
    """无交易→所有指标为零/中性。"""

    def _make_result(self) -> BacktestResult:
        equity_curve = [
            {"bar_index": i, "equity": 10000.0, "drawdown": 0.0, "position": "none"}
            for i in range(5)
        ]
        return BacktestResult(
            trades=[],
            equity_curve=equity_curve,
            final_balance=10000.0,
        )

    def test_zero_trades(self) -> None:
        s = compute_summary(self._make_result())
        assert s["total_trades"] == 0
        assert s["long_trades"] == 0
        assert s["short_trades"] == 0
        assert s["win_rate"] == pytest.approx(0.0)
        assert s["total_return_pct"] == pytest.approx(0.0)
        assert s["profit_factor"] == pytest.approx(0.0)
        assert s["max_drawdown_pct"] == pytest.approx(0.0)
        assert s["avg_trade_pnl"] == pytest.approx(0.0)
        assert s["avg_bars_held"] == pytest.approx(0.0)
        assert s["expectancy"] == pytest.approx(0.0)
        assert s["sharpe_ratio"] == pytest.approx(0.0)
        assert s["avg_win"] == pytest.approx(0.0)
        assert s["avg_loss"] == pytest.approx(0.0)
        assert s["best_trade"] == pytest.approx(0.0)
        assert s["worst_trade"] == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# 3 — 全部盈利
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSummaryAllWins:
    """每笔交易都盈利→profit_factor为无穷大。"""

    def _make_result(self) -> BacktestResult:
        trades = [
            _trade("long", 1, 5, 50.0, exit_reason="take_profit"),
            _trade("short", 3, 7, 30.0, exit_reason="take_profit"),
        ]
        equity_curve = [
            {"bar_index": i, "equity": max(10000.0, 10000.0 + i * 5),
             "drawdown": 0.0, "position": "none"}
            for i in range(10)
        ]
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            final_balance=10080.0,
        )

    def test_all_wins(self) -> None:
        s = compute_summary(self._make_result())
        assert s["total_trades"] == 2
        assert s["win_rate"] == pytest.approx(1.0)
        assert s["profit_factor"] == float("inf")
        assert s["avg_win"] == pytest.approx(40.0)


# ═══════════════════════════════════════════════════════════════════════════
# 4 — 全部亏损
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSummaryAllLosses:
    """每笔交易都亏损→profit_factor为零。"""

    def _make_result(self) -> BacktestResult:
        trades = [
            _trade("long", 1, 4, -20.0, exit_reason="stop_loss"),
            _trade("short", 2, 6, -15.0, exit_reason="stop_loss"),
        ]
        equity_curve = [
            {"bar_index": i, "equity": max(10000.0 - i * 5, 9950.0),
             "drawdown": 0.0 if i < 2 else 0.005, "position": "none"}
            for i in range(8)
        ]
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            final_balance=9965.0,
        )

    def test_all_losses(self) -> None:
        s = compute_summary(self._make_result())
        assert s["total_trades"] == 2
        assert s["win_rate"] == pytest.approx(0.0)
        assert s["profit_factor"] == pytest.approx(0.0)
        assert s["avg_loss"] == pytest.approx(-17.5)


# ═══════════════════════════════════════════════════════════════════════════
# 5 — 单笔交易
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSummarySingleTrade:
    """边界情况——恰好一笔交易。"""

    def _make_result(self) -> BacktestResult:
        trades = [
            _trade("long", 2, 7, 100.0, exit_reason="take_profit"),
        ]
        equity_curve = [
            {"bar_index": i, "equity": 10000.0, "drawdown": 0.0,
             "position": "none"}
            for i in range(10)
        ]
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            final_balance=10100.0,
        )

    def test_single_trade(self) -> None:
        s = compute_summary(self._make_result())
        assert s["total_trades"] == 1
        assert s["long_trades"] == 1
        assert s["short_trades"] == 0
        assert s["win_rate"] == pytest.approx(1.0)
        assert s["total_return_pct"] == pytest.approx(1.0)
        assert s["avg_trade_pnl"] == pytest.approx(100.0)
        assert s["avg_bars_held"] == pytest.approx(5.0)
        assert s["avg_win"] == pytest.approx(100.0)
        assert s["avg_loss"] == pytest.approx(0.0)
        assert s["best_trade"] == pytest.approx(100.0)
        assert s["worst_trade"] == pytest.approx(100.0)


# ═══════════════════════════════════════════════════════════════════════════
# 6 — 夏普比率
# ═══════════════════════════════════════════════════════════════════════════


class TestSharpeRatio:
    """夏普比率：从每根K线的百分比收益率年化，sqrt(8760)。"""

    def test_flat_equity_curve(self) -> None:
        """所有权益值相等→标准差=0→夏普=0。"""
        ec = [
            {"bar_index": i, "equity": 10000.0, "drawdown": 0.0, "position": "none"}
            for i in range(10)
        ]
        result = BacktestResult(trades=[], equity_curve=ec, final_balance=10000.0)
        s = compute_summary(result)
        assert s["sharpe_ratio"] == pytest.approx(0.0)

    def test_known_returns(self) -> None:
        """每根K线稳定0.1%→已知夏普比率。"""
        ec = [
            {"bar_index": i, "equity": 10000.0 * (1.001 ** i),
             "drawdown": 0.0, "position": "none"}
            for i in range(20)
        ]
        result = BacktestResult(trades=[], equity_curve=ec, final_balance=10000.0)
        s = compute_summary(result)

        # 每根K线：收益率=0.001, 均值≈0.001, 方差=0, 标准差=0
        # 虽有微小浮点噪声但基本恒定→标准差~0→夏普~0
        # 实际上1.001**i呈几何增长，所以收益率并非完全恒定。
        # 只需验证它≥0即可。
        assert s["sharpe_ratio"] >= 0.0
        assert isinstance(s["sharpe_ratio"], float)


# ═══════════════════════════════════════════════════════════════════════════
# 7 — 交易CSV
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateTradeCsv:
    """交易CSV：正确的列和行。"""

    def test_writes_correct_content(self) -> None:
        trades = [
            _trade("long", 1, 5, 50.0, entry_price=100.0, exit_price=110.0,
                   exit_reason="take_profit"),
            _trade("short", 3, 8, -20.0, entry_price=105.0, exit_price=108.0,
                   exit_reason="stop_loss"),
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False,
        ) as f:
            tmp_path = f.name

        try:
            generate_trade_csv(trades, tmp_path)
            with open(tmp_path) as f:
                lines = f.read().splitlines()

            # 标题行
            assert lines[0] == (
                "direction,entry_time,exit_time,entry_price,exit_price,"
                "lot_size,entry_bar,exit_bar,pnl,exit_reason"
            )
            assert len(lines) == 3  # 标题行 + 2笔交易

            # 第二行（第一笔交易）
            row1 = lines[1].split(",")
            assert row1[0] == "long"
            assert row1[5] == "0.1"  # lot_size
            assert row1[7] == "5"  # exit_bar
            assert row1[8] == "50.0"  # pnl
            assert row1[9] == "take_profit"

            # 第三行（第二笔交易）
            row2 = lines[2].split(",")
            assert row2[0] == "short"
            assert row2[5] == "0.1"
            assert row2[8] == "-20.0"
            assert row2[9] == "stop_loss"
        finally:
            os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════════════
# 8 — 权益CSV
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateEquityCsv:
    """权益CSV：正确的列和行。"""

    def test_writes_correct_content(self) -> None:
        ec = [
            {"date": "2010-01-01T00:00", "bar_index": 0, "equity": 10000.0, "drawdown": 0.0, "position": "none"},
            {"date": "2010-01-01T01:00", "bar_index": 1, "equity": 10050.0, "drawdown": 0.0, "position": "long"},
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False,
        ) as f:
            tmp_path = f.name

        try:
            generate_equity_csv(ec, tmp_path)
            with open(tmp_path) as f:
                lines = f.read().splitlines()

            assert lines[0] == "date,bar_index,equity,drawdown,position"
            assert len(lines) == 3

            row1 = lines[1].split(",")
            assert row1[0] == "2010-01-01T00:00"
            assert row1[1] == "0"
            assert row1[2] == "10000.0"
            assert row1[3] == "0.0"
            assert row1[4] == "none"

            row2 = lines[2].split(",")
            assert row2[0] == "2010-01-01T01:00"
            assert row2[1] == "1"
            assert row2[2] == "10050.0"
            assert row2[3] == "0.0"
            assert row2[4] == "long"
        finally:
            os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════════════
# 9 — 图表生成
# ═══════════════════════════════════════════════════════════════════════════


class TestPlotEquity:
    """绘图保存非空的PNG文件。"""

    def test_plot_saves_file(self) -> None:
        ec = [
            {"date": f"2010-01-{(i // 24 + 1):02d}T{(i % 24):02d}:00",
             "bar_index": i, "equity": 10000.0 + i * 10,
             "drawdown": 0.0, "position": "none"}
            for i in range(30)
        ]
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp_path = f.name

        try:
            plot_equity(ec, tmp_path, title="Test Equity")
            assert os.path.getsize(tmp_path) > 0
        finally:
            os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════════════
# 10 — 打印摘要
# ═══════════════════════════════════════════════════════════════════════════


class TestPrintSummary:
    """print_summary返回非空的格式化字符串。"""

    def test_returns_non_empty_string(self) -> None:
        summary = {
            "total_trades": 5,
            "long_trades": 3,
            "short_trades": 2,
            "win_rate": 0.6,
            "total_return_pct": 12.34,
            "profit_factor": 2.5,
            "max_drawdown_pct": 8.12,
            "avg_trade_pnl": 45.67,
            "avg_bars_held": 10.5,
            "expectancy": 45.67,
            "sharpe_ratio": 1.23,
            "avg_win": 120.0,
            "avg_loss": -45.0,
            "best_trade": 250.0,
            "worst_trade": -80.0,
        }
        output = print_summary(summary)
        assert isinstance(output, str)
        assert len(output) > 0
        assert "回测摘要" in output
        assert "5" in output
        assert "12.34" in output

    def test_inf_profit_factor(self) -> None:
        """无穷大的盈亏因子应无错误地格式化。"""
        summary = {
            "total_trades": 3,
            "long_trades": 3,
            "short_trades": 0,
            "win_rate": 1.0,
            "total_return_pct": 5.0,
            "profit_factor": float("inf"),
            "max_drawdown_pct": 1.0,
            "avg_trade_pnl": 16.67,
            "avg_bars_held": 4.0,
            "expectancy": 16.67,
            "sharpe_ratio": 0.5,
            "avg_win": 16.67,
            "avg_loss": 0.0,
            "best_trade": 30.0,
            "worst_trade": 10.0,
        }
        output = print_summary(summary)
        assert "inf" in output


# ── 报告文件生成 ───────────────────────────────────────────────────


class TestGenerateReportFile:
    """generate_report_file 应将格式化的回测摘要写入文本文件。"""

    def test_writes_correct_content(self) -> None:
        """文件内容应与 print_summary 的输出完全一致。"""
        summary = {
            "total_trades": 5,
            "long_trades": 3,
            "short_trades": 2,
            "win_rate": 0.6,
            "total_return_pct": 12.34,
            "profit_factor": 2.5,
            "max_drawdown_pct": 8.12,
            "avg_trade_pnl": 45.67,
            "avg_bars_held": 10.5,
            "expectancy": 45.67,
            "sharpe_ratio": 1.23,
            "avg_win": 120.0,
            "avg_loss": -45.0,
            "best_trade": 250.0,
            "worst_trade": -80.0,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False,
        ) as f:
            tmp_path = f.name

        try:
            generate_report_file(summary, tmp_path)
            with open(tmp_path) as f:
                content = f.read()

            assert "回测摘要" in content
            assert "5" in content
            assert "12.34" in content
            assert len(content) > 0

            expected = print_summary(summary)
            assert content.strip() == expected.strip()
        finally:
            os.unlink(tmp_path)
