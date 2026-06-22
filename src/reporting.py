"""
回测结果报告模块。

计算汇总统计量，生成交易/权益CSV文件，并绘制
权益曲线。专为XAUUSD H1数据设计 — 无pandas依赖。
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from typing import Any


def _ensure_matplotlib_runtime_dirs() -> None:
    """确保Matplotlib和Fontconfig使用可写缓存目录。"""

    def _is_writable_dir(path: str) -> bool:
        if not path:
            return False
        try:
            os.makedirs(path, exist_ok=True)
            probe = tempfile.TemporaryFile(dir=path)
            probe.close()
            return True
        except OSError:
            return False

    cache_root = os.path.join(tempfile.gettempdir(), "ea_matplotlib_cache")
    mpl_dir = os.path.join(cache_root, "matplotlib")
    xdg_dir = os.path.join(cache_root, "xdg")
    fontconfig_dir = os.path.join(xdg_dir, "fontconfig")

    if not _is_writable_dir(os.environ.get("MPLCONFIGDIR", "")):
        os.makedirs(mpl_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = mpl_dir

    xdg_env = os.environ.get("XDG_CACHE_HOME", "")
    fontconfig_env_dir = os.path.join(xdg_env, "fontconfig") if xdg_env else ""
    if not _is_writable_dir(xdg_env) or not _is_writable_dir(fontconfig_env_dir):
        os.makedirs(fontconfig_dir, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = xdg_dir
    else:
        os.makedirs(fontconfig_env_dir, exist_ok=True)


_ensure_matplotlib_runtime_dirs()

import matplotlib
import matplotlib.dates as mdates

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from datetime import datetime

# ── 配置中文字体支持 ───────────────────────────────────
# macOS: Arial Unicode MS / PingFang HK / Heiti TC
# Windows: SimHei / Microsoft YaHei
# Linux: 需安装 fonts-noto-cjk 或 wqy-zenhei
plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang HK",
    "Heiti TC",
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False  # 修复负号显示

from src.backtest import BacktestResult, Trade

# ── H1数据一个日历年的K线数 ─────────────────────────
_BARS_PER_YEAR = 8760  # 24小时 × 365天


# ---------------------------------------------------------------------------
# 汇总统计计算
# ---------------------------------------------------------------------------


def compute_summary(
    backtest_result: BacktestResult,
    initial_capital: float = 10000.0,
) -> dict[str, Any]:
    """从完成的回测计算汇总统计量。

    参数:
        backtest_result: 回测运行的结果。
        initial_capital: 起始账户余额（默认10000）。

    返回:
        包含模块规范中列出的每个指标的字典。
    """
    trades = backtest_result.trades
    equity_curve = backtest_result.equity_curve
    final_balance = backtest_result.final_balance
    total = len(trades)

    # ── 按方向统计交易数量 ───────────────────────────────────────
    long_trades = sum(1 for t in trades if t.direction == "long")
    short_trades = sum(1 for t in trades if t.direction == "short")

    # ── 盈亏分类 ─────────────────────────────────────────────────────
    pnls = [t.pnl for t in trades]
    winning_pnls = [p for p in pnls if p > 0]
    losing_pnls = [p for p in pnls if p < 0]
    gross_profit = sum(winning_pnls)
    gross_loss = abs(sum(losing_pnls))  # positive number

    # ── 胜率 ────────────────────────────────────────────────────────
    win_count = len(winning_pnls)
    win_rate = win_count / total if total > 0 else 0.0

    # ── 总收益率 ────────────────────────────────────────────────────
    total_return_pct = (
        (final_balance - initial_capital) / initial_capital * 100.0
    )

    # ── 盈亏比 ───────────────────────────────────────────────────
    if gross_loss == 0:
        profit_factor = float("inf") if gross_profit > 0 else 0.0
    else:
        profit_factor = gross_profit / gross_loss

    # ── 最大回撤 ────────────────────────────────────────────────────
    max_dd = max((pt["drawdown"] for pt in equity_curve), default=0.0)
    max_drawdown_pct = max_dd * 100.0

    # ── 平均交易盈亏（也等于期望值） ──────────────────────
    avg_trade_pnl = sum(pnls) / total if total > 0 else 0.0

    # ── 平均持仓K线数 ───────────────────────────────────────────────
    if total > 0:
        avg_bars_held = sum(t.exit_bar - t.entry_bar for t in trades) / total
    else:
        avg_bars_held = 0.0

    # ── 期望值（按规范与avg_trade_pnl相同） ─────────────────────
    expectancy = avg_trade_pnl

    # ── 夏普比率（年化，0%无风险利率） ────────────────────────
    sharpe_ratio = _compute_sharpe(equity_curve)

    # ── 盈利/亏损的平均值与极值 ────────────────────────────────
    avg_win = sum(winning_pnls) / len(winning_pnls) if winning_pnls else 0.0
    avg_loss = sum(losing_pnls) / len(losing_pnls) if losing_pnls else 0.0
    best_trade = max(pnls) if pnls else 0.0
    worst_trade = min(pnls) if pnls else 0.0

    return {
        "total_trades": total,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "win_rate": win_rate,
        "total_return_pct": total_return_pct,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_drawdown_pct,
        "avg_trade_pnl": avg_trade_pnl,
        "avg_bars_held": avg_bars_held,
        "expectancy": expectancy,
        "sharpe_ratio": sharpe_ratio,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
    }


def _compute_sharpe(equity_curve: list[dict]) -> float:
    """从权益曲线计算年化夏普比率。

    使用每根K线的百分比收益率，通过sqrt(8760)进行年化。
    """
    n = len(equity_curve)
    if n < 2:
        return 0.0

    equities = [pt["equity"] for pt in equity_curve]

    # 每根K线的百分比收益率
    returns = []
    for i in range(1, n):
        prev = equities[i - 1]
        if prev == 0:
            continue
        returns.append((equities[i] - prev) / prev)

    if len(returns) < 2:
        return 0.0

    mean_r = sum(returns) / len(returns)
    var_r = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
    std_r = math.sqrt(var_r)

    if std_r == 0:
        return 0.0

    return mean_r / std_r * math.sqrt(_BARS_PER_YEAR)


# ---------------------------------------------------------------------------
# CSV生成
# ---------------------------------------------------------------------------


def generate_trade_csv(trades: list[Trade], filepath: str) -> None:
    """写入每行一笔交易的CSV文件。

    列: ``direction,entry_time,exit_time,entry_price,exit_price,lot_size,
    entry_bar,exit_bar,pnl,exit_reason``。
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "direction", "entry_time", "exit_time", "entry_price",
            "exit_price", "lot_size", "entry_bar", "exit_bar", "pnl", "exit_reason",
        ])
        for t in trades:
            writer.writerow([
                t.direction,
                t.entry_time,
                t.exit_time,
                t.entry_price,
                t.exit_price,
                t.lot_size,
                t.entry_bar,
                t.exit_bar,
                t.pnl,
                t.exit_reason,
            ])


def generate_equity_csv(equity_curve: list[dict], filepath: str) -> None:
    """写入逐K线权益数据CSV。

    列: ``bar_index,equity,drawdown,position``。
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "bar_index", "equity", "drawdown", "position"])
        for pt in equity_curve:
            writer.writerow([
                pt["date"],
                pt["bar_index"],
                pt["equity"],
                pt["drawdown"],
                pt["position"],
            ])


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------


def plot_equity(
    equity_curve: list[dict],
    filepath: str,
    title: str = "权益曲线",
) -> None:
    """通过matplotlib保存专业的权益曲线图。

    上下双子图布局：上图75%为权益曲线，下图25%为回撤填充。
    X轴使用日期格式（ISO 8601），自动选择刻度间隔。
    """
    # ── 解析日期 ──────────────────────────────────────────────
    dates = [datetime.fromisoformat(pt["date"]) for pt in equity_curve]
    x_dates = mdates.date2num(dates)
    equities = [pt["equity"] for pt in equity_curve]
    drawdowns = [pt["drawdown"] * 100.0 for pt in equity_curve]

    # ── 双子图布局（上:权益 75%, 下:回撤 25%） ──────────────
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    # ── 上图: 权益曲线 ───────────────────────────────────────
    ax1.plot(x_dates, equities, color="#2563eb", linewidth=1.2)
    ax1.set_ylabel("权益 ($)", color="#2563eb", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.grid(True, alpha=0.3)
    ax1.set_title(title, fontsize=13, fontweight="semibold", pad=12)

    # ── 下图: 回撤填充 ──────────────────────────────────────
    ax2.fill_between(
        x_dates, drawdowns, 0,
        color="#dc2626", alpha=0.3, step="pre",
    )
    ax2.set_ylabel("回撤 (%)", color="#dc2626", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.set_ylim(bottom=0)  # 回撤始终 ≥ 0

    # ── 日期格式化（共用x轴） ───────────────────────────────
    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(formatter)
    # 旋转标签避免重叠
    for label in ax2.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 终端输出
# ---------------------------------------------------------------------------


def _format_summary(summary: dict[str, Any]) -> str:
    """将汇总字典格式化为多行字符串。"""
    lines: list[str] = []
    lines.append("=" * 50)
    lines.append("  回测摘要")
    lines.append("=" * 50)
    lines.append("")
    lines.append(f"  总交易:               {summary['total_trades']}")
    lines.append(f"  多头交易:             {summary['long_trades']}")
    lines.append(f"  空头交易:             {summary['short_trades']}")
    lines.append("")

    wr = summary["win_rate"]
    lines.append(f"  胜率:                 {wr:.2%}")

    tr = summary["total_return_pct"]
    sign = "+" if tr >= 0 else ""
    lines.append(f"  总收益率:             {sign}{tr:.2f}%")

    pf = summary["profit_factor"]
    if pf == float("inf"):
        pf_str = "inf"
    else:
        pf_str = f"{pf:.2f}"
    lines.append(f"  盈亏比:               {pf_str}")

    lines.append(f"  最大回撤:             {summary['max_drawdown_pct']:.2f}%")
    lines.append("")
    lines.append(f"  平均交易盈亏:         ${summary['avg_trade_pnl']:.2f}")
    lines.append(f"  平均持仓K线数:        {summary['avg_bars_held']:.2f}")
    lines.append(f"  期望值:               ${summary['expectancy']:.2f}")
    lines.append(f"  夏普比率:             {summary['sharpe_ratio']:.2f}")
    lines.append("")
    lines.append(f"  平均盈利:             ${summary['avg_win']:.2f}")
    lines.append(f"  平均亏损:             ${summary['avg_loss']:.2f}")
    lines.append(f"  最佳交易:             ${summary['best_trade']:.2f}")
    lines.append(f"  最差交易:             ${summary['worst_trade']:.2f}")
    lines.append("")
    lines.append("=" * 50)

    return "\n".join(lines)


def print_summary(summary: dict[str, Any]) -> str:
    """将汇总字典格式化为终端输出并打印。"""
    output = _format_summary(summary)
    print(output)
    return output


def generate_report_file(summary: dict[str, Any], filepath: str) -> None:
    """将回测汇总写入文本文件。"""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(_format_summary(summary))
