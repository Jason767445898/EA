"""
Reporting module for backtest results.

Computes summary statistics, generates trade/equity CSVs, and plots
equity curves.  Designed for XAUUSD H1 data — no pandas dependency.
"""

from __future__ import annotations

import csv
import math
from typing import Any

import matplotlib.pyplot as plt

from src.backtest import BacktestResult, Trade

# ── bar count in one calendar year for H1 data ─────────────────────────
_BARS_PER_YEAR = 8760  # 24 h × 365 d


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------


def compute_summary(
    backtest_result: BacktestResult,
    initial_capital: float = 10000.0,
) -> dict[str, Any]:
    """Compute summary statistics from a completed backtest.

    Args:
        backtest_result: The result of a backtest run.
        initial_capital: Starting account balance (default 10 000).

    Returns:
        A dict with keys for every metric listed in the module spec.
    """
    trades = backtest_result.trades
    equity_curve = backtest_result.equity_curve
    final_balance = backtest_result.final_balance
    total = len(trades)

    # ── trade counts by direction ───────────────────────────────────────
    long_trades = sum(1 for t in trades if t.direction == "long")
    short_trades = sum(1 for t in trades if t.direction == "short")

    # ── PnL buckets ─────────────────────────────────────────────────────
    pnls = [t.pnl for t in trades]
    winning_pnls = [p for p in pnls if p > 0]
    losing_pnls = [p for p in pnls if p < 0]
    gross_profit = sum(winning_pnls)
    gross_loss = abs(sum(losing_pnls))  # positive number

    # ── win rate ────────────────────────────────────────────────────────
    win_count = len(winning_pnls)
    win_rate = win_count / total if total > 0 else 0.0

    # ── total return ────────────────────────────────────────────────────
    total_return_pct = (
        (final_balance - initial_capital) / initial_capital * 100.0
    )

    # ── profit factor ───────────────────────────────────────────────────
    if gross_loss == 0:
        profit_factor = float("inf") if gross_profit > 0 else 0.0
    else:
        profit_factor = gross_profit / gross_loss

    # ── max drawdown ────────────────────────────────────────────────────
    max_dd = max((pt["drawdown"] for pt in equity_curve), default=0.0)
    max_drawdown_pct = max_dd * 100.0

    # ── average trade PnL (also equals expectancy) ──────────────────────
    avg_trade_pnl = sum(pnls) / total if total > 0 else 0.0

    # ── average bars held ───────────────────────────────────────────────
    if total > 0:
        avg_bars_held = sum(t.exit_bar - t.entry_bar for t in trades) / total
    else:
        avg_bars_held = 0.0

    # ── expectancy (same as avg_trade_pnl per spec) ─────────────────────
    expectancy = avg_trade_pnl

    # ── Sharpe ratio (annualized, 0 % risk-free) ────────────────────────
    sharpe_ratio = _compute_sharpe(equity_curve)

    # ── win / loss averages and extremes ────────────────────────────────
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
    """Compute annualised Sharpe ratio from the equity curve.

    Uses per-bar percentage returns and annualises by sqrt(8760).
    """
    n = len(equity_curve)
    if n < 2:
        return 0.0

    equities = [pt["equity"] for pt in equity_curve]

    # Per-bar percentage returns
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
# CSV generation
# ---------------------------------------------------------------------------


def generate_trade_csv(trades: list[Trade], filepath: str) -> None:
    """Write a CSV with one row per trade.

    Columns: ``direction,entry_time,exit_time,entry_price,exit_price,
    entry_bar,exit_bar,pnl,exit_reason``.
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "direction", "entry_time", "exit_time", "entry_price",
            "exit_price", "entry_bar", "exit_bar", "pnl", "exit_reason",
        ])
        for t in trades:
            writer.writerow([
                t.direction,
                t.entry_time,
                t.exit_time,
                t.entry_price,
                t.exit_price,
                t.entry_bar,
                t.exit_bar,
                t.pnl,
                t.exit_reason,
            ])


def generate_equity_csv(equity_curve: list[dict], filepath: str) -> None:
    """Write bar-by-bar equity data as CSV.

    Columns: ``bar_index,equity,drawdown,position``.
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bar_index", "equity", "drawdown", "position"])
        for pt in equity_curve:
            writer.writerow([
                pt["bar_index"],
                pt["equity"],
                pt["drawdown"],
                pt["position"],
            ])


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_equity(
    equity_curve: list[dict],
    filepath: str,
    title: str = "Equity Curve",
) -> None:
    """Save a professional equity-curve chart via matplotlib.

    Blue line for equity, red shaded drawdown region below.
    Two y-axes: left for equity, right for drawdown %.
    """
    bar_indices = [pt["bar_index"] for pt in equity_curve]
    equities = [pt["equity"] for pt in equity_curve]
    drawdowns = [pt["drawdown"] * 100.0 for pt in equity_curve]

    fig, ax1 = plt.subplots(figsize=(14, 6))

    # ── left y-axis: equity ────────────────────────────────────────────
    (line,) = ax1.plot(bar_indices, equities, color="#2563eb", linewidth=1.2)
    ax1.set_ylabel("Equity ($)", color="#2563eb", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.grid(True, alpha=0.3)

    # ── right y-axis: drawdown ──────────────────────────────────────────
    ax2 = ax1.twinx()
    ax2.fill_between(
        bar_indices, drawdowns, 0,
        color="#dc2626", alpha=0.25, step="pre",
    )
    ax2.set_ylabel("Drawdown (%)", color="#dc2626", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    # ── labels & layout ─────────────────────────────────────────────────
    ax1.set_title(title, fontsize=13, fontweight="semibold", pad=12)
    ax1.set_xlabel("Bar Index", fontsize=11)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------------


def print_summary(summary: dict[str, Any]) -> str:
    """Format the summary dict for terminal output.

    Returns the formatted string (also prints it to stdout).
    """
    lines: list[str] = []
    lines.append("=" * 50)
    lines.append("  BACKTEST SUMMARY")
    lines.append("=" * 50)
    lines.append("")
    lines.append(f"  Total trades:         {summary['total_trades']}")
    lines.append(f"  Long trades:          {summary['long_trades']}")
    lines.append(f"  Short trades:         {summary['short_trades']}")
    lines.append("")

    wr = summary["win_rate"]
    lines.append(f"  Win rate:             {wr:.2%}")

    tr = summary["total_return_pct"]
    sign = "+" if tr >= 0 else ""
    lines.append(f"  Total return:         {sign}{tr:.2f}%")

    pf = summary["profit_factor"]
    if pf == float("inf"):
        pf_str = "inf"
    else:
        pf_str = f"{pf:.2f}"
    lines.append(f"  Profit factor:        {pf_str}")

    lines.append(f"  Max drawdown:         {summary['max_drawdown_pct']:.2f}%")
    lines.append("")
    lines.append(f"  Avg trade PnL:        ${summary['avg_trade_pnl']:.2f}")
    lines.append(f"  Avg bars held:        {summary['avg_bars_held']:.2f}")
    lines.append(f"  Expectancy:           ${summary['expectancy']:.2f}")
    lines.append(f"  Sharpe ratio:         {summary['sharpe_ratio']:.2f}")
    lines.append("")
    lines.append(f"  Avg win:              ${summary['avg_win']:.2f}")
    lines.append(f"  Avg loss:             ${summary['avg_loss']:.2f}")
    lines.append(f"  Best trade:           ${summary['best_trade']:.2f}")
    lines.append(f"  Worst trade:          ${summary['worst_trade']:.2f}")
    lines.append("")
    lines.append("=" * 50)

    output = "\n".join(lines)
    print(output)
    return output
