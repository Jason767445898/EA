"""原始XAUUSD H1数据可视化工具。

读取分号分隔的OHLCV CSV，生成行情概览图和数据摘要。
该模块只用于探索性分析，不参与策略信号和回测核心路径。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.reporting import plt


REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")
HOURS_PER_YEAR = 24 * 365


def load_ohlcv_csv(filepath: str) -> pd.DataFrame:
    """加载OHLCV CSV并返回标准化列名的DataFrame。"""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    df = pd.read_csv(filepath, sep=";")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(missing)}")

    parsed = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], format="%Y.%m.%d %H:%M"),
        "open": pd.to_numeric(df["Open"], errors="raise"),
        "high": pd.to_numeric(df["High"], errors="raise"),
        "low": pd.to_numeric(df["Low"], errors="raise"),
        "close": pd.to_numeric(df["Close"], errors="raise"),
        "volume": pd.to_numeric(df["Volume"], errors="raise"),
    })
    parsed = parsed.sort_values("date", kind="stable").reset_index(drop=True)
    return parsed


def filter_frame_dates(
    df: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """按日期闭区间过滤DataFrame。"""
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= df["date"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    return df.loc[mask].reset_index(drop=True)


def compute_data_summary(df: pd.DataFrame) -> dict[str, Any]:
    """计算原始行情数据摘要指标。"""
    if df.empty:
        raise ValueError("Cannot summarize empty data")

    close = df["close"]
    returns = close.pct_change().dropna()
    equity_like = close / close.iloc[0]
    drawdown = equity_like / equity_like.cummax() - 1.0
    total_return = close.iloc[-1] / close.iloc[0] - 1.0

    if len(returns) >= 2:
        annualized_vol = returns.std(ddof=1) * math.sqrt(HOURS_PER_YEAR)
    else:
        annualized_vol = 0.0

    return {
        "rows": int(len(df)),
        "start": df["date"].iloc[0].isoformat(),
        "end": df["date"].iloc[-1].isoformat(),
        "first_close": float(close.iloc[0]),
        "last_close": float(close.iloc[-1]),
        "max_high": float(df["high"].max()),
        "min_low": float(df["low"].min()),
        "total_return_pct": float(total_return * 100.0),
        "max_drawdown_pct": float(abs(drawdown.min()) * 100.0),
        "annualized_vol_pct": float(annualized_vol * 100.0),
        "avg_hourly_range": float((df["high"] - df["low"]).mean()),
        "avg_volume": float(df["volume"].mean()),
    }


def write_summary_markdown(summary: dict[str, Any], filepath: str) -> None:
    """写入Markdown格式的数据摘要。"""
    lines = [
        "# XAUUSD H1 数据摘要",
        "",
        f"- 行数: {summary['rows']:,}",
        f"- 起始时间: {summary['start']}",
        f"- 结束时间: {summary['end']}",
        f"- 首根收盘价: {summary['first_close']:.2f}",
        f"- 末根收盘价: {summary['last_close']:.2f}",
        f"- 最高价: {summary['max_high']:.2f}",
        f"- 最低价: {summary['min_low']:.2f}",
        f"- 区间涨跌幅: {summary['total_return_pct']:.2f}%",
        f"- 收盘价最大回撤: {summary['max_drawdown_pct']:.2f}%",
        f"- 年化波动率: {summary['annualized_vol_pct']:.2f}%",
        f"- 平均每小时振幅: {summary['avg_hourly_range']:.2f}",
        f"- 平均Volume: {summary['avg_volume']:.2f}",
        "",
    ]
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """按固定步长下采样，避免超长H1序列绘图过慢。"""
    if len(df) <= max_points:
        return df
    step = math.ceil(len(df) / max_points)
    return df.iloc[::step].reset_index(drop=True)


def _monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """计算按年/月排列的月度收盘收益率矩阵。"""
    monthly_close = (
        df.set_index("date")["close"]
        .resample("ME")
        .last()
        .dropna()
    )
    monthly_return = monthly_close.pct_change().dropna() * 100.0
    matrix = monthly_return.to_frame("return")
    matrix["year"] = matrix.index.year
    matrix["month"] = matrix.index.month
    return matrix.pivot(index="year", columns="month", values="return")


def plot_market_overview(
    df: pd.DataFrame,
    filepath: str,
    *,
    close_window: int = 200,
    range_window: int = 120,
    max_points: int = 20000,
    title: str = "XAUUSD H1 数据可视化",
) -> None:
    """保存包含价格、振幅、成交量、收益分布和月度收益的概览图。"""
    if df.empty:
        raise ValueError("Cannot plot empty data")
    if close_window <= 0 or range_window <= 0 or max_points <= 0:
        raise ValueError("Window sizes and max_points must be positive")

    plot_df = _downsample(df, max_points).copy()
    full = df.copy()
    full["range"] = full["high"] - full["low"]
    full["return_pct"] = full["close"].pct_change() * 100.0
    full["close_ma"] = full["close"].rolling(close_window, min_periods=1).mean()
    full["range_ma"] = full["range"].rolling(range_window, min_periods=1).mean()
    full["volume_ma"] = full["volume"].rolling(range_window, min_periods=1).mean()

    plot_df = plot_df.merge(
        full[["date", "close_ma", "range", "range_ma", "volume_ma"]],
        on="date",
        how="left",
    )

    fig = plt.figure(figsize=(16, 14))
    grid = fig.add_gridspec(5, 1, height_ratios=[2.2, 1.1, 1.1, 1.15, 1.55])
    ax_price = fig.add_subplot(grid[0])
    ax_range = fig.add_subplot(grid[1], sharex=ax_price)
    ax_volume = fig.add_subplot(grid[2], sharex=ax_price)
    ax_hist = fig.add_subplot(grid[3])
    ax_heat = fig.add_subplot(grid[4])

    ax_price.plot(plot_df["date"], plot_df["close"], color="#1f77b4", linewidth=0.8, label="Close")
    ax_price.plot(
        plot_df["date"],
        plot_df["close_ma"],
        color="#d62728",
        linewidth=1.0,
        label=f"MA {close_window}",
    )
    ax_price.set_title(title, fontsize=14, fontweight="semibold", pad=12)
    ax_price.set_ylabel("价格")
    ax_price.grid(True, alpha=0.25)
    ax_price.legend(loc="upper left")

    ax_range.plot(plot_df["date"], plot_df["range"], color="#ff7f0e", linewidth=0.55, alpha=0.55)
    ax_range.plot(plot_df["date"], plot_df["range_ma"], color="#111827", linewidth=1.0)
    ax_range.set_ylabel("H-L振幅")
    ax_range.grid(True, alpha=0.25)

    ax_volume.plot(plot_df["date"], plot_df["volume"], color="#2ca02c", linewidth=0.55, alpha=0.45)
    ax_volume.plot(plot_df["date"], plot_df["volume_ma"], color="#0f5132", linewidth=1.0)
    ax_volume.set_ylabel("Volume")
    ax_volume.grid(True, alpha=0.25)

    returns = full["return_pct"].dropna()
    if not returns.empty:
        lower, upper = np.percentile(returns, [1, 99])
        clipped = returns[(returns >= lower) & (returns <= upper)]
        ax_hist.hist(clipped, bins=90, color="#4b5563", alpha=0.85)
    ax_hist.axvline(0, color="#d62728", linewidth=1.0)
    ax_hist.set_title("每小时收益率分布（裁剪1%尾部）", fontsize=11)
    ax_hist.set_xlabel("收益率 (%)")
    ax_hist.set_ylabel("频数")
    ax_hist.grid(True, alpha=0.2)

    monthly = _monthly_returns(full)
    if not monthly.empty:
        heat_data = monthly.reindex(columns=range(1, 13)).to_numpy(dtype=float)
        vmax = np.nanpercentile(np.abs(heat_data), 95)
        vmax = 1.0 if not np.isfinite(vmax) or vmax == 0 else vmax
        image = ax_heat.imshow(
            heat_data,
            aspect="auto",
            cmap="RdYlGn",
            vmin=-vmax,
            vmax=vmax,
        )
        ax_heat.set_yticks(np.arange(len(monthly.index)))
        ax_heat.set_yticklabels(monthly.index.astype(str))
        ax_heat.set_xticks(np.arange(12))
        ax_heat.set_xticklabels([str(i) for i in range(1, 13)])
        ax_heat.set_title("月度收盘收益率热力图 (%)", fontsize=11)
        ax_heat.set_xlabel("月份")
        ax_heat.set_ylabel("年份")
        fig.colorbar(image, ax=ax_heat, fraction=0.025, pad=0.015)
    else:
        ax_heat.text(0.5, 0.5, "月度数据不足", ha="center", va="center")
        ax_heat.set_axis_off()

    for ax in (ax_price, ax_range, ax_volume):
        ax.tick_params(axis="x", labelrotation=25)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="XAUUSD H1原始数据可视化")
    parser.add_argument(
        "--data",
        default="data/XAUUSD_H1_data_from_kaggle_2004_2026.csv",
        help="CSV数据文件路径",
    )
    parser.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--output", default="output_data_visualization", help="输出目录")
    parser.add_argument("--close-window", type=int, default=200, help="收盘均线窗口")
    parser.add_argument("--range-window", type=int, default=120, help="振幅/Volume均线窗口")
    parser.add_argument("--max-points", type=int, default=20000, help="绘图最大点数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """运行数据可视化CLI。"""
    args = parse_args(argv)
    try:
        df = load_ohlcv_csv(args.data)
        df = filter_frame_dates(df, args.start, args.end)
        if df.empty:
            print("[错误] 过滤后无数据行", file=sys.stderr)
            return 1

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(args.output, f"data_viz_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)

        summary = compute_data_summary(df)
        chart_path = os.path.join(output_dir, "market_overview.png")
        summary_path = os.path.join(output_dir, "summary.md")

        plot_market_overview(
            df,
            chart_path,
            close_window=args.close_window,
            range_window=args.range_window,
            max_points=args.max_points,
        )
        write_summary_markdown(summary, summary_path)

        print(f"[数据可视化] 图表已保存至 {chart_path}")
        print(f"[数据可视化] 摘要已保存至 {summary_path}")
        return 0
    except Exception as exc:
        print(f"[错误] 数据可视化失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
