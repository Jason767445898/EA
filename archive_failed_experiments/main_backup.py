#!/usr/bin/env python3
"""
CLI入口 — 编排完整的EA回测流程。

流程:
  1. 加载配置YAML
  2. 加载CSV数据（可选按日期范围过滤）
  3. 计算技术指标（PSAR、ATR短/长、MACD）
  4. 生成交易信号
  5. 运行逐K线回测
  6. 打印汇总统计
  7. 保存输出（交易CSV、权益CSV、权益曲线PNG）

用法:
    python src/main.py --data data/XAUUSD_H1_data.csv \\
                       --start 2010-01-01 --end 2010-03-01 \\
                       --output output/
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

from src.config import load_config
from src.data_loader import load_csv, filter_dates
from src.indicators import calc_psar, calc_atr, calc_ema, calc_macd, calc_adx
from src.strategy import generate_signals, generate_signals_trend
from src.backtest import run_backtest
from src.reporting import (
    compute_summary,
    print_summary,
    generate_trade_csv,
    generate_equity_csv,
    plot_equity,
    generate_report_file,
)

# ---------------------------------------------------------------------------
# 参数解析器
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """构建并解析CLI参数命名空间。"""
    parser = argparse.ArgumentParser(
        description=(
            "非对称双驱黄金EA — Asymmetric Dual-Drive Gold EA Backtest\n"
            "Long: PSAR breakout (Buy Stop).  Short: MACD zero-cross (market)."
        ),
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="配置YAML文件路径（默认: config/default.yaml）",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="CSV数据文件路径（必填）",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="起始日期 YYYY-MM-DD（默认: 使用全部数据）",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="结束日期 YYYY-MM-DD（默认: 使用全部数据）",
    )
    parser.add_argument(
        "--output",
        default="output/",
        help="输出目录（默认: output/）",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# 处理流程
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """运行完整的回测流程。成功返回0，出错返回1。"""
    args = parse_args(argv)

    # ── 1. 加载配置 ────────────────────────────────────────────────────
    print("[主程序] 正在加载配置...", file=sys.stderr)
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"[错误] 配置文件未找到: {args.config}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[错误] 配置无效: {exc}", file=sys.stderr)
        return 1

    # ── 2. 加载数据 ──────────────────────────────────────────────────────
    print(f"[主程序] 正在从{args.data}加载数据...", file=sys.stderr)
    try:
        data = load_csv(args.data)
    except FileNotFoundError:
        print(f"[错误] 数据文件未找到: {args.data}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[错误] 数据加载失败: {exc}", file=sys.stderr)
        return 1

    # 如果提供了--start或--end，则应用日期过滤
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else "1900-01-01"
        end = args.end if args.end is not None else "2100-01-01"
        print(f"[主程序] 正在过滤数据 [{start} .. {end}] ...", file=sys.stderr)
        data = filter_dates(data, start, end)

    n_rows = len(data["date"])
    print(f"[主程序] 已加载 {n_rows} 行", file=sys.stderr)

    if n_rows == 0:
        print("[错误] 过滤后无数据行 — 无法回测",
              file=sys.stderr)
        return 1

    # ── 3. 计算指标 ─────────────────────────────────────────────────────
    print("[主程序] 正在计算指标...", file=sys.stderr)

    psar = calc_psar(
        data["high"],
        data["low"],
        config["psar"]["step"],
        config["psar"]["maximum"],
    )

    atr_short = calc_atr(
        data["high"],
        data["low"],
        data["close"],
        config["atr"]["short_period"],
    )

    atr_long = calc_atr(
        data["high"],
        data["low"],
        data["close"],
        config["atr"]["long_period"],
    )

    macd_line, signal_line, histogram = calc_macd(
        data["close"],
        config["macd"]["fast"],
        config["macd"]["slow"],
        config["macd"]["signal"],
    )

    # ── 3b. 计算ADX（状态过滤 + 行情判定共用） ────────────────────
    state_cfg = config.get("state_filter", {})
    regime_cfg = config.get("regime", {})
    need_adx = (
        state_cfg.get("adx_threshold", 0) > 0
        or regime_cfg.get("enabled", False)
    )
    if need_adx:
        adx = calc_adx(
            data["high"],
            data["low"],
            data["close"],
            state_cfg.get("adx_period", 14),
        )
    else:
        adx = None

    # ── 4. 生成信号 ───────────────────────────────────────────────
    print("[主程序] 正在生成信号...", file=sys.stderr)

    if regime_cfg.get("enabled", False):
        from src.regime import detect_regime
        ema_trend_fast = calc_ema(
            data["close"], config["regime"]["ema_fast"]
        )
        ema_trend_slow = calc_ema(
            data["close"], config["regime"]["ema_slow"]
        )
        signals = generate_signals_trend(
            data["high"],
            data["low"],
            data["close"],
            psar,
            ema_trend_fast,
            ema_trend_slow,
            adx,
            config,
        )
    else:
        signals = generate_signals(
            data["high"],
            data["low"],
            data["close"],
            psar,
            histogram,
            atr_short,
            atr_long,
            config,
            adx=adx,
        )
    print(f"[主程序] 已生成 {len(signals)} 个信号 "
          f"({sum(1 for s in signals if s.type == 'long')} 多头, "
          f"{sum(1 for s in signals if s.type == 'short')} 空头)",
          file=sys.stderr)

    # ── 5. 将ATR附加到数据字典（供回测引擎使用） ──────────────
    data["atr_short"] = atr_short

    # ── 6. 运行回测 ───────────────────────────────────────────────────
    print("[主程序] 正在运行回测...", file=sys.stderr)

    result = run_backtest(data, signals, config)
    print(f"[主程序] 回测完成 — {len(result.trades)} 笔交易, "
          f"最终余额 ${result.final_balance:.2f}",
          file=sys.stderr)

    # ── 7. 打印汇总 ──────────────────────────────────────────────────
    summary = compute_summary(result)
    print_summary(summary)

    # ── 8. 保存输出 ───────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = os.path.join(args.output, ts)
    os.makedirs(run_dir, exist_ok=True)

    trades_path = os.path.join(run_dir, "trades.csv")
    generate_trade_csv(result.trades, trades_path)
    print(f"[主程序] 交易记录已保存至 {trades_path}", file=sys.stderr)

    equity_csv_path = os.path.join(run_dir, "equity.csv")
    generate_equity_csv(result.equity_curve, equity_csv_path)
    print(f"[主程序] 权益CSV已保存至 {equity_csv_path}", file=sys.stderr)

    equity_png_path = os.path.join(run_dir, "equity.png")
    plot_equity(result.equity_curve, equity_png_path)
    print(f"[主程序] 权益图表已保存至 {equity_png_path}", file=sys.stderr)

    report_path = os.path.join(run_dir, "report.txt")
    generate_report_file(summary, report_path)
    print(f"[主程序] 回测报告已保存至 {report_path}", file=sys.stderr)

    # ── 完成 ──────────────────────────────────────────────────────────────
    print(f"[主程序] 回测完成。{len(result.trades)} 笔交易。"
          f"最终余额: ${result.final_balance:.2f}. "
          f"输出已保存至 {os.path.abspath(run_dir)}/",
          file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
