#!/usr/bin/env python3
"""
CLI entry point — orchestrates the full EA backtest pipeline.

Pipeline:
  1. Load config YAML
  2. Load CSV data (optionally filtered by date range)
  3. Compute technical indicators (PSAR, ATR short/long, MACD)
  4. Generate trading signals
  5. Run bar-by-bar backtest
  6. Print summary statistics
  7. Save outputs (trades CSV, equity CSV, equity curve PNG)

Usage:
    python src/main.py --data data/XAUUSD_H1_data.csv \\
                       --start 2010-01-01 --end 2010-03-01 \\
                       --output output/
"""

from __future__ import annotations

import argparse
import os
import sys

from src.config import load_config
from src.data_loader import load_csv, filter_dates
from src.indicators import calc_psar, calc_atr, calc_macd
from src.strategy import generate_signals
from src.backtest import run_backtest
from src.reporting import (
    compute_summary,
    print_summary,
    generate_trade_csv,
    generate_equity_csv,
    plot_equity,
)

# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse the CLI argument namespace."""
    parser = argparse.ArgumentParser(
        description=(
            "非对称双驱黄金EA — Asymmetric Dual-Drive Gold EA Backtest\n"
            "Long: PSAR breakout (Buy Stop).  Short: MACD zero-cross (market)."
        ),
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to config YAML (default: config/default.yaml)",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to CSV data file (required)",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Start date YYYY-MM-DD (default: use all data)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="End date YYYY-MM-DD (default: use all data)",
    )
    parser.add_argument(
        "--output",
        default="output/",
        help="Output directory (default: output/)",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the full backtest pipeline.  Returns 0 on success, 1 on error."""
    args = parse_args(argv)

    # ── 1. Load config ────────────────────────────────────────────────────
    print("[main] Loading config ...", file=sys.stderr)
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"[ERROR] Config file not found: {args.config}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[ERROR] Invalid config: {exc}", file=sys.stderr)
        return 1

    # ── 2. Load data ──────────────────────────────────────────────────────
    print(f"[main] Loading data from {args.data} ...", file=sys.stderr)
    try:
        data = load_csv(args.data)
    except FileNotFoundError:
        print(f"[ERROR] Data file not found: {args.data}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Failed to load data: {exc}", file=sys.stderr)
        return 1

    # Apply date filter if either --start or --end was provided
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else "1900-01-01"
        end = args.end if args.end is not None else "2100-01-01"
        print(f"[main] Filtering data [{start} .. {end}] ...", file=sys.stderr)
        data = filter_dates(data, start, end)

    n_rows = len(data["date"])
    print(f"[main] Loaded {n_rows} rows", file=sys.stderr)

    if n_rows == 0:
        print("[ERROR] No data rows after filtering — nothing to backtest",
              file=sys.stderr)
        return 1

    # ── 3. Compute indicators ─────────────────────────────────────────────
    print("[main] Computing indicators ...", file=sys.stderr)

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

    # ── 4. Generate signals ───────────────────────────────────────────────
    print("[main] Generating signals ...", file=sys.stderr)

    signals = generate_signals(
        data["high"],
        data["low"],
        data["close"],
        psar,
        histogram,
        atr_short,
        atr_long,
        config,
    )
    print(f"[main] Generated {len(signals)} signals "
          f"({sum(1 for s in signals if s.type == 'long')} long, "
          f"{sum(1 for s in signals if s.type == 'short')} short)",
          file=sys.stderr)

    # ── 5. Attach ATR to data dict (used by backtest engine) ──────────────
    data["atr_short"] = atr_short

    # ── 6. Run backtest ───────────────────────────────────────────────────
    print("[main] Running backtest ...", file=sys.stderr)

    result = run_backtest(data, signals, config)
    print(f"[main] Backtest complete — {len(result.trades)} trades, "
          f"final balance ${result.final_balance:.2f}",
          file=sys.stderr)

    # ── 7. Print summary ──────────────────────────────────────────────────
    summary = compute_summary(result)
    print_summary(summary)

    # ── 8. Save outputs ───────────────────────────────────────────────────
    os.makedirs(args.output, exist_ok=True)

    trades_path = os.path.join(args.output, "trades.csv")
    generate_trade_csv(result.trades, trades_path)
    print(f"[main] Trades saved to {trades_path}", file=sys.stderr)

    equity_csv_path = os.path.join(args.output, "equity.csv")
    generate_equity_csv(result.equity_curve, equity_csv_path)
    print(f"[main] Equity CSV saved to {equity_csv_path}", file=sys.stderr)

    equity_png_path = os.path.join(args.output, "equity.png")
    plot_equity(result.equity_curve, equity_png_path)
    print(f"[main] Equity chart saved to {equity_png_path}", file=sys.stderr)

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"[main] Backtest complete. {len(result.trades)} trades. "
          f"Final balance: ${result.final_balance:.2f}. "
          f"Output saved to {os.path.abspath(args.output)}/",
          file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
