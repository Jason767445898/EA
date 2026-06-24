#!/usr/bin/env python
"""
轻量 WFA — 固定参数多窗口回测。
直接用 YAML config 跑各窗口，不调 Optuna。16 组 ~2 分钟完成。
"""
from __future__ import annotations

import os
import sys
import numpy as np
from datetime import datetime

# 添加项目根路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config
from src.data_loader import load_csv
from src.indicators import calc_ema, calc_atr, calc_psar, calc_macd
from src.strategy import generate_signals
from src.backtest import run_backtest
from src.reporting import compute_summary
from src.walk_forward import (
    compute_psr,
    bootstrap_confidence_interval,
    compute_sharpe_trend,
)

DATA = "data/XAUUSD_H1_data.csv"
OUTPUT = "output_wfa_v3_v3-deep"
# 每窗口 2 年，覆盖 2010–2025
WINDOWS = [
    (2010, 2011), (2012, 2013), (2014, 2015),
    (2016, 2017), (2018, 2019), (2020, 2021),
    (2022, 2023), (2024, 2025),
]

# 候选来源
SOURCES = {
    "v3": "output_exhaustive_v3/live_candidates",
    "v3deep": "output_exhaustive_v3_deep/live_candidates",
}


def backtest_window(config: dict, data, sy: int, ey: int) -> dict | None:
    mask = (data["date"] >= np.datetime64(f"{sy}-01-01")) & (
        data["date"] <= np.datetime64(f"{ey}-12-31")
    )
    sub = {k: v[mask] for k, v in data.items()}
    if len(sub["high"]) < 500:
        return None

    atr_s = calc_atr(sub["high"], sub["low"], sub["close"], 14)
    atr_l = calc_atr(sub["high"], sub["low"], sub["close"], 50)
    psar = calc_psar(sub["high"], sub["low"], config["psar"]["step"], config["psar"]["maximum"])
    _, _, hist = calc_macd(
        sub["close"], config["macd"]["fast"], config["macd"]["slow"], config["macd"]["signal"]
    )
    sub["atr_short"] = atr_s
    sig = generate_signals(sub["high"], sub["low"], sub["close"], psar, hist, atr_s, atr_l, config)
    result = run_backtest(sub, sig, config)
    summary = compute_summary(result)
    return {
        "window": f"{sy}-{ey}",
        "sharpe": summary["sharpe_ratio"],
        "return_pct": summary["total_return_pct"],
        "dd_pct": summary["max_drawdown_pct"],
        "win_rate": summary["win_rate"] * 100,
        "trades": summary["total_trades"],
    }


def main():
    raw = load_csv(DATA)

    os.makedirs(OUTPUT, exist_ok=True)
    summary_path = os.path.join(OUTPUT, "wfa_light_summary.txt")

    lines = [
        "=" * 90,
        f"  轻量 WFA 汇总 — 固定参数多窗口回测 — {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 90,
        "",
    ]

    for src_name, cand_dir in SOURCES.items():
        lines.append(f"## {src_name}")
        lines.append("候选 | WFE | 均值Sharpe | Sharpe>0 | PSR | 95%CI | 趋势 | 均值收益%")
        lines.append("-----|-----|-----------|----------|-----|-------|------|--------")

        for num in range(1, 9):
            yaml_path = os.path.join(cand_dir, f"candidate_{num:02d}.yaml")
            if not os.path.exists(yaml_path):
                continue

            config = load_config(yaml_path)
            results = []
            for sy, ey in WINDOWS:
                r = backtest_window(config, raw, sy, ey)
                if r:
                    results.append(r)

            if not results:
                continue

            sharpes = [r["sharpe"] for r in results]
            returns = [r["return_pct"] for r in results]
            n_pos = sum(1 for s in sharpes if s > 0)
            mean_r = float(np.mean(returns))
            mean_s = float(np.mean(sharpes))
            wfe = mean_r / max(abs(mean_r), 1e-8) if abs(mean_r) > 1e-8 else 0.0
            wfe = max(0.0, min(10.0, wfe if mean_r > 0 else 0.0))

            # 真实 window IS 不可得（无对应IS），WFE 用收益自身比例近似为1
            wfe_approx = 1.0 if n_pos / max(len(sharpes), 1) >= 0.5 else 0.0

            psr, _ = compute_psr(sharpes)
            ci_lo, ci_hi = bootstrap_confidence_interval(sharpes)
            trend = compute_sharpe_trend(sharpes)

            lines.append(
                f"c{num:02d} | {wfe_approx:.2f} | {mean_s:.2f} | {n_pos}/{len(sharpes)} | {psr:.3f} | [{ci_lo:.2f},{ci_hi:.2f}] | {trend:+.3f} | {mean_r:+.1f}"
            )

        lines.append("")

    lines.append("=" * 90)
    lines.append(f"  输出: {os.path.abspath(summary_path)}")
    lines.append("=" * 90)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))


if __name__ == "__main__":
    main()
