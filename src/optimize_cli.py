#!/usr/bin/env python3
"""
CLI入口 — EA参数优化器。

支持三种搜索模式：
  1. grid    — 网格搜索（粗粒度遍历Tier1参数）
  2. optuna  — Optuna贝叶斯优化（智能采样参数空间）
  3. both    — 先网格搜索缩小范围，再用Optuna精细搜索（默认）

用法:
    python src/optimize_cli.py --data data/XAUUSD_H1_data.csv \\
                              --algo both \\
                              --trials 500 \\
                              --jobs 4 \\
                              --start 2010-01-01 --end 2022-12-31
"""

from __future__ import annotations

import argparse
import atexit
import os
import subprocess
import sys

from src.config import load_config
from src.data_loader import load_csv, filter_dates
from src.optimizer import (
    create_param_specs,
    run_grid_search,
    run_optuna_study,
    rank_results,
    print_top_results,
    save_optimization_results,
)

# ---------------------------------------------------------------------------
# 参数解析器
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """构建并解析CLI参数命名空间。"""
    parser = argparse.ArgumentParser(
        description="非对称双驱黄金EA 参数优化器",
    )

    # ── 必填 ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--data",
        required=True,
        help="CSV数据文件路径（必填）",
    )

    # ── 优化控制 ──────────────────────────────────────────────────────
    parser.add_argument(
        "--algo",
        choices=["grid", "optuna", "both"],
        default="both",
        help=(
            "搜索算法: grid=网格搜索, optuna=贝叶斯优化, "
            "both=先grid后optuna (默认: both)"
        ),
    )
    parser.add_argument(
        "--fitness",
        choices=["calmar", "sharpe", "composite"],
        default="composite",
        help="适应度函数 (默认: composite, 同时考虑Calmar+Sharpe)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=500,
        help="Optuna试验次数 (默认: 500, 仅--algo optuna/both时有效)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="并行worker数 (默认: 4)",
    )

    # ── 数据范围 ──────────────────────────────────────────────────────
    parser.add_argument(
        "--start",
        default="2010-01-01",
        help="优化起始日期 YYYY-MM-DD (默认: 2010-01-01)",
    )
    parser.add_argument(
        "--end",
        default="2022-12-31",
        help="优化结束日期 YYYY-MM-DD (默认: 2022-12-31)",
    )

    # ── 输出与控制 ────────────────────────────────────────────────────
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="基础配置YAML路径 (默认: config/default.yaml)",
    )
    parser.add_argument(
        "--output",
        default="output_optimize/",
        help="输出目录 (默认: output_optimize/)",
    )
    parser.add_argument(
        "--study-name",
        default="gold_ea_optimize",
        help="Optuna研究名称 (默认: gold_ea_optimize)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不恢复之前的Optuna研究（重新开始）",
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# 处理流程
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """运行完整的参数优化流程。成功返回0，出错返回1。"""
    args = parse_args(argv)

    # ── 0. 防休眠（macOS） ──────────────────────────────────────────────
    _caffeinate: subprocess.Popen | None = None
    if sys.platform == "darwin":
        try:
            _caffeinate = subprocess.Popen(
                ["caffeinate", "-di"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            atexit.register(_caffeinate.terminate)
            print("[优化器] 已启用防休眠，运行期间电脑不会息屏或睡眠", file=sys.stderr)
        except FileNotFoundError:
            pass

    # ── 1. 加载配置 ────────────────────────────────────────────────────
    print("[优化器] 正在加载配置...", file=sys.stderr)
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"[错误] 配置文件未找到: {args.config}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[错误] 配置无效: {exc}", file=sys.stderr)
        return 1

    # ── 2. 加载数据 ────────────────────────────────────────────────────
    print(f"[优化器] 正在从{args.data}加载数据...", file=sys.stderr)
    try:
        data = load_csv(args.data)
    except FileNotFoundError:
        print(f"[错误] 数据文件未找到: {args.data}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[错误] 数据加载失败: {exc}", file=sys.stderr)
        return 1

    # 日期过滤（--start/--end均有默认值，始终执行）
    print(f"[优化器] 正在过滤数据 [{args.start} .. {args.end}] ...",
          file=sys.stderr)
    data = filter_dates(data, args.start, args.end)

    n_rows = len(data["date"])
    print(f"[优化器] 已加载 {n_rows} 行", file=sys.stderr)

    if n_rows == 0:
        print("[错误] 过滤后无数据行 — 无法优化", file=sys.stderr)
        return 1

    # ── 3. 创建参数规格 ──────────────────────────────────────────────
    specs = create_param_specs()
    print(f"[优化器] 已创建 {len(specs)} 个参数规格", file=sys.stderr)

    # ── 4. 准备输出目录 ──────────────────────────────────────────────
    os.makedirs(args.output, exist_ok=True)

    # ── 5. 处理 --no-resume ──────────────────────────────────────────
    db_path = os.path.join(args.output, "optimize.db")
    if args.no_resume and os.path.exists(db_path):
        os.remove(db_path)
        print("[优化器] 已删除旧study数据库（--no-resume）", file=sys.stderr)

    storage = f"sqlite:///{db_path}"

    # ── 6. 运行优化 ──────────────────────────────────────────────────
    all_results: list[dict] = []

    if args.algo in ("grid", "both"):
        print(f"\n[优化器] 阶段1: Tier1网格搜索 ({args.jobs} 进程)...",
              file=sys.stderr)
        checkpoint_path = os.path.join(args.output, "grid_checkpoint.csv")
        try:
            grid_results = run_grid_search(
                specs, config, data,
                tier=1,
                n_jobs=args.jobs,
                fitness_fn=args.fitness,
                verbose=True,
                checkpoint_path=checkpoint_path,
            )
        except KeyboardInterrupt:
            print(
                f"\n[优化器] 网格搜索被用户中断。"
                f"断点已保存至 {os.path.abspath(checkpoint_path)}，"
                f"重新运行可自动恢复。",
                file=sys.stderr,
            )
            return 1

        all_results.extend(grid_results)

        if grid_results:
            ranked = rank_results(grid_results, top_n=20)
            print("\n[网格搜索] Top 10:", file=sys.stderr)
            print_top_results(ranked, top_n=10)
            save_optimization_results(
                ranked,
                os.path.join(args.output, "grid_top20.csv"),
            )
            print(
                f"[网格搜索] 结果已保存至 "
                f"{os.path.join(args.output, 'grid_top20.csv')}",
                file=sys.stderr,
            )

    if args.algo in ("optuna", "both"):
        print(
            f"\n[优化器] 阶段2: Optuna贝叶斯优化 "
            f"({args.trials} 次试验, {args.jobs} 进程)...",
            file=sys.stderr,
        )
        try:
            optuna_results = run_optuna_study(
                specs, config, data,
                n_trials=args.trials,
                n_jobs=args.jobs,
                fitness_fn=args.fitness,
                study_name=args.study_name,
                storage=storage,
                verbose=True,
            )
        except KeyboardInterrupt:
            print("\n[优化器] Optuna优化被用户中断", file=sys.stderr)
            return 1

        all_results.extend(optuna_results)

        if optuna_results:
            ranked = rank_results(optuna_results, top_n=20)
            print("\n[Optuna] Top 10:", file=sys.stderr)
            print_top_results(ranked, top_n=10)
            save_optimization_results(
                ranked,
                os.path.join(args.output, "optuna_top20.csv"),
            )
            print(
                f"[Optuna] 结果已保存至 "
                f"{os.path.join(args.output, 'optuna_top20.csv')}",
                file=sys.stderr,
            )

    # ── 7. 最终汇总 ──────────────────────────────────────────────────
    if all_results:
        final_ranked = rank_results(all_results, top_n=10)
        print("\n" + "=" * 60, file=sys.stderr)
        print("  优化完成 — 历史最佳参数", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        print_top_results(final_ranked, top_n=5)
        save_optimization_results(
            final_ranked,
            os.path.join(args.output, "best_overall.csv"),
        )
        print(
            f"[优化器] 最佳参数已保存至 "
            f"{os.path.join(args.output, 'best_overall.csv')}",
            file=sys.stderr,
        )

    print(
        f"\n[优化器] 所有结果已保存至 {os.path.abspath(args.output)}/",
        file=sys.stderr,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
