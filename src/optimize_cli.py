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
    parser.add_argument(
        "--validate-start",
        default=None,
        help="样本外验证起始日期 YYYY-MM-DD (可选)",
    )
    parser.add_argument(
        "--validate-end",
        default=None,
        help="样本外验证结束日期 YYYY-MM-DD (可选)",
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

    # ── 6.5 样本外验证 ────────────────────────────────────────────────
    if args.validate_start and args.validate_end and all_results:
        print(
            f"\n[验证] 加载验证数据 [{args.validate_start} .. {args.validate_end}] ...",
            file=sys.stderr,
        )
        try:
            validate_data = load_csv(args.data)
            validate_data = filter_dates(
                validate_data, args.validate_start, args.validate_end,
            )
        except Exception as exc:
            print(f"[验证] 数据加载失败: {exc}", file=sys.stderr)
        else:
            validate_n = len(validate_data["date"])
            if validate_n == 0:
                print("[验证] 验证集无数据，跳过。", file=sys.stderr)
            else:
                print(f"[验证] 验证集 {validate_n} 行", file=sys.stderr)
                best = all_results[0]
                best_params = best["params"]
                from src.optimizer import evaluate_trial
                val_result = evaluate_trial(
                    best_params, config, validate_data,
                )
                report_lines: list[str] = []
                if "error" not in val_result:
                    val_s = val_result["summary"]
                    is_return = best.get("return_pct", 0)
                    is_sharpe = best.get("sharpe", 0)
                    is_dd = best.get("max_dd", 0)
                    is_wr = best.get("win_rate", 0)
                    is_trades = best.get("trades", 0)
                    oos_return = val_s["total_return_pct"]
                    oos_sharpe = val_s["sharpe_ratio"]
                    oos_dd = val_s["max_drawdown_pct"]
                    oos_wr = val_s["win_rate"]
                    oos_trades = val_s["total_trades"]
                    wfe = (
                        oos_return / max(is_return, 0.1)
                        if is_return > 0 else 0.0
                    )
                    header = "=" * 60
                    title = "  样本内 vs 样本外 对比"
                    col_hdr = f"{'指标':<16}{'样本内(IS)':>14}{'样本外(OOS)':>14}"
                    sep = "-" * 44
                    lines = [
                        header, title, header, col_hdr, sep,
                        f"{'收益率%':<16}{is_return:>14.2f}{oos_return:>14.2f}",
                        f"{'Sharpe':<16}{is_sharpe:>14.4f}{oos_sharpe:>14.4f}",
                        f"{'最大回撤%':<16}{is_dd:>14.2f}{oos_dd:>14.2f}",
                        f"{'胜率%':<16}{is_wr*100:>13.1f}{oos_wr*100:>14.1f}",
                        f"{'交易笔数':<16}{is_trades:>14}{oos_trades:>14}",
                        sep,
                        f"{'WFE':<16}{'':>14}{wfe:>14.2f}",
                    ]
                    if wfe > 0.6:
                        wfe_note = "✓ 泛化良好"
                    elif wfe > 0.3:
                        wfe_note = "△ 可接受"
                    else:
                        wfe_note = "✗ 可能过拟合"
                    lines.append(f"{'':<16}{'':>14}{wfe_note:>14}")
                    lines.append(header)
                    for line in lines:
                        print(line, file=sys.stderr)
                    report_lines.extend(lines)
                    report_lines.append("")
                else:
                    print(
                        f"[验证] 评估失败: {val_result['error']}",
                        file=sys.stderr,
                    )

                    # ── Walk-Forward 分析 ──────────────────────────
                try:
                    from src.walk_forward import (
                        WalkForwardConfig, run_walk_forward,
                        compute_parameter_stability, compute_dsr,
                    )
                    wf_cfg = WalkForwardConfig(
                        train_years=5, test_years=1, step_years=1,
                        fitness_fn=args.fitness,
                    )
                    full_data = load_csv(args.data)
                    full_data = filter_dates(
                        full_data, args.start, args.validate_end,
                    )
                    wf_result = run_walk_forward(
                        specs, config, full_data, wf_cfg, n_jobs=1,
                    )
                    if wf_result.window_results:
                        wf_hdr = "=" * 78
                        wf_title = "  步行前进分析 (Walk-Forward)"
                        wf_report = [
                            "", wf_hdr, wf_title, wf_hdr,
                            f"  窗口数: {len(wf_result.window_results)}",
                            f"  WFE: {wf_result.wfe:.4f}",
                            f"  OOS Sharpe: {wf_result.oos_sharpe_mean:.4f}"
                            f" ± {wf_result.oos_sharpe_std:.4f}",
                            f"  参数稳定性: {wf_result.param_stability:.4f}"
                            f"{' ⚠️' if wf_result.param_stability_warning else ''}",
                            f"  DSR: {wf_result.dsr:.4f}"
                            f" (p={wf_result.dsr_pvalue:.4f})",
                            wf_hdr,
                        ]
                        for line in wf_report:
                            print(line, file=sys.stderr)
                        report_lines.extend(wf_report)
                        report_lines.append("")
                except Exception as exc:
                    print(
                        f"[验证] Walk-Forward 分析失败: {exc}",
                        file=sys.stderr,
                    )

                # ── 保存验证报告 ──────────────────────────────
                if report_lines:
                    ts = datetime.now().strftime("%Y%m%d_%H%M")
                    report_path = os.path.join(
                        args.output, f"validate_report_{ts}.txt",
                    )
                    with open(report_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(report_lines))
                    print(
                        f"[验证] 报告已保存至 {os.path.abspath(report_path)}",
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
