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
from datetime import datetime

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
        choices=["calmar", "sharpe", "composite", "oos_sharpe", "oos_composite"],
        default="composite",
        help="适应度函数 (默认: composite, 同时考虑Calmar+Sharpe)",
    )
    parser.add_argument(
        "--tiers",
        default="1,2,3",
        help="优化参数层级: 1,2,3 逗号分隔 (默认: 1,2,3 全部)",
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
    parser.add_argument(
        "--wf-window-trials",
        type=int,
        default=80,
        help="Walk-Forward每个训练窗口采样优化的参数组合数 (默认: 80)",
    )
    parser.add_argument(
        "--wf-mode",
        choices=["auto", "always", "skip"],
        default="auto",
        help=(
            "Walk-Forward运行模式: auto=OOS门控通过才运行, "
            "always=只要有验证集就运行, skip=跳过 (默认: auto)"
        ),
    )
    parser.add_argument(
        "--skip-walk-forward",
        action="store_true",
        help="兼容旧参数: 等同于 --wf-mode skip",
    )
    parser.add_argument(
        "--wf-min-oos-sharpe",
        type=float,
        default=0.0,
        help="自动WFA门控: 最低OOS Sharpe (默认: 0.0)",
    )
    parser.add_argument(
        "--wf-min-oos-return",
        type=float,
        default=0.0,
        help="自动WFA门控: 最低OOS收益率%% (默认: 0.0)",
    )
    parser.add_argument(
        "--wf-min-oos-pf",
        type=float,
        default=1.05,
        help="自动WFA门控: 最低OOS Profit Factor (默认: 1.05)",
    )
    parser.add_argument(
        "--wf-max-oos-dd",
        type=float,
        default=35.0,
        help="自动WFA门控: 最高OOS最大回撤%% (默认: 35.0)",
    )
    parser.add_argument(
        "--wf-min-oos-trades",
        type=int,
        default=100,
        help="自动WFA门控: 最低OOS交易笔数 (默认: 100)",
    )

    return parser.parse_args(argv)


def _check_oos_gate(best_live: dict, args: argparse.Namespace) -> tuple[bool, list[str]]:
    """检查最佳OOS候选是否达到自动WFA门槛。"""
    checks = [
        (
            best_live.get("oos_sharpe", 0.0) >= args.wf_min_oos_sharpe,
            f"OOS Sharpe {best_live.get('oos_sharpe', 0.0):.4f} >= "
            f"{args.wf_min_oos_sharpe:.4f}",
        ),
        (
            best_live.get("oos_return", 0.0) > args.wf_min_oos_return,
            f"OOS收益 {best_live.get('oos_return', 0.0):.2f}% > "
            f"{args.wf_min_oos_return:.2f}%",
        ),
        (
            best_live.get("oos_pf", 0.0) >= args.wf_min_oos_pf,
            f"OOS PF {best_live.get('oos_pf', 0.0):.4f} >= "
            f"{args.wf_min_oos_pf:.4f}",
        ),
        (
            best_live.get("oos_dd", 0.0) <= args.wf_max_oos_dd,
            f"OOS回撤 {best_live.get('oos_dd', 0.0):.2f}% <= "
            f"{args.wf_max_oos_dd:.2f}%",
        ),
        (
            best_live.get("oos_trades", 0) >= args.wf_min_oos_trades,
            f"OOS交易 {best_live.get('oos_trades', 0)} >= "
            f"{args.wf_min_oos_trades}",
        ),
    ]

    reasons = [
        ("通过: " if passed else "未通过: ") + text
        for passed, text in checks
    ]
    return all(passed for passed, _ in checks), reasons


# ---------------------------------------------------------------------------
# 处理流程
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """运行完整的参数优化流程。成功返回0，出错返回1。"""
    args = parse_args(argv)
    if args.skip_walk_forward:
        args.wf_mode = "skip"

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

    # ── 0.5 参数校验 ───────────────────────────────────────────────────
    tiers_set: set[int] = set()
    for t in args.tiers.split(","):
        t = t.strip()
        if t not in ("1", "2", "3"):
            print(f"[错误] --tiers 仅接受 1,2,3 逗号分隔，收到: {args.tiers}", file=sys.stderr)
            return 1
        tiers_set.add(int(t))

    if args.fitness in ("oos_sharpe", "oos_composite"):
        if not args.validate_start or not args.validate_end:
            print(
                f"[错误] --fitness {args.fitness} 需要同时指定"
                f" --validate-start 和 --validate-end",
                file=sys.stderr,
            )
            return 1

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
    specs = create_param_specs(tiers=tiers_set)
    print(f"[优化器] 已创建 {len(specs)} 个参数规格"
          f" (层级: {sorted(tiers_set)})", file=sys.stderr)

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
        validate_data_optuna = None
        if args.fitness in ("oos_sharpe", "oos_composite"):
            validate_data_optuna = load_csv(args.data)
            validate_data_optuna = filter_dates(
                validate_data_optuna, args.validate_start, args.validate_end,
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
                validate_data=validate_data_optuna,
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
                from src.optimizer import evaluate_trial
                ranked_candidates = rank_results(all_results, top_n=20)
                top_n = min(10, len(ranked_candidates))

                # ── 评估Top N参数在OOS上的表现 ──────────
                oos_evaluations: list[dict] = []
                for i in range(top_n):
                    cand = ranked_candidates[i]
                    cand_params = cand["params"]
                    val_result = evaluate_trial(cand_params, config, validate_data)
                    if "error" not in val_result:
                        val_s = val_result["summary"]
                        oos_evaluations.append({
                            "rank": i + 1,
                            "is_fitness": cand.get("fitness", 0),
                            "is_return": cand.get("return_pct", 0),
                            "oos_sharpe": val_s["sharpe_ratio"],
                            "oos_return": val_s["total_return_pct"],
                            "oos_dd": val_s["max_drawdown_pct"],
                            "oos_trades": val_s["total_trades"],
                            "oos_wr": val_s["win_rate"],
                            "oos_pf": val_s["profit_factor"],
                            "params": cand_params,
                        })
                    else:
                        oos_evaluations.append({
                            "rank": i + 1,
                            "is_fitness": cand.get("fitness", 0),
                            "error": val_result["error"],
                            "params": cand_params,
                        })

                # ── 按OOS Sharpe排序 ───────────────────
                valid_evals = [e for e in oos_evaluations if "error" not in e]
                valid_evals.sort(key=lambda e: e["oos_sharpe"], reverse=True)
                wf_should_run = args.wf_mode == "always"
                wf_gate_reasons: list[str] = []

                # ── 实盘推荐表 ──────────────────────────
                report_lines: list[str] = []
                h = "=" * 78
                report_lines.extend([
                    "", h,
                    "  实盘推荐参数 (按OOS Sharpe排序)",
                    h,
                    f"{'排名':>4}  {'IS适应度':>9}  {'OOS Sharpe':>10}  {'OOS收益%':>9}  {'OOS回撤%':>9}  {'OOS交易':>7}  {'OOS胜率':>7}",
                    "-" * 78,
                ])
                for e in valid_evals:
                    report_lines.append(
                        f"{e['rank']:>4}  "
                        f"{e['is_fitness']:>9.4f}  "
                        f"{e['oos_sharpe']:>10.4f}  "
                        f"{e['oos_return']:>9.2f}  "
                        f"{e['oos_dd']:>9.2f}  "
                        f"{e['oos_trades']:>7}  "
                        f"{e['oos_wr']*100:>6.1f}%"
                    )
                report_lines.append("-" * 78)

                if valid_evals:
                    best_live = valid_evals[0]
                    wfe = (best_live["oos_return"] / max(best_live["is_return"], 0.1)
                           if best_live["is_return"] > 0 else 0.0)
                    if wfe > 0.6:
                        wfe_note = "✓ 泛化良好"
                    elif wfe > 0.3:
                        wfe_note = "△ 可接受"
                    else:
                        wfe_note = "✗ 可能过拟合"
                    report_lines.append(f"  推荐实盘参数: #{best_live['rank']}")
                    report_lines.append(f"  OOS Sharpe={best_live['oos_sharpe']:.4f}  收益率={best_live['oos_return']:.2f}%  回撤={best_live['oos_dd']:.2f}%  交易={best_live['oos_trades']}")
                    report_lines.append(f"  WFE={wfe:.2f}  {wfe_note}")
                    wf_gate_passed, wf_gate_reasons = _check_oos_gate(
                        best_live, args,
                    )
                    if args.wf_mode == "auto":
                        wf_should_run = wf_gate_passed

                    report_lines.append("")
                    report_lines.append(f"  Walk-Forward模式: {args.wf_mode}")
                    report_lines.append("  自动WFA门控:")
                    for reason in wf_gate_reasons:
                        report_lines.append(f"    - {reason}")
                    if args.wf_mode == "auto":
                        report_lines.append(
                            "  WFA决策: "
                            + ("运行" if wf_should_run else "跳过")
                        )
                    elif args.wf_mode == "always":
                        report_lines.append("  WFA决策: 强制运行")
                    else:
                        report_lines.append("  WFA决策: 手动跳过")

                report_lines.append(h)

                for line in report_lines:
                    print(line, file=sys.stderr)

                # ── 保存CSV ─────────────────────────────
                csv_path = os.path.join(args.output, "live_recommendation.csv")
                param_keys = sorted(set(
                    k for e in valid_evals
                    for k in e.get("params", {})
                ))
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    import csv as csv_mod
                    fields = ["rank", "is_fitness", "oos_sharpe", "oos_return_pct",
                              "oos_max_dd", "oos_trades", "oos_wr", "oos_pf"] + param_keys
                    w = csv_mod.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for e in valid_evals:
                        row = {
                            "rank": e.get("rank", ""),
                            "is_fitness": e.get("is_fitness", ""),
                            "oos_sharpe": e.get("oos_sharpe", ""),
                            "oos_return_pct": e.get("oos_return", ""),
                            "oos_max_dd": e.get("oos_dd", ""),
                            "oos_trades": e.get("oos_trades", ""),
                            "oos_wr": e.get("oos_wr", ""),
                            "oos_pf": e.get("oos_pf", ""),
                        }
                        for pk in param_keys:
                            row[pk] = e.get("params", {}).get(pk, "")
                        w.writerow(row)
                print(f"[验证] 推荐参数已保存至 {os.path.abspath(csv_path)}",
                      file=sys.stderr)

                # ── 错误条目 ────────────────────────────
                err_evals = [e for e in oos_evaluations if "error" in e]
                if err_evals:
                    print(f"[验证] {len(err_evals)} 个参数OOS评估失败:",
                          file=sys.stderr)
                    for e in err_evals:
                        print(f"  #{e['rank']}: {e['error']}", file=sys.stderr)

                # ── Walk-Forward 分析 ──────────────────────────
                if args.wf_mode == "skip":
                    print("[验证] 已跳过 Walk-Forward 分析 (--wf-mode skip)", file=sys.stderr)
                elif not valid_evals:
                    print("[验证] 无有效OOS候选，跳过 Walk-Forward 分析", file=sys.stderr)
                elif not wf_should_run:
                    print("[验证] OOS门控未通过，自动跳过 Walk-Forward 分析", file=sys.stderr)
                else:
                    try:
                        from src.walk_forward import (
                            WalkForwardConfig,
                            run_walk_forward,
                            save_walk_forward_csv,
                        )
                        wf_cfg = WalkForwardConfig(
                            train_years=5, test_years=1, step_years=1,
                            fitness_fn=args.fitness,
                            window_trials=args.wf_window_trials,
                            optimize_tiers=tuple(sorted(tiers_set)),
                            verbose=True,
                        )
                        full_data = load_csv(args.data)
                        full_data = filter_dates(
                            full_data, args.start, args.validate_end,
                        )
                        wf_result = run_walk_forward(
                            specs, config, full_data, wf_cfg, n_jobs=1,
                        )
                        if wf_result.window_results:
                            wf_csv_path = os.path.join(
                                args.output,
                                "walk_forward_windows_"
                                f"{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                            )
                            save_walk_forward_csv(wf_result, wf_csv_path)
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
                            print(
                                f"[验证] Walk-Forward逐窗口结果已保存至 "
                                f"{os.path.abspath(wf_csv_path)}",
                                file=sys.stderr,
                            )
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
