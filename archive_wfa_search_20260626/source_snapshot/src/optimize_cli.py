#!/usr/bin/env python3
"""
CLI入口 — EA参数优化器。

支持三种搜索模式：
  1. grid    — 网格搜索（粗粒度遍历Tier1参数）
  2. optuna  — Optuna贝叶斯优化（智能采样参数空间）
  3. both    — 先网格搜索缩小范围，再用Optuna精细搜索（默认）

用法:
    python src/optimize_cli.py --data data/XAUUSD_H1_data_from_kaggle_2004_2026.csv \\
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
    apply_params,
    create_param_specs,
    evaluate_trial,
    generate_sobol_vectors,
    rank_results,
    print_top_results,
    run_grid_search,
    run_optuna_study,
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
        choices=["grid", "optuna", "both", "exhaustive", "wfa"],
        default="both",
        help=(
            "搜索算法: grid=网格搜索, optuna=贝叶斯优化, "
            "both=先grid后optuna, exhaustive=穷举6阶段流水线, "
            "wfa=WFA优先稳健性搜索 (默认: both)"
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
    parser.add_argument(
        "--wfa-train-years",
        type=int,
        default=5,
        help="WFA优先搜索: 训练窗口年数 (默认: 5)",
    )
    parser.add_argument(
        "--wfa-test-years",
        type=int,
        default=1,
        help="WFA优先搜索: 测试窗口年数 (默认: 1)",
    )
    parser.add_argument(
        "--wfa-step-years",
        type=int,
        default=1,
        help="WFA优先搜索: 滚动步长年数 (默认: 1)",
    )
    parser.add_argument(
        "--wfa-min-wfe",
        type=float,
        default=0.6,
        help="WFA优先搜索: 最低WFE门槛 (默认: 0.6)",
    )
    parser.add_argument(
        "--wfa-min-psr",
        type=float,
        default=0.95,
        help="WFA优先搜索: 最低PSR门槛 (默认: 0.95)",
    )
    parser.add_argument(
        "--wfa-max-dsr-pvalue",
        type=float,
        default=0.05,
        help="WFA优先搜索: 最高DSR p-value门槛 (默认: 0.05)",
    )
    parser.add_argument(
        "--wfa-dsr-trials",
        type=int,
        default=100,
        help="WFA优先搜索: DSR多重检验试验次数估计 (默认: 100)",
    )
    parser.add_argument(
        "--wfa-min-stability",
        type=float,
        default=0.6,
        help="WFA优先搜索: 最低参数稳定性门槛 (默认: 0.6)",
    )
    parser.add_argument(
        "--wfa-min-window-sharpe",
        type=float,
        default=0.0,
        help="WFA优先搜索: 每个窗口最低OOS Sharpe (默认: 0.0)",
    )
    parser.add_argument(
        "--wfa-min-positive-window-ratio",
        type=float,
        default=1.0,
        help="WFA优先搜索: OOS Sharpe为正的最低窗口比例 (默认: 1.0)",
    )
    parser.add_argument(
        "--wfa-max-stability-neighbors",
        type=int,
        default=0,
        help="WFA优先搜索: 参数扰动稳定性邻居数，0=跳过扰动 (默认: 0)",
    )
    parser.add_argument(
        "--wfa-seed-config",
        action="append",
        default=[],
        help="WFA优先搜索: 用作局部搜索中心的YAML配置，可重复传入",
    )
    parser.add_argument(
        "--wfa-local-radius-steps",
        type=int,
        default=0,
        help="WFA优先搜索: 围绕种子配置的局部扰动半径，按ParamSpec step计 (默认: 0)",
    )

    # ── 穷举搜索专用参数 ──────────────────────────────────────────────
    parser.add_argument(
        "--sobol-samples",
        type=int,
        default=10000,
        help="Sobol序列采样点数 (默认: 10000, 仅--algo exhaustive)",
    )
    parser.add_argument(
        "--tpe-seeds",
        type=int,
        default=8,
        help="多起点Optuna随机种子数 (默认: 8, 仅--algo exhaustive)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=8,
        help="最终输出候选参数组数量 (默认: 8, 仅--algo exhaustive)",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="启用GPU加速 (macOS自动使用MPS/MLX, 无GPU则静默回退到CPU)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从断点恢复上次中断的穷举搜索 (仅--algo exhaustive)",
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
# 穷举搜索 — 6阶段流水线
# ---------------------------------------------------------------------------


def _setup_gpu() -> str:
    """检测并配置GPU后端。返回后端名称 (mlx/mps/cpu)。"""
    try:
        import mlx.core as mx
        _ = mx.array([1.0, 2.0, 3.0])
        return "mlx"
    except ImportError:
        pass
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _save_checkpoint(data: list[dict], path: str, fmt: str = "csv") -> None:
    """保存中间结果为断点文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fmt == "csv":
        import csv as _csv_mod
        if not data:
            with open(path, "w", newline="", encoding="utf-8") as f:
                pass
            return
        keys = sorted(data[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = _csv_mod.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)
    elif fmt == "json":
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def _load_checkpoint(path: str, fmt: str = "csv") -> list[dict] | None:
    """加载断点文件，若不存在则返回None。"""
    if not os.path.exists(path):
        return None
    if fmt == "csv":
        import csv as _csv_mod
        with open(path, "r", encoding="utf-8") as f:
            reader = _csv_mod.DictReader(f)
            return list(reader)
    elif fmt == "json":
        import json
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _save_yaml_candidates(
    candidates: list[dict],
    config: dict,
    output_dir: str,
) -> str:
    """将候选参数保存为嵌套YAML配置文件。

    使用 :func:`apply_params` 将扁平化参数字典映射回嵌套格式，
    确保输出的YAML与 ``load_config()`` 兼容。
    """
    import yaml

    live_dir = os.path.join(output_dir, "live_candidates")
    os.makedirs(live_dir, exist_ok=True)

    for i, c in enumerate(candidates, 1):
        yaml_path = os.path.join(live_dir, f"candidate_{i:02d}.yaml")
        cfg = apply_params(config, c["params"])
        with open(yaml_path, "w", encoding="utf-8") as yf:
            yaml.dump(cfg, yf, allow_unicode=True, default_flow_style=False)

    return live_dir


def _apply_quality_filters(
    results: list[dict],
    fitness_fn: str,
) -> list[dict]:
    """4层反过拟合过滤。

    1. 剔除回测执行失败的 trial
    2. 剔除 fitness <= 0 的 trial
    3. 剔除交易笔数过少的 trial (<30笔)
    4. 按 fitness 降序排序，保留前200条供聚类使用
    """
    from src.optimizer import score_trial

    valid: list[dict] = []
    for r in results:
        if "error" in r:
            continue
        fitness = r.get("fitness", -999.0)
        if fitness <= 0:
            continue
        trades = r.get("trades", 0)
        if trades < 30:
            continue
        valid.append(r)

    valid.sort(key=lambda x: x.get("fitness", 0), reverse=True)
    return valid[:200]


def _cluster_diverse_candidates(
    filtered: list[dict],
    n_candidates: int,
) -> list[dict]:
    """多样性聚类 — 从过滤后的trial中选取表现好且参数差异大的候选。

    使用贪心算法：先取fitness最高的，然后依次选取与已选候选
    参数向量欧氏距离最远的trial。
    """
    if len(filtered) <= n_candidates:
        return filtered

    param_keys = sorted(filtered[0]["params"].keys())

    def _param_vector(p: dict) -> list[float]:
        return [float(p["params"].get(k, 0)) for k in param_keys]

    def _euclidean(a: list[float], b: list[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    selected: list[dict] = [filtered[0]]
    selected_vecs: list[list[float]] = [_param_vector(filtered[0])]

    for trial in filtered[1:]:
        if len(selected) >= n_candidates:
            break
        vec = _param_vector(trial)
        min_dist = min(_euclidean(vec, sv) for sv in selected_vecs)
        if min_dist > 0.01:
            selected.append(trial)
            selected_vecs.append(vec)

    return selected


def _run_wfa_search_pipeline(
    args: argparse.Namespace,
    config: dict,
    data: dict,
    specs: list,
) -> int:
    """运行 WFA 优先稳健性搜索。"""
    from src.wfa_search import (
        WFAFilterThresholds,
        WFAFixedConfig,
        params_from_config,
        run_wfa_candidate_search,
        save_wfa_search_results,
        save_wfa_window_results,
    )

    thresholds = WFAFilterThresholds(
        min_wfe=args.wfa_min_wfe,
        min_window_oos_sharpe=args.wfa_min_window_sharpe,
        min_positive_window_ratio=args.wfa_min_positive_window_ratio,
        min_psr=args.wfa_min_psr,
        max_dsr_pvalue=args.wfa_max_dsr_pvalue,
        min_param_stability=args.wfa_min_stability,
        min_trades_per_window=args.wf_min_oos_trades,
    )
    wfa_cfg = WFAFixedConfig(
        train_years=args.wfa_train_years,
        test_years=args.wfa_test_years,
        step_years=args.wfa_step_years,
        random_seed=42,
        n_dsr_trials=max(args.wfa_dsr_trials, 2),
        max_stability_neighbors=args.wfa_max_stability_neighbors,
        thresholds=thresholds,
    )

    seed_params: list[dict[str, float]] = []
    for seed_path in args.wfa_seed_config:
        try:
            seed_cfg = load_config(seed_path)
            params = params_from_config(seed_cfg, specs)
            if len(params) == len(specs):
                seed_params.append(params)
            else:
                print(
                    f"[WFA搜索] 跳过种子配置 {seed_path}: "
                    f"只提取到 {len(params)}/{len(specs)} 个参数",
                    file=sys.stderr,
                )
        except Exception as exc:
            print(f"[WFA搜索] 种子配置加载失败 {seed_path}: {exc}", file=sys.stderr)

    mode = "局部" if seed_params and args.wfa_local_radius_steps > 0 else "随机"
    print(
        f"[WFA搜索] {mode}采样 {args.trials} 组参数, "
        f"窗口={args.wfa_train_years}y/{args.wfa_test_years}y/"
        f"step{args.wfa_step_years}y, tiers={args.tiers}, "
        f"seeds={len(seed_params)}, radius={args.wfa_local_radius_steps}",
        file=sys.stderr,
    )
    results = run_wfa_candidate_search(
        specs,
        config,
        data,
        n_samples=args.trials,
        wfa_config=wfa_cfg,
        seed_params_list=seed_params,
        local_radius_steps=args.wfa_local_radius_steps,
        n_jobs=args.jobs,
    )

    csv_path = os.path.join(args.output, "wfa_candidates.csv")
    save_wfa_search_results(results, csv_path)
    print(f"[WFA搜索] 候选CSV → {os.path.abspath(csv_path)}", file=sys.stderr)

    windows_path = os.path.join(args.output, "wfa_windows.csv")
    save_wfa_window_results(results, windows_path)
    print(f"[WFA搜索] 窗口CSV → {os.path.abspath(windows_path)}", file=sys.stderr)

    passing = [r for r in results if r.all_four_pass]
    candidate_source = passing if passing else results[:args.candidates]
    candidate_dicts = [
        {"params": r.params, "fitness": r.fitness}
        for r in candidate_source[:args.candidates]
    ]
    if candidate_dicts:
        live_dir = _save_yaml_candidates(candidate_dicts, config, args.output)
        print(f"[WFA搜索] 候选YAML → {os.path.abspath(live_dir)}/", file=sys.stderr)

    print("\n" + "=" * 72, file=sys.stderr)
    print("  WFA优先搜索完成", file=sys.stderr)
    print("=" * 72, file=sys.stderr)
    print(
        f"  总候选: {len(results)}  |  四层全通过: {len(passing)}",
        file=sys.stderr,
    )
    for i, r in enumerate(results[: min(10, len(results))], start=1):
        print(
            f"  #{i} fitness={r.fitness:.4f} all4={r.all_four_pass} "
            f"WFE={r.wfe:.4f} PSR={r.psr:.4f} "
            f"DSR_p={r.dsr_pvalue:.4f} stability={r.param_stability:.4f} "
            f"OOS_SR={r.oos_sharpe_mean:.4f}",
            file=sys.stderr,
        )
    print("=" * 72, file=sys.stderr)
    return 0


def _run_exhaustive_pipeline(
    args: argparse.Namespace,
    config: dict,
    data: dict,
    tiers_set: set[int],
    storage: str,
) -> int:
    """穷举搜索6阶段流水线 — Sobol覆盖 + 多起点Optuna + 反过拟合 + 多样性聚类。

    返回0表示成功，1表示失败或用户中断。
    """
    from src.exhaustive_search import run_multi_seed_optuna
    from src.optimizer import create_param_specs, score_trial

    output = args.output
    os.makedirs(output, exist_ok=True)

    # ── GPU 加速检测 ──────────────────────────────────────────────
    gpu_backend = "cpu"
    if args.gpu:
        gpu_backend = _setup_gpu()
        print(f"[穷举] GPU加速: {gpu_backend}", file=sys.stderr)
        os.environ["EA_GPU_BACKEND"] = gpu_backend

    # ── 规格与向量生成 ──────────────────────────────────────────
    specs = create_param_specs(tiers=tiers_set)
    print(f"[穷举] 参数空间: {len(specs)} 维, 层级 {sorted(tiers_set)}",
          file=sys.stderr)

    # ══════════════════════════════════════════════════════════════
    # Phase 1: Sobol 序列覆盖
    # ══════════════════════════════════════════════════════════════
    checkpoint_sobol = os.path.join(output, "sobol_vectors.csv")
    sobol_vectors: list[dict] = []

    if args.resume:
        loaded = _load_checkpoint(checkpoint_sobol, fmt="csv")
        if loaded is not None:
            sobol_vectors = loaded
            # CSV序列化导致params变成字符串，需解析回dict
            import ast
            for v in sobol_vectors:
                if isinstance(v.get("params"), str):
                    try:
                        v["params"] = ast.literal_eval(v["params"])
                    except (ValueError, SyntaxError):
                        pass
            print(f"[穷举] Phase1 断点恢复: {len(sobol_vectors)} Sobol向量",
                  file=sys.stderr)

    if not sobol_vectors:
        print(f"[穷举] Phase1: 生成 {args.sobol_samples} 个Sobol向量...",
              file=sys.stderr)
        raw_vectors = generate_sobol_vectors(specs, n=args.sobol_samples, seed=42)
        sobol_vectors = [{"params": v} for v in raw_vectors]
        _save_checkpoint(sobol_vectors, checkpoint_sobol, fmt="csv")
        print(f"[穷举] Phase1 完成: {len(sobol_vectors)} 向量 → {checkpoint_sobol}",
              file=sys.stderr)

    # ══════════════════════════════════════════════════════════════
    # Phase 2: 并行 IS 评估
    # ══════════════════════════════════════════════════════════════
    checkpoint_sobol_results = os.path.join(output, "sobol_results.csv")
    sobol_results: list[dict] = []

    if args.resume:
        loaded = _load_checkpoint(checkpoint_sobol_results, fmt="csv")
        if loaded is not None:
            sobol_results = loaded
            print(f"[穷举] Phase2 断点恢复: {len(sobol_results)} 条评估记录",
                  file=sys.stderr)

    if not sobol_results:
        print(f"[穷举] Phase2: 并行评估 {len(sobol_vectors)} 个Sobol向量...",
              file=sys.stderr)
        try:
            from src.parallel_runner import BatchBacktestRunner

            param_sets = [v["params"] for v in sobol_vectors]
            runner = BatchBacktestRunner(n_jobs=args.jobs)
            raw_results = runner.evaluate_batch(param_sets, data, config)

            for i, eval_result in enumerate(raw_results):
                entry: dict = {"params": param_sets[i]}
                if "error" in eval_result:
                    entry["error"] = eval_result["error"]
                    entry["fitness"] = -999.0
                else:
                    entry["fitness"] = eval_result.get("fitness", -999.0)
                    entry["sharpe"] = eval_result.get("sharpe", 0.0)
                    entry["return_pct"] = eval_result.get("return_pct", 0.0)
                    entry["trades"] = eval_result.get("trades", 0)
                    entry["profit_factor"] = eval_result.get("profit_factor", 0.0)
                    entry["win_rate"] = eval_result.get("win_rate", 0.0)
                sobol_results.append(entry)

            _save_checkpoint(sobol_results, checkpoint_sobol_results, fmt="csv")
            print(f"[穷举] Phase2 完成: {len(sobol_results)} 条 → {checkpoint_sobol_results}",
                  file=sys.stderr)
        except KeyboardInterrupt:
            print("\n[穷举] Phase2 被用户中断", file=sys.stderr)
            return 1

    # ══════════════════════════════════════════════════════════════
    # Phase 3: 多起点 Optuna (SQLite 内置断点续跑)
    # ══════════════════════════════════════════════════════════════
    print(f"[穷举] Phase3: 多起点Optuna ({args.tpe_seeds} seeds, "
          f"{args.trials} trials/seed)...", file=sys.stderr)

    validate_data_optuna = None
    if args.fitness in ("oos_sharpe", "oos_composite"):
        if args.validate_start and args.validate_end:
            from src.data_loader import load_csv, filter_dates
            validate_data_optuna = load_csv(args.data)
            validate_data_optuna = filter_dates(
                validate_data_optuna, args.validate_start, args.validate_end,
            )
        else:
            print("[穷举] 警告: OOS适应度需要 --validate-start/--validate-end",
                  file=sys.stderr)

    try:
        optuna_results = run_multi_seed_optuna(
            specs,
            data,
            config,
            seeds=list(range(42, 42 + args.tpe_seeds)),
            n_trials=args.trials,
            validate_data=validate_data_optuna,
            fitness_fn=args.fitness,
            n_jobs=args.jobs,
            study_name_base=args.study_name,
            storage=storage,
        )
        print(f"[穷举] Phase3 完成: {len(optuna_results)} Optuna trials",
              file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[穷举] Phase3 被用户中断 (Optuna study已保存)", file=sys.stderr)
        return 1

    # ── 合并 Sobol + Optuna 结果 ──────────────────────────────
    merged: list[dict] = list(sobol_results)
    merged.extend(optuna_results)
    print(f"[穷举] 合并结果: {len(merged)} 条 (Sobol {len(sobol_results)} + "
          f"Optuna {len(optuna_results)})", file=sys.stderr)

    # ══════════════════════════════════════════════════════════════
    # Phase 4: 4层反过拟合过滤
    # ══════════════════════════════════════════════════════════════
    checkpoint_filtered = os.path.join(output, "filtered_trials.json")
    filtered: list[dict] = []

    if args.resume:
        loaded = _load_checkpoint(checkpoint_filtered, fmt="json")
        if loaded is not None:
            filtered = loaded
            print(f"[穷举] Phase4 断点恢复: {len(filtered)} 条通过过滤",
                  file=sys.stderr)

    if not filtered:
        print(f"[穷举] Phase4: 4层反过拟合过滤 ({len(merged)} 条)...",
              file=sys.stderr)
        filtered = _apply_quality_filters(merged, args.fitness)
        _save_checkpoint(filtered, checkpoint_filtered, fmt="json")
        print(f"[穷举] Phase4 完成: {len(filtered)} 条通过 → {checkpoint_filtered}",
              file=sys.stderr)

    # ══════════════════════════════════════════════════════════════
    # Phase 5: 多样性聚类
    # ══════════════════════════════════════════════════════════════
    checkpoint_diverse = os.path.join(output, "diverse_candidates.json")
    diverse_candidates: list[dict] = []

    if args.resume:
        loaded = _load_checkpoint(checkpoint_diverse, fmt="json")
        if loaded is not None:
            diverse_candidates = loaded
            print(f"[穷举] Phase5 断点恢复: {len(diverse_candidates)} 候选",
                  file=sys.stderr)

    if not diverse_candidates:
        print(f"[穷举] Phase5: 多样性聚类 (目标 {args.candidates} 候选)...",
              file=sys.stderr)
        diverse_candidates = _cluster_diverse_candidates(
            filtered, args.candidates,
        )
        _save_checkpoint(diverse_candidates, checkpoint_diverse, fmt="json")
        print(f"[穷举] Phase5 完成: {len(diverse_candidates)} 候选 → {checkpoint_diverse}",
              file=sys.stderr)

    # ══════════════════════════════════════════════════════════════
    # Phase 6: 候选输出 — CSV + 嵌套YAML
    # ══════════════════════════════════════════════════════════════
    print(f"[穷举] Phase6: 输出 {len(diverse_candidates)} 候选...",
          file=sys.stderr)

    csv_path = os.path.join(output, "exhaustive_candidates.csv")
    param_keys = sorted(set(
        k for c in diverse_candidates
        for k in c.get("params", {})
    ))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        import csv as _csv_mod
        fields = ["rank", "fitness"] + param_keys
        writer = _csv_mod.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, c in enumerate(diverse_candidates, 1):
            row: dict = {"rank": i, "fitness": c.get("fitness", 0)}
            for pk in param_keys:
                row[pk] = c.get("params", {}).get(pk, "")
            writer.writerow(row)
    print(f"[穷举] 候选CSV → {os.path.abspath(csv_path)}", file=sys.stderr)

    live_dir = _save_yaml_candidates(diverse_candidates, config, output)
    print(f"[穷举] 候选YAML → {os.path.abspath(live_dir)}/", file=sys.stderr)

    # ── 排名展示 ──────────────────────────────────────────────
    if diverse_candidates:
        print("\n" + "=" * 60, file=sys.stderr)
        print("  穷举搜索完成 — 多样性候选组", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        for i, c in enumerate(diverse_candidates, 1):
            print(
                f"  #{i} fitness={c.get('fitness', 0):.4f}",
                file=sys.stderr,
            )

    print(
        f"\n[穷举] 所有结果 → {os.path.abspath(output)}/",
        file=sys.stderr,
    )
    return 0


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

    if args.algo == "wfa":
        return _run_wfa_search_pipeline(args, config, data, specs)

    if args.algo == "exhaustive":
        return _run_exhaustive_pipeline(args, config, data, tiers_set, storage)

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
                                f"  Bootstrap 95%CI: [{wf_result.oos_sharpe_ci_lower:.2f},"
                                f" {wf_result.oos_sharpe_ci_upper:.2f}]",
                                f"  参数稳定性: {wf_result.param_stability:.4f}"
                                f"{' ⚠️' if wf_result.param_stability_warning else ''}",
                                f"  PSR(B=0): {wf_result.psr:.4f}"
                                f" {'✅' if wf_result.psr > 0.95 else ''}",
                                f"  DSR: {wf_result.dsr:.4f}"
                                f" (p={wf_result.dsr_pvalue:.4f})",
                                f"  Sharpe趋势: {wf_result.sharpe_trend_slope:+.3f}/窗口"
                                f" {'📈' if wf_result.sharpe_trend_slope > 0 else '📉'}",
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
