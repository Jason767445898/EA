"""WFA优先参数搜索模块。

本模块评估"固定参数组"在滚动 Walk-Forward 窗口中的稳健性，
用于把 WFA / PSR / DSR / 参数扰动稳定性前置到搜索目标中。
"""

from __future__ import annotations

import csv
import math
import multiprocessing
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.optimizer import (
    ParamSpec,
    evaluate_trial,
    validate_trial_params,
)
from src.walk_forward import (
    compute_dsr,
    compute_psr,
    generate_windows,
)


TrialEvaluator = Callable[[dict[str, float], dict, dict[str, np.ndarray]], dict]


@dataclass
class WFAFilterThresholds:
    """WFA四层过滤门槛。"""

    min_windows: int = 2
    min_wfe: float = 0.6
    min_window_oos_sharpe: float = 0.0
    min_positive_window_ratio: float = 1.0
    min_psr: float = 0.95
    max_dsr_pvalue: float = 0.05
    min_param_stability: float = 0.6
    max_window_oos_drawdown: float = 35.0
    min_trades_per_window: int = 10


@dataclass
class WFAFixedConfig:
    """固定参数 WFA 搜索配置。"""

    train_years: int = 5
    test_years: int = 1
    step_years: int = 1
    random_seed: int = 42
    n_dsr_trials: int = 100
    max_stability_neighbors: int = 0
    thresholds: WFAFilterThresholds = field(default_factory=WFAFilterThresholds)


@dataclass
class WFAWindowEvaluation:
    """单个 WFA 窗口的固定参数评估结果。"""

    window: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    is_return_pct: float
    oos_return_pct: float
    is_sharpe: float
    oos_sharpe: float
    oos_max_dd: float
    oos_trades: int
    is_long_trades: int
    is_short_trades: int
    oos_long_trades: int
    oos_short_trades: int
    is_long_pnl: float
    is_short_pnl: float
    oos_long_pnl: float
    oos_short_pnl: float


@dataclass
class WFACandidateEvaluation:
    """固定参数组的 WFA 优先评估结果。"""

    params: dict[str, float]
    fitness: float
    windows: list[WFAWindowEvaluation]
    wfe: float
    oos_sharpe_mean: float
    oos_sharpe_std: float
    positive_window_ratio: float
    worst_window_oos_sharpe: float
    worst_window_oos_return: float
    median_window_oos_return: float
    max_window_oos_drawdown: float
    psr: float
    dsr: float
    dsr_pvalue: float
    param_stability: float
    wfa_pass: bool
    psr_pass: bool
    dsr_pass: bool
    stability_pass: bool
    all_four_pass: bool
    error: str | None = None


def evaluate_wfa_candidate(
    trial_params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
    specs: list[ParamSpec],
    wfa_config: WFAFixedConfig | None = None,
    evaluator: TrialEvaluator = evaluate_trial,
) -> WFACandidateEvaluation:
    """用固定参数组运行滚动 WFA 并计算四层过滤指标。

    与 :func:`src.walk_forward.run_walk_forward` 不同，本函数不会在每个
    训练窗口重新优化参数；它只评估同一组 ``trial_params`` 在各窗口的
    IS/OOS 表现，更适合作为参数搜索阶段的稳健性目标函数。
    """
    cfg = wfa_config or WFAFixedConfig()
    thresholds = cfg.thresholds

    if not validate_trial_params(trial_params):
        return _error_result(trial_params, "参数约束未通过")

    window_cfg = _to_window_config(cfg)
    windows = generate_windows(data, window_cfg)
    if not windows:
        return _error_result(trial_params, "没有可用WFA窗口")

    window_evals: list[WFAWindowEvaluation] = []
    for idx, (train_data, test_data) in enumerate(windows, start=1):
        is_eval = evaluator(trial_params, base_config, train_data)
        if "error" in is_eval:
            continue
        oos_eval = evaluator(trial_params, base_config, test_data)
        if "error" in oos_eval:
            continue

        is_summary = is_eval.get("summary", {})
        oos_summary = oos_eval.get("summary", {})
        is_dir = _direction_stats(is_eval.get("result"))
        oos_dir = _direction_stats(oos_eval.get("result"))
        oos_trades = int(oos_summary.get("total_trades", 0))
        if oos_trades < thresholds.min_trades_per_window:
            continue

        train_dates = train_data["date"]
        test_dates = test_data["date"]
        window_evals.append(WFAWindowEvaluation(
            window=idx,
            train_start=_date_str(train_dates[0]),
            train_end=_date_str(train_dates[-1]),
            test_start=_date_str(test_dates[0]),
            test_end=_date_str(test_dates[-1]),
            is_return_pct=float(is_summary.get("total_return_pct", 0.0)),
            oos_return_pct=float(oos_summary.get("total_return_pct", 0.0)),
            is_sharpe=float(is_summary.get("sharpe_ratio", 0.0)),
            oos_sharpe=float(oos_summary.get("sharpe_ratio", 0.0)),
            oos_max_dd=float(oos_summary.get("max_drawdown_pct", 999.0)),
            oos_trades=oos_trades,
            is_long_trades=is_dir["long_trades"],
            is_short_trades=is_dir["short_trades"],
            oos_long_trades=oos_dir["long_trades"],
            oos_short_trades=oos_dir["short_trades"],
            is_long_pnl=is_dir["long_pnl"],
            is_short_pnl=is_dir["short_pnl"],
            oos_long_pnl=oos_dir["long_pnl"],
            oos_short_pnl=oos_dir["short_pnl"],
        ))

    if len(window_evals) < thresholds.min_windows:
        return _error_result(
            trial_params,
            f"有效WFA窗口不足: {len(window_evals)} < {thresholds.min_windows}",
        )

    is_returns = [w.is_return_pct for w in window_evals]
    oos_returns = [w.oos_return_pct for w in window_evals]
    oos_sharpes = [w.oos_sharpe for w in window_evals]
    oos_drawdowns = [w.oos_max_dd for w in window_evals]

    wfe = _compute_wfe(is_returns, oos_returns)
    oos_sharpe_mean = float(np.mean(oos_sharpes))
    oos_sharpe_std = (
        float(np.std(oos_sharpes, ddof=1)) if len(oos_sharpes) > 1 else 0.0
    )
    positive_ratio = float(np.mean(np.array(oos_sharpes) > 0.0))
    worst_sharpe = float(np.min(oos_sharpes))
    worst_return = float(np.min(oos_returns))
    median_return = float(np.median(oos_returns))
    max_dd = float(np.max(oos_drawdowns))

    psr, _ = compute_psr(oos_sharpes, benchmark=0.0)
    dsr, dsr_pvalue = compute_dsr(
        oos_sharpes,
        n_trials=max(2, cfg.n_dsr_trials),
    )
    param_stability = _compute_neighbor_stability(
        trial_params,
        base_config,
        data,
        specs,
        cfg,
        evaluator,
    )

    wfa_pass = (
        wfe >= thresholds.min_wfe
        and worst_sharpe >= thresholds.min_window_oos_sharpe
        and positive_ratio >= thresholds.min_positive_window_ratio
        and max_dd <= thresholds.max_window_oos_drawdown
    )
    psr_pass = psr >= thresholds.min_psr
    dsr_pass = dsr_pvalue <= thresholds.max_dsr_pvalue
    stability_pass = param_stability >= thresholds.min_param_stability
    all_four_pass = wfa_pass and psr_pass and dsr_pass and stability_pass

    fitness = score_wfa_candidate(
        wfe=wfe,
        oos_sharpe_mean=oos_sharpe_mean,
        oos_sharpe_std=oos_sharpe_std,
        positive_window_ratio=positive_ratio,
        worst_window_oos_sharpe=worst_sharpe,
        worst_window_oos_return=worst_return,
        median_window_oos_return=median_return,
        psr=psr,
        dsr_pvalue=dsr_pvalue,
        param_stability=param_stability,
        max_window_oos_drawdown=max_dd,
        thresholds=thresholds,
    )

    return WFACandidateEvaluation(
        params=dict(trial_params),
        fitness=fitness,
        windows=window_evals,
        wfe=wfe,
        oos_sharpe_mean=oos_sharpe_mean,
        oos_sharpe_std=oos_sharpe_std,
        positive_window_ratio=positive_ratio,
        worst_window_oos_sharpe=worst_sharpe,
        worst_window_oos_return=worst_return,
        median_window_oos_return=median_return,
        max_window_oos_drawdown=max_dd,
        psr=psr,
        dsr=dsr,
        dsr_pvalue=dsr_pvalue,
        param_stability=param_stability,
        wfa_pass=wfa_pass,
        psr_pass=psr_pass,
        dsr_pass=dsr_pass,
        stability_pass=stability_pass,
        all_four_pass=all_four_pass,
    )


def score_wfa_candidate(
    *,
    wfe: float,
    oos_sharpe_mean: float,
    oos_sharpe_std: float = 0.0,
    positive_window_ratio: float,
    worst_window_oos_sharpe: float = 0.0,
    worst_window_oos_return: float = 0.0,
    median_window_oos_return: float = 0.0,
    psr: float,
    dsr_pvalue: float,
    param_stability: float,
    max_window_oos_drawdown: float,
    thresholds: WFAFilterThresholds | None = None,
) -> float:
    """计算 WFA 优先适应度分数。

    分数用于排序，不等同于硬门槛。硬门槛由 ``*_pass`` 字段给出。
    """
    t = thresholds or WFAFilterThresholds()
    wfe_score = min(max(wfe, 0.0) / max(t.min_wfe, 1e-8), 1.25)
    sharpe_score = max(oos_sharpe_mean, 0.0)
    consistency_score = max(0.0, min(1.0, positive_window_ratio))
    worst_window_score = max(
        0.0,
        min(1.0, (worst_window_oos_sharpe - t.min_window_oos_sharpe + 1.0)),
    )
    psr_score = max(0.0, min(1.0, psr))
    dsr_score = max(0.0, min(1.0, 1.0 - dsr_pvalue))
    stability_score = max(0.0, min(1.0, param_stability))
    median_return_score = max(0.0, min(1.0, median_window_oos_return / 5.0))
    window_vol_penalty = max(0.0, oos_sharpe_std - 1.0)
    wfe_floor_penalty = max(0.0, (t.min_wfe - wfe) / max(t.min_wfe, 1e-8))
    worst_window_penalty = max(
        0.0,
        t.min_window_oos_sharpe - worst_window_oos_sharpe,
    )
    worst_return_penalty = max(0.0, -worst_window_oos_return / 10.0)
    positive_ratio_penalty = max(
        0.0,
        t.min_positive_window_ratio - positive_window_ratio,
    )
    dd_penalty = max(
        0.0,
        (max_window_oos_drawdown - t.max_window_oos_drawdown)
        / max(t.max_window_oos_drawdown, 1e-8),
    )

    return (
        1.4 * wfe_score
        + 0.8 * sharpe_score
        + 2.2 * consistency_score
        + 3.0 * worst_window_score
        + 1.2 * psr_score
        + dsr_score
        + stability_score
        + 0.8 * median_return_score
        - 2.0 * wfe_floor_penalty
        - 1.8 * window_vol_penalty
        - 6.0 * worst_window_penalty
        - 2.0 * worst_return_penalty
        - 5.0 * positive_ratio_penalty
        - 2.0 * dd_penalty
    )


def run_wfa_candidate_search(
    specs: list[ParamSpec],
    base_config: dict,
    data: dict[str, np.ndarray],
    n_samples: int,
    wfa_config: WFAFixedConfig | None = None,
    evaluator: TrialEvaluator = evaluate_trial,
    seed_params_list: list[dict[str, float]] | None = None,
    local_radius_steps: int = 0,
    n_jobs: int = 1,
) -> list[WFACandidateEvaluation]:
    """采样参数并按 WFA 优先适应度排序。

    若提供 ``seed_params_list`` 且 ``local_radius_steps > 0``，则围绕种子
    参数做局部扰动采样；否则使用全局随机采样。
    """
    cfg = wfa_config or WFAFixedConfig()
    param_sets = _sample_candidate_params(
        specs,
        n_samples,
        cfg,
        seed_params_list=seed_params_list,
        local_radius_steps=local_radius_steps,
    )

    results = _evaluate_param_sets(
        param_sets,
        base_config,
        data,
        specs,
        cfg,
        evaluator,
        n_jobs=n_jobs,
    )
    results = [r for r in results if r.error is None]
    results.sort(key=lambda r: r.fitness, reverse=True)
    return results


def _sample_candidate_params(
    specs: list[ParamSpec],
    n_samples: int,
    wfa_config: WFAFixedConfig,
    seed_params_list: list[dict[str, float]] | None = None,
    local_radius_steps: int = 0,
) -> list[dict[str, float]]:
    """生成唯一且满足基础约束的候选参数组。"""
    rng = np.random.default_rng(wfa_config.random_seed)
    param_sets: list[dict[str, float]] = []
    seen: set[tuple[tuple[str, float], ...]] = set()
    attempts = 0
    max_attempts = max(n_samples * 50, 100)
    seeds = seed_params_list or []

    while len(param_sets) < n_samples and attempts < max_attempts:
        attempts += 1
        if seeds:
            seed = seeds[(attempts - 1) % len(seeds)]
            if attempts <= len(seeds):
                params = {
                    spec.name: _coerce_param_value(seed[spec.name], spec)
                    for spec in specs
                    if spec.name in seed
                }
            else:
                params = _sample_local_params(
                    specs, seed, rng, max(local_radius_steps, 0),
                )
        else:
            params = _sample_params(specs, rng)

        if len(params) != len(specs):
            continue
        signature = tuple(sorted(params.items()))
        if signature in seen:
            continue
        seen.add(signature)
        if not validate_trial_params(params):
            continue
        param_sets.append(params)

    return param_sets


def _evaluate_param_sets(
    param_sets: list[dict[str, float]],
    base_config: dict,
    data: dict[str, np.ndarray],
    specs: list[ParamSpec],
    wfa_config: WFAFixedConfig,
    evaluator: TrialEvaluator,
    n_jobs: int,
) -> list[WFACandidateEvaluation]:
    """顺序或并行评估候选参数组。"""
    if not param_sets:
        return []

    worker_count = min(max(int(n_jobs), 1), 8, len(param_sets))
    if worker_count <= 1:
        return [
            evaluate_wfa_candidate(
                params,
                base_config,
                data,
                specs,
                wfa_config=wfa_config,
                evaluator=evaluator,
            )
            for params in param_sets
        ]

    args = [
        (params, base_config, data, specs, wfa_config, evaluator)
        for params in param_sets
    ]
    with multiprocessing.Pool(processes=worker_count) as pool:
        return pool.starmap(_evaluate_wfa_candidate_job, args)


def _evaluate_wfa_candidate_job(
    params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
    specs: list[ParamSpec],
    wfa_config: WFAFixedConfig,
    evaluator: TrialEvaluator,
) -> WFACandidateEvaluation:
    """多进程候选评估入口。"""
    return evaluate_wfa_candidate(
        params,
        base_config,
        data,
        specs,
        wfa_config=wfa_config,
        evaluator=evaluator,
    )


def params_from_config(config: dict, specs: list[ParamSpec]) -> dict[str, float]:
    """从嵌套配置中提取与 ParamSpec 对应的扁平参数。"""
    params: dict[str, float] = {}
    for spec in specs:
        section, key = spec.name.split(".", 1)
        if section not in config or key not in config[section]:
            continue
        params[spec.name] = _coerce_param_value(config[section][key], spec)
    return params


def save_wfa_search_results(
    results: list[WFACandidateEvaluation],
    filepath: str,
) -> None:
    """保存 WFA 优先搜索结果为 CSV。"""
    param_keys = sorted({k for r in results for k in r.params})
    fields = [
        "rank", "fitness", "all_four_pass",
        "wfa_pass", "psr_pass", "dsr_pass", "stability_pass",
        "windows", "wfe", "oos_sharpe_mean", "oos_sharpe_std",
        "positive_window_ratio", "worst_window_oos_sharpe",
        "worst_window_oos_return", "median_window_oos_return",
        "max_window_oos_drawdown", "psr", "dsr", "dsr_pvalue",
        "param_stability",
    ] + param_keys

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank, result in enumerate(results, start=1):
            row = {
                "rank": rank,
                "fitness": result.fitness,
                "all_four_pass": result.all_four_pass,
                "wfa_pass": result.wfa_pass,
                "psr_pass": result.psr_pass,
                "dsr_pass": result.dsr_pass,
                "stability_pass": result.stability_pass,
                "windows": len(result.windows),
                "wfe": result.wfe,
                "oos_sharpe_mean": result.oos_sharpe_mean,
                "oos_sharpe_std": result.oos_sharpe_std,
                "positive_window_ratio": result.positive_window_ratio,
                "worst_window_oos_sharpe": result.worst_window_oos_sharpe,
                "worst_window_oos_return": result.worst_window_oos_return,
                "median_window_oos_return": result.median_window_oos_return,
                "max_window_oos_drawdown": result.max_window_oos_drawdown,
                "psr": result.psr,
                "dsr": result.dsr,
                "dsr_pvalue": result.dsr_pvalue,
                "param_stability": result.param_stability,
            }
            for key in param_keys:
                row[key] = result.params.get(key, "")
            writer.writerow(row)


def save_wfa_window_results(
    results: list[WFACandidateEvaluation],
    filepath: str,
) -> None:
    """保存 WFA 候选逐窗口明细为 CSV。"""
    param_keys = sorted({k for r in results for k in r.params})
    fields = [
        "rank", "window", "train_start", "train_end", "test_start", "test_end",
        "is_return_pct", "oos_return_pct", "is_sharpe", "oos_sharpe",
        "oos_max_dd", "oos_trades", "is_long_trades", "is_short_trades",
        "oos_long_trades", "oos_short_trades", "is_long_pnl", "is_short_pnl",
        "oos_long_pnl", "oos_short_pnl",
    ] + param_keys

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank, result in enumerate(results, start=1):
            for window in result.windows:
                row = {
                    "rank": rank,
                    "window": window.window,
                    "train_start": window.train_start,
                    "train_end": window.train_end,
                    "test_start": window.test_start,
                    "test_end": window.test_end,
                    "is_return_pct": window.is_return_pct,
                    "oos_return_pct": window.oos_return_pct,
                    "is_sharpe": window.is_sharpe,
                    "oos_sharpe": window.oos_sharpe,
                    "oos_max_dd": window.oos_max_dd,
                    "oos_trades": window.oos_trades,
                    "is_long_trades": window.is_long_trades,
                    "is_short_trades": window.is_short_trades,
                    "oos_long_trades": window.oos_long_trades,
                    "oos_short_trades": window.oos_short_trades,
                    "is_long_pnl": window.is_long_pnl,
                    "is_short_pnl": window.is_short_pnl,
                    "oos_long_pnl": window.oos_long_pnl,
                    "oos_short_pnl": window.oos_short_pnl,
                }
                for key in param_keys:
                    row[key] = result.params.get(key, "")
                writer.writerow(row)


def _compute_neighbor_stability(
    trial_params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
    specs: list[ParamSpec],
    wfa_config: WFAFixedConfig,
    evaluator: TrialEvaluator,
) -> float:
    """用一阶参数扰动估算局部稳定性。"""
    if wfa_config.max_stability_neighbors <= 0:
        return 1.0

    base_cfg = WFAFixedConfig(
        train_years=wfa_config.train_years,
        test_years=wfa_config.test_years,
        step_years=wfa_config.step_years,
        random_seed=wfa_config.random_seed,
        n_dsr_trials=wfa_config.n_dsr_trials,
        max_stability_neighbors=0,
        thresholds=wfa_config.thresholds,
    )
    base_eval = evaluate_wfa_candidate(
        trial_params,
        base_config,
        data,
        specs,
        wfa_config=base_cfg,
        evaluator=evaluator,
    )
    if base_eval.error is not None:
        return 0.0

    neighbors = _neighbor_params(
        trial_params,
        specs,
        max_neighbors=wfa_config.max_stability_neighbors,
    )
    if not neighbors:
        return 1.0

    base_score = max(base_eval.fitness, 1e-8)
    ratios: list[float] = []
    for params in neighbors:
        n_eval = evaluate_wfa_candidate(
            params,
            base_config,
            data,
            specs,
            wfa_config=base_cfg,
            evaluator=evaluator,
        )
        if n_eval.error is not None:
            ratios.append(0.0)
        else:
            ratios.append(max(0.0, min(1.0, n_eval.fitness / base_score)))

    return float(np.mean(ratios)) if ratios else 1.0


def _direction_stats(result: object) -> dict[str, float]:
    """按多空方向统计交易数和PnL。"""
    trades = getattr(result, "trades", []) if result is not None else []
    long_trades = [t for t in trades if getattr(t, "direction", "") == "long"]
    short_trades = [t for t in trades if getattr(t, "direction", "") == "short"]
    return {
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "long_pnl": float(sum(getattr(t, "pnl", 0.0) for t in long_trades)),
        "short_pnl": float(sum(getattr(t, "pnl", 0.0) for t in short_trades)),
    }


def _neighbor_params(
    trial_params: dict[str, float],
    specs: list[ParamSpec],
    max_neighbors: int,
) -> list[dict[str, float]]:
    """生成一阶参数邻域。"""
    neighbors: list[dict[str, float]] = []
    spec_by_name = {s.name: s for s in specs}
    for name in sorted(trial_params):
        spec = spec_by_name.get(name)
        if spec is None:
            continue
        for direction in (-1, 1):
            value = float(trial_params[name]) + direction * float(spec.step)
            if value < spec.low or value > spec.high:
                continue
            if spec.kind == "int":
                value = int(round(value))
            else:
                value = _round_to_step(value, spec.step)
            candidate = dict(trial_params)
            candidate[name] = value
            if validate_trial_params(candidate):
                neighbors.append(candidate)
            if len(neighbors) >= max_neighbors:
                return neighbors
    return neighbors


def _sample_params(
    specs: list[ParamSpec],
    rng: np.random.Generator,
) -> dict[str, float]:
    """按 ParamSpec 随机采样参数。"""
    params: dict[str, float] = {}
    for spec in specs:
        if spec.kind == "int":
            params[spec.name] = int(rng.integers(int(spec.low), int(spec.high) + 1))
        else:
            steps = int(round((spec.high - spec.low) / spec.step))
            idx = int(rng.integers(0, steps + 1))
            params[spec.name] = _round_to_step(spec.low + idx * spec.step, spec.step)
    return params


def _sample_local_params(
    specs: list[ParamSpec],
    seed: dict[str, float],
    rng: np.random.Generator,
    radius_steps: int,
) -> dict[str, float]:
    """围绕种子参数按离散 step 局部采样。"""
    if radius_steps <= 0:
        return {
            spec.name: _coerce_param_value(seed[spec.name], spec)
            for spec in specs
            if spec.name in seed
        }

    params: dict[str, float] = {}
    for spec in specs:
        if spec.name not in seed:
            continue
        center = float(seed[spec.name])
        offset = int(rng.integers(-radius_steps, radius_steps + 1))
        value = center + offset * float(spec.step)
        value = min(max(value, spec.low), spec.high)
        params[spec.name] = _coerce_param_value(value, spec)
    return params


def _coerce_param_value(value: float, spec: ParamSpec) -> float:
    if spec.kind == "int":
        return int(round(float(value)))
    return _round_to_step(float(value), spec.step)


def _round_to_step(value: float, step: float) -> float:
    step_str = str(step)
    decimals = len(step_str.split(".")[1]) if "." in step_str else 0
    return round(value, decimals)


def _compute_wfe(is_returns: list[float], oos_returns: list[float]) -> float:
    if not is_returns or not oos_returns:
        return 0.0
    mean_is = float(np.mean(is_returns))
    mean_oos = float(np.mean(oos_returns))
    if math.isclose(mean_is, 0.0, abs_tol=1e-8):
        return 0.0
    return max(0.0, min(10.0, mean_oos / mean_is))


def _to_window_config(cfg: WFAFixedConfig):
    from src.walk_forward import WalkForwardConfig

    return WalkForwardConfig(
        train_years=cfg.train_years,
        test_years=cfg.test_years,
        step_years=cfg.step_years,
        min_trades_per_window=cfg.thresholds.min_trades_per_window,
        window_trials=1,
        optimize_tiers=(1,),
        random_seed=cfg.random_seed,
        verbose=False,
    )


def _date_str(value: np.datetime64) -> str:
    return str(value.astype("datetime64[D]"))


def _error_result(
    trial_params: dict[str, float],
    error: str,
) -> WFACandidateEvaluation:
    return WFACandidateEvaluation(
        params=dict(trial_params),
        fitness=-999.0,
        windows=[],
        wfe=0.0,
        oos_sharpe_mean=0.0,
        oos_sharpe_std=0.0,
        positive_window_ratio=0.0,
        worst_window_oos_sharpe=0.0,
        worst_window_oos_return=0.0,
        median_window_oos_return=0.0,
        max_window_oos_drawdown=0.0,
        psr=0.0,
        dsr=0.0,
        dsr_pvalue=1.0,
        param_stability=0.0,
        wfa_pass=False,
        psr_pass=False,
        dsr_pass=False,
        stability_pass=False,
        all_four_pass=False,
        error=error,
    )
