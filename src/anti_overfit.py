"""
反过拟合过滤模块 — 四层质量过滤器 + 多样性聚类选优 + 留存验证。

以现有 WFA/DSR/参数稳定性为基础，串联为决选流水线：
  1. OOS 基础门控（交易数/回撤/盈亏比）
  2. WFA 窗口一致性（WFE + 每窗口 Sharpe）
  3. 参数稳定性（跨窗口变异系数）
  4. DSR 统计显著性

通过全部四层的候选进入多样性聚类，每簇选最优代表，
最后经过留存期（holdout）自动验证，输出实盘候选 YAML。

用法:
    from src.anti_overfit import (
        apply_four_layer_filter,
        select_diverse_candidates,
        run_holdout_validation,
    )
    filtered = apply_four_layer_filter(trials, data, config, validate_data)
    diverse = select_diverse_candidates(filtered, n_candidates=8)
    final = run_holdout_validation(diverse, holdout_data, config)
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import yaml

from src.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    compute_dsr,
    compute_parameter_stability,
    run_walk_forward,
)
from src.optimizer import (
    apply_params,
    evaluate_trial_oos,
    score_trial,
)


# ---------------------------------------------------------------------------
# 第一层：OOS 基础门控
# ---------------------------------------------------------------------------

def _layer1_oos_gate(
    trials: list[dict],
    data: dict[str, np.ndarray],
    config: dict,
    validate_data: dict[str, np.ndarray],
    min_trades: int = 100,
    max_dd: float = 35.0,
    min_pf: float = 1.05,
    min_sharpe: float = 0.0,
) -> list[dict]:
    """第一层：OOS 基础门控过滤。

    淘汰明显不合格的候选：
    - OOS 交易笔数 < min_trades
    - OOS 最大回撤 > max_dd%
    - OOS 盈亏比 < min_pf
    - OOS Sharpe < min_sharpe
    """
    passed: list[dict] = []
    for trial in trials:
        try:
            eval_result = evaluate_trial_oos(
                trial["params"], config, data, validate_data,
            )
            if "error" in eval_result:
                continue
            oos_summary = eval_result.get("oos_summary", {})
            oos_trades = oos_summary.get("total_trades", 0)
            oos_dd = oos_summary.get("max_drawdown_pct", 100)
            oos_pf = oos_summary.get("profit_factor", 0)
            oos_sharpe = oos_summary.get("sharpe_ratio", -999)

            if (oos_trades >= min_trades and
                oos_dd <= max_dd and
                oos_pf >= min_pf and
                oos_sharpe >= min_sharpe):
                trial["_oos_trades"] = oos_trades
                trial["_oos_dd"] = oos_dd
                trial["_oos_pf"] = oos_pf
                trial["_oos_sharpe"] = oos_sharpe
                passed.append(trial)
        except Exception:
            continue

    return passed


# ---------------------------------------------------------------------------
# 第二层：WFA 窗口一致性
# ---------------------------------------------------------------------------

def _layer2_wfa_consistency(
    trials: list[dict],
    data: dict[str, np.ndarray],
    config: dict,
    wf_config: WalkForwardConfig,
    min_wfe: float = 0.6,
    min_per_window_sharpe: float = 0.0,
) -> list[dict]:
    """第二层：WFA 窗口一致性过滤。

    将候选参数写入嵌套配置后运行完整 WFA 流水线，
    由 WFA 内部的逐窗口优化+OOS评估生成 WFE 和逐窗口 Sharpe。

    要求：
    - WFE ≥ min_wfe（OOS 保持了 IS 至少 60% 的收益能力）
    - 每个 WFA 窗口的 OOS Sharpe ≥ min_per_window_sharpe
    """
    passed: list[dict] = []
    for trial in trials:
        try:
            cfg = apply_params(config, trial["params"])
            wf_result = run_walk_forward(
                [], cfg, data, wf_config, n_jobs=4,
            )
            if wf_result.wfe < min_wfe:
                continue

            # 检查每窗口 OOS Sharpe
            window_sharpes = [
                w.get("oos_sharpe", -999)
                for w in wf_result.window_results
            ]
            if all(s >= min_per_window_sharpe for s in window_sharpes):
                trial["_wfe"] = wf_result.wfe
                trial["_window_sharpes"] = window_sharpes
                trial["_wf_result"] = wf_result
                passed.append(trial)
        except Exception:
            continue

    return passed


# ---------------------------------------------------------------------------
# 第三层：参数稳定性
# ---------------------------------------------------------------------------

def _layer3_param_stability(
    trials: list[dict],
    min_stability: float = 0.6,
) -> list[dict]:
    """第三层：参数稳定性过滤。

    使用 WFA 结果中的跨窗口最优参数计算变异系数（CV），
    稳定性 = 1 - mean(CV)，钳制在 [0, 1]。
    """
    passed: list[dict] = []
    for trial in trials:
        wf_result = trial.get("_wf_result")
        if wf_result is None:
            continue
        stability = wf_result.param_stability
        if stability >= min_stability:
            trial["_stability"] = stability
            passed.append(trial)

    return passed


# ---------------------------------------------------------------------------
# 第四层：DSR 显著性
# ---------------------------------------------------------------------------

def _layer4_dsr_significance(
    trials: list[dict],
    max_pvalue: float = 0.05,
) -> list[dict]:
    """第四层：DSR（缩减夏普比率）统计显著性过滤。

    要求 DSR p-value ≤ max_pvalue，排除大概率是
    多重测试运气好的候选。
    """
    passed: list[dict] = []
    for trial in trials:
        wf_result = trial.get("_wf_result")
        if wf_result is None:
            continue
        if wf_result.dsr_pvalue <= max_pvalue:
            trial["_dsr"] = wf_result.dsr
            trial["_dsr_pvalue"] = wf_result.dsr_pvalue
            passed.append(trial)

    return passed


# ---------------------------------------------------------------------------
# 组合四层过滤器
# ---------------------------------------------------------------------------


def apply_four_layer_filter(
    trials: list[dict],
    data: dict[str, np.ndarray],
    config: dict,
    validate_data: dict[str, np.ndarray],
    wf_config: WalkForwardConfig | None = None,
    gate_layer1: bool = True,
    gate_layer2: bool = True,
    gate_layer3: bool = True,
    gate_layer4: bool = True,
) -> list[dict]:
    """串联执行四层反过拟合过滤器。

    按严格度递增排列，前一层通过才进入下一层。
    可通过 gate_layer* 参数跳过特定层。

    参数:
        trials:         候选参数列表，每项含 ``params`` 键。
        data:           完整数据集字典。
        config:         基准配置字典。
        validate_data:  OOS 验证数据。
        wf_config:      WFA 配置（默认 5年/1年/1年 窗口）。
        gate_layer1-4:  是否启用对应层。

    返回:
        list[dict]: 通过全部四层的候选列表（附加 ``_wfe``、``_stability``、``_dsr`` 等内部字段）。
    """
    if wf_config is None:
        wf_config = WalkForwardConfig(train_years=5, test_years=1, step_years=1)

    result = list(trials)

    if gate_layer1:
        print(f"[Filter] Layer 1 (OOS gate): {len(result)} candidates", file=sys.stderr)
        result = _layer1_oos_gate(result, data, config, validate_data)
        print(f"[Filter] Layer 1 passed: {len(result)}", file=sys.stderr)

    if gate_layer2:
        print(f"[Filter] Layer 2 (WFA consistency): {len(result)} candidates", file=sys.stderr)
        result = _layer2_wfa_consistency(result, data, config, wf_config)
        print(f"[Filter] Layer 2 passed: {len(result)}", file=sys.stderr)

    if gate_layer3:
        print(f"[Filter] Layer 3 (Param stability): {len(result)} candidates", file=sys.stderr)
        result = _layer3_param_stability(result)
        print(f"[Filter] Layer 3 passed: {len(result)}", file=sys.stderr)

    if gate_layer4:
        print(f"[Filter] Layer 4 (DSR significance): {len(result)} candidates", file=sys.stderr)
        result = _layer4_dsr_significance(result)
        print(f"[Filter] Layer 4 passed: {len(result)}", file=sys.stderr)

    return result


# ---------------------------------------------------------------------------
# 多样性聚类选优
# ---------------------------------------------------------------------------


def select_diverse_candidates(
    trials: list[dict],
    n_candidates: int = 8,
    param_keys: list[str] | None = None,
    sort_key: str = "oos_sharpe",
) -> list[dict]:
    """通过层次聚类选择多样性最高的 n_candidates 个候选。

    在过滤后的候选池中，使用 Ward 层次聚类对标准化参数向量
    进行聚类，每簇选 sort_key 最高的代表，确保最终输出是
    "结构不同但都通过反过拟合"的参数组。

    参数:
        trials:       通过反过拟合过滤的候选列表。
        n_candidates:  目标候选数。
        param_keys:    用于聚类的参数键列表（None = 自动提取）。
        sort_key:      每簇内排序键（默认按 OOS Sharpe 降序选最优）。

    返回:
        list[dict]: 至多 n_candidates 个多样性候选，按 sort_key 降序排列。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    if not trials:
        return []

    if len(trials) <= n_candidates:
        # 不足目标数，全部返回
        sorted_trials = sorted(trials, key=lambda t: t.get(sort_key, -999), reverse=True)
        return sorted_trials

    # 自动提取参数键
    if param_keys is None:
        param_keys = _extract_param_keys(trials)

    # 构建标准化参数矩阵
    X = _build_param_matrix(trials, param_keys)

    if X.shape[0] < 2 or X.shape[1] < 1:
        return sorted(trials, key=lambda t: t.get(sort_key, -999), reverse=True)[:n_candidates]

    # 层次聚类
    Z = linkage(X, method="ward")
    # 切到 n_candidates 簇
    clusters = fcluster(Z, t=n_candidates, criterion="maxclust")

    # 每簇选最优代表
    cluster_best: dict[int, dict] = {}
    for i, trial in enumerate(trials):
        cid = int(clusters[i])
        score = trial.get(sort_key, -999)
        if cid not in cluster_best or score > cluster_best[cid].get(sort_key, -999):
            cluster_best[cid] = trial

    candidates = list(cluster_best.values())
    candidates.sort(key=lambda t: t.get(sort_key, -999), reverse=True)

    return candidates[:n_candidates]


def _extract_param_keys(trials: list[dict]) -> list[str]:
    """从 trials 中提取通用参数键。"""
    keys: set[str] = set()
    for t in trials:
        params = t.get("params", {})
        keys.update(params.keys())
    return sorted(keys)


def _build_param_matrix(
    trials: list[dict],
    param_keys: list[str],
) -> np.ndarray:
    """构建标准化参数矩阵用于聚类。"""
    n = len(trials)
    d = len(param_keys)
    X = np.zeros((n, d))

    for i, trial in enumerate(trials):
        params = trial.get("params", {})
        for j, key in enumerate(param_keys):
            X[i, j] = float(params.get(key, 0.0))

    # Z-score 标准化
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=1)
    std[std < 1e-10] = 1.0  # 避免除零
    X = (X - mean) / std

    return X


# ---------------------------------------------------------------------------
# 留存期自动验证
# ---------------------------------------------------------------------------


def run_holdout_validation(
    candidates: list[dict],
    holdout_data: dict[str, np.ndarray],
    config: dict,
    min_return: float = 0.0,
    max_dd: float = 30.0,
    min_sharpe: float = 0.0,
    min_pf: float = 1.05,
) -> list[dict]:
    """在留存期数据上自动验证候选参数。

    仅返回通过全部门控的候选，附加 ``holdout_sharpe``、
    ``holdout_return``、``holdout_dd`` 等字段。

    参数:
        candidates:   待验证候选列表。
        holdout_data: 留存期数据集（如 2024-2025）。
        config:       基准配置字典。
        min_return:   最低总收益率%。
        max_dd:       最高最大回撤%。
        min_sharpe:   最低 Sharpe 比率。
        min_pf:       最低盈亏比。

    返回:
        list[dict]: 通过留存验证的候选列表。
    """
    from src.backtest import run_backtest
    from src.reporting import compute_summary
    from src.strategy import generate_signals
    from src.indicators import calc_atr, calc_psar, calc_macd

    passed: list[dict] = []
    for trial in candidates:
        try:
            cfg = apply_params(config, trial["params"])

            atr_short = calc_atr(
                holdout_data["high"], holdout_data["low"],
                holdout_data["close"], int(cfg["atr"]["short_period"]),
            )
            atr_long = calc_atr(
                holdout_data["high"], holdout_data["low"],
                holdout_data["close"], int(cfg["atr"]["long_period"]),
            )
            psar_arr = calc_psar(
                holdout_data["high"], holdout_data["low"],
                float(cfg["psar"]["step"]),
                float(cfg["psar"]["maximum"]),
            )
            macd_line, signal_line, histogram = calc_macd(
                holdout_data["close"],
                int(cfg["macd"]["fast"]),
                int(cfg["macd"]["slow"]),
                int(cfg["macd"]["signal"]),
            )
            signals = generate_signals(
                holdout_data["high"],
                holdout_data["low"],
                holdout_data["close"],
                psar_arr,
                histogram,
                atr_short,
                atr_long,
                cfg,
            )
            result = run_backtest(holdout_data, signals, cfg)
            summary = compute_summary(result)

            holdout_return = summary.get("total_return_pct", -999)
            holdout_dd = summary.get("max_drawdown_pct", 999)
            holdout_sharpe = summary.get("sharpe_ratio", -999)
            holdout_pf = summary.get("profit_factor", 0)

            if (holdout_return > min_return and
                holdout_dd <= max_dd and
                holdout_sharpe >= min_sharpe and
                holdout_pf >= min_pf):
                trial["holdout_return"] = holdout_return
                trial["holdout_dd"] = holdout_dd
                trial["holdout_sharpe"] = holdout_sharpe
                trial["holdout_pf"] = holdout_pf
                trial["holdout_trades"] = summary.get("total_trades", 0)
                passed.append(trial)
        except Exception:
            continue

    return passed


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
