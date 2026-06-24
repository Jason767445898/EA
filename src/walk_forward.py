"""
步行前进分析模块 — 防过拟合验证。

通过时间序列交叉验证评估策略在样本外（OOS）数据上的稳健性：
将完整历史数据划分为多个滚动训练/测试窗口，对比样本内（IS）
和样本外表现，计算步行前进效率（Walk-Forward Efficiency, WFE）。

WFE 反映策略参数在未知数据上的泛化能力：
    - WFE ≈ 1.0  → 样本内外表现一致，无过拟合
    - WFE < 0.5   → 可能存在过拟合，OOS 表现显著差于 IS
    - WFE > 1.5   → OOS 反而优于 IS，可能是窗口数量不足或数据特性变化

用法:
    base_config = load_config("config/default.yaml")
    specs = create_param_specs()
    wf_config = WalkForwardConfig(train_years=5, test_years=1, step_years=1)
    result = run_walk_forward(specs, base_config, full_data, wf_config)
    print_walk_forward_report(result)
    save_walk_forward_csv(result, "output/walk_forward.csv")

WFE 计算示例（手动）:
    假设 3 个窗口，IS 年化收益率分别为 [12%, 8%, 15%]，
    OOS 年化收益率分别为 [10%, 6%, 14%]，则：
        WFE = mean([10, 6, 14]) / mean([12, 8, 15])
            = 10.0 / 11.67 ≈ 0.857

    含义：OOS 保持了 IS 约 85.7% 的收益能力，策略泛化较好。
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np

from src.data_loader import filter_dates
from src.optimizer import (
    ParamSpec,
    evaluate_trial,
    score_trial,
    validate_trial_params,
)


# ---------------------------------------------------------------------------
# 步行前进配置数据类
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardConfig:
    """步行前进分析的配置参数。

    控制时间窗口划分策略和最低质量门控。

    属性:
        train_years:           训练窗口年数（默认5年）。
        test_years:            测试窗口年数（默认1年）。
        step_years:            每次滑动前进的年数（默认1年）。
                               设为 ``test_years`` 可使测试窗口不重叠。
        min_trades_per_window: 窗口最少交易笔数门控 —
                               低于此值的窗口将被跳过（默认10笔）。
        fitness_fn:            适应度函数选择 —
                               ``"composite"``（Calmar+Sharpe），``"sharpe"``，或 ``"calmar"``。
    """

    train_years: int = 5
    test_years: int = 1
    step_years: int = 1
    min_trades_per_window: int = 10
    fitness_fn: str = "composite"
    window_trials: int = 80
    optimize_tiers: tuple[int, ...] = (1,)
    random_seed: int = 42
    verbose: bool = False


# ---------------------------------------------------------------------------
# 步行前进结果数据类
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardResult:
    """完整的步行前进分析结果。

    属性:
        window_results:        逐窗口结果列表，每项包含：
                               ``is_sharpe``, ``oos_sharpe``, ``oos_return_pct``,
                               ``is_return_pct``, ``best_params``, ``n_trades``,
                               ``train_start``, ``train_end``, ``test_start``, ``test_end``。
        wfe:                   步行前进效率 — OOS 平均收益率 / IS 平均收益率，
                               钳制在 [0, 10] 区间。
        oos_sharpe_mean:       所有窗口 OOS 夏普比率的均值。
        oos_sharpe_std:        所有窗口 OOS 夏普比率的标准差。
        is_sharpe_mean:        所有窗口 IS 夏普比率的均值。
        param_stability:       参数稳定性评分（0~1），
                               衡量不同窗口间最优参数的变异程度。
                               Task 5 将实现完整计算，当前默认为 0.0。
        param_stability_warning: 若参数稳定性低于阈值则为 True。
        dsr:                   缩减夏普比率（Deflated Sharpe Ratio），
                               考虑多重测试后的真实显著性。当前默认为 0.0。
        dsr_pvalue:            DSR 的 p 值，当前默认为 1.0。
    """

    window_results: list[dict] = field(default_factory=list)
    wfe: float = 0.0
    oos_sharpe_mean: float = 0.0
    oos_sharpe_std: float = 0.0
    is_sharpe_mean: float = 0.0
    param_stability: float = 0.0
    param_stability_warning: bool = False
    dsr: float = 0.0
    dsr_pvalue: float = 1.0
    psr: float = 0.0
    oos_sharpe_ci_lower: float = 0.0
    oos_sharpe_ci_upper: float = 0.0
    sharpe_trend_slope: float = 0.0


# ---------------------------------------------------------------------------
# 窗口生成 — 日期切片法
# ---------------------------------------------------------------------------


def generate_windows(
    data: dict[str, np.ndarray],
    wf_config: WalkForwardConfig,
) -> list[tuple[dict, dict]]:
    """按日期生成滚动（训练数据, 测试数据）窗口对。

    使用 ``np.timedelta64`` 进行年份偏移，通过 :func:`filter_dates`
    切片数据，确保训练窗口和测试窗口不重叠且按 ``step_years`` 滑动。

    算法:
        1. 确定数据集的起止日期（``data["date"]`` 的首尾元素）。
        2. 第一个测试窗口从 ``data_start + train_years`` 年处开始。
        3. 每次迭代，测试窗口向前滑动 ``step_years`` 年；
           训练窗口为测试窗口之前的 ``train_years`` 年数据。
        4. 验证训练窗口至少为测试窗口的 2 倍 K 线数
           （确保训练数据足够统计可靠）。
        5. 若测试数据为空或 K 线数为 0，跳过该窗口。

    参数:
        data:       完整数据集字典，包含 ``"date"`` / ``"open"`` /
                    ``"high"`` / ``"low"`` / ``"close"`` 键。
        wf_config:  :class:`WalkForwardConfig` 窗口划分参数。

    返回:
        list[tuple[dict, dict]]: (train_data, test_data) 对列表。
                                 若无有效窗口则返回空列表。

    示例:
        >>> wf_cfg = WalkForwardConfig(train_years=5, test_years=1, step_years=1)
        >>> windows = generate_windows(full_data, wf_cfg)
        >>> len(windows)  # 10年数据 → ~5个窗口 (5+1=6年, 剩4年→4步)
        4
    """
    dates = data["date"]
    if len(dates) == 0:
        return []

    # ── 数据集起止日期（天精度，用于窗口边界计算） ────────────
    data_start = dates[0].astype("datetime64[D]")
    data_end = dates[-1].astype("datetime64[D]")

    # 年份偏移量 — 使用近似天数避免 numpy timedelta64[Y] 与
    # datetime64[D] 之间的类型转换错误
    train_td = np.timedelta64(int(wf_config.train_years * 365), "D")
    test_td = np.timedelta64(int(wf_config.test_years * 365), "D")
    step_td = np.timedelta64(int(wf_config.step_years * 365), "D")

    # ── 第一个测试窗口起始 = data_start + train_years ─────────
    first_test_start = data_start + train_td

    windows: list[tuple[dict, dict]] = []
    current_test_start = first_test_start

    while current_test_start + test_td <= data_end:
        # ── 构造日期字符串 ───────────────────────────────────
        test_start_str = _dt64_to_date_str(current_test_start)
        test_end_str = _dt64_to_date_str(current_test_start + test_td - np.timedelta64(1, "D"))

        train_start_str = _dt64_to_date_str(current_test_start - train_td)
        train_end_str = _dt64_to_date_str(current_test_start - np.timedelta64(1, "D"))

        # ── 切片数据 ──────────────────────────────────────────
        train_data = filter_dates(data, train_start_str, train_end_str)
        test_data = filter_dates(data, test_start_str, test_end_str)

        # ── 质量门控 ──────────────────────────────────────────
        if len(test_data["date"]) == 0:
            current_test_start += step_td
            continue

        if len(train_data["date"]) == 0:
            current_test_start += step_td
            continue

        # ── 训练集至少为测试集的2倍K线数 ──────────────────────
        if len(train_data["date"]) < 2 * len(test_data["date"]):
            current_test_start += step_td
            continue

        windows.append((train_data, test_data))

        # ── 滑动前进 ──────────────────────────────────────────
        current_test_start += step_td

    return windows


# ---------------------------------------------------------------------------
# 步行前进执行 — 基准线评估
# ---------------------------------------------------------------------------


def _optimize_window_params(
    specs: list[ParamSpec],
    base_config: dict,
    train_data: dict[str, np.ndarray],
    wf_config: WalkForwardConfig,
    window_index: int,
) -> dict | None:
    """在单个训练窗口内重新优化参数并返回最佳评估。"""
    target_specs = [s for s in specs if s.tier in set(wf_config.optimize_tiers)]
    default_params = _base_config_to_flat_params(base_config)

    candidates: list[dict[str, float]] = []
    rng = np.random.default_rng(wf_config.random_seed + window_index)
    max_attempts = max(100, wf_config.window_trials * 20)
    attempts = 0
    seen: set[tuple[tuple[str, float], ...]] = set()
    while len(candidates) < max(wf_config.window_trials, 1) and attempts < max_attempts:
        attempts += 1
        params = _sample_params(target_specs, rng)
        signature = tuple(sorted(params.items()))
        if signature in seen:
            continue
        seen.add(signature)
        if validate_trial_params(params):
            candidates.append(params)

    candidates.append({
        key: value
        for key, value in default_params.items()
        if any(key == spec.name for spec in specs)
    })

    best_eval: dict | None = None
    best_fitness = -1e18
    for params in candidates:
        eval_result = evaluate_trial(params, base_config, train_data)
        fitness = score_trial(eval_result, wf_config.fitness_fn)
        if "error" not in eval_result and fitness > best_fitness:
            best_fitness = fitness
            eval_result["fitness"] = fitness
            best_eval = eval_result

    return best_eval


def _sample_params(specs: list[ParamSpec], rng: np.random.Generator) -> dict[str, float]:
    """按ParamSpec直接随机采样一组参数，避免生成巨大笛卡尔网格。"""
    params: dict[str, float] = {}
    for spec in specs:
        if spec.kind == "int":
            low = int(spec.low)
            high = int(spec.high)
            params[spec.name] = int(rng.integers(low, high + 1))
        else:
            steps = int(round((spec.high - spec.low) / spec.step))
            idx = int(rng.integers(0, steps + 1))
            value = spec.low + idx * spec.step
            step_str = str(spec.step)
            decimals = len(step_str.split(".")[1]) if "." in step_str else 0
            params[spec.name] = round(value, decimals)
    return params


def run_walk_forward(
    specs: list[ParamSpec],
    base_config: dict,
    data: dict[str, np.ndarray],
    wf_config: WalkForwardConfig,
    n_jobs: int = 4,
) -> WalkForwardResult:
    """执行完整的步行前进分析。

    工作流程:
        1. 调用 :func:`generate_windows` 生成 (train, test) 窗口对。
        2. 每个训练窗口独立采样参数组合并选择IS适应度最高者。
        3. 用该窗口最佳参数在后续测试窗口执行OOS验证。
        4. 聚合所有窗口结果，计算 WFE、OOS 夏普均值/标准差、
           IS 夏普均值。

    参数:
        specs:        :func:`create_param_specs` 返回的参数规格列表。
                      当前未用于逐窗口优化，仅为未来 Task 4 预留。
        base_config:  基准嵌套配置字典（来自 YAML 文件）。
        data:         完整数据集字典（已加载全部数据，由内部按窗口切片）。
        wf_config:    :class:`WalkForwardConfig` 窗口划分与门控参数。
        n_jobs:       并行工作进程数（当前基准线模式为顺序执行，
                      该参数为未来并行优化预留）。

    返回:
        :class:`WalkForwardResult`: 包含逐窗口结果和汇总统计的完整结果对象。
    """
    # ── 1. 生成窗口 ───────────────────────────────────────────
    windows = generate_windows(data, wf_config)

    if not windows:
        return WalkForwardResult()

    # ── 2. 逐窗口优化 + OOS评估 ─────────────────────────────
    window_results: list[dict] = []

    for idx, (train_data, test_data) in enumerate(windows):
        if wf_config.verbose:
            print(
                f"[Walk-Forward] 窗口 {idx + 1}/{len(windows)}: "
                f"训练 {len(train_data['date'])} 根, 测试 {len(test_data['date'])} 根, "
                f"采样 {wf_config.window_trials} 组参数",
                flush=True,
            )
        train_eval = _optimize_window_params(
            specs, base_config, train_data, wf_config, idx,
        )
        if train_eval is None or "error" in train_eval:
            continue

        best_params = train_eval["params"]
        test_eval = evaluate_trial(best_params, base_config, test_data)
        if "error" in test_eval:
            continue

        # ── 提取指标 ──────────────────────────────────────
        train_summary = train_eval["summary"]
        test_summary = test_eval["summary"]

        is_sharpe = train_summary.get("sharpe_ratio", 0.0)
        oos_sharpe = test_summary.get("sharpe_ratio", 0.0)
        is_return_pct = train_summary.get("total_return_pct", 0.0)
        oos_return_pct = test_summary.get("total_return_pct", 0.0)
        n_trades = test_summary.get("total_trades", 0)

        # ── 交易笔数门控 ──────────────────────────────────
        if n_trades < wf_config.min_trades_per_window:
            continue

        # ── 记录日期范围 ───────────────────────────────────
        train_dates = train_data["date"]
        test_dates = test_data["date"]
        train_start_str = _dt64_to_date_str(train_dates[0]) if len(train_dates) > 0 else ""
        train_end_str = _dt64_to_date_str(train_dates[-1]) if len(train_dates) > 0 else ""
        test_start_str = _dt64_to_date_str(test_dates[0]) if len(test_dates) > 0 else ""
        test_end_str = _dt64_to_date_str(test_dates[-1]) if len(test_dates) > 0 else ""

        window_results.append({
            "window": idx + 1,
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
            "is_return_pct": is_return_pct,
            "oos_return_pct": oos_return_pct,
            "n_trades": n_trades,
            "best_fitness": train_eval.get("fitness", 0.0),
            "best_params": best_params,
            "train_start": train_start_str,
            "train_end": train_end_str,
            "test_start": test_start_str,
            "test_end": test_end_str,
        })

    # ── 4. 聚合统计 ───────────────────────────────────────────
    if not window_results:
        return WalkForwardResult()

    is_returns = [w["is_return_pct"] for w in window_results]
    oos_returns = [w["oos_return_pct"] for w in window_results]
    oos_sharpes = [w["oos_sharpe"] for w in window_results]
    is_sharpes = [w["is_sharpe"] for w in window_results]

    wfe = _compute_wfe(is_returns, oos_returns)
    oos_sharpe_mean = float(np.mean(oos_sharpes))
    oos_sharpe_std = float(np.std(oos_sharpes, ddof=1)) if len(oos_sharpes) > 1 else 0.0
    is_sharpe_mean = float(np.mean(is_sharpes))

    dsr, dsr_pval = compute_dsr(
        oos_sharpes,
        n_trials=max(2, len(window_results) * max(1, wf_config.window_trials)),
    )
    stability, warn = compute_parameter_stability(window_results)
    psr, _ = compute_psr(oos_sharpes, benchmark=0.0)
    ci_lower, ci_upper = bootstrap_confidence_interval(oos_sharpes)
    trend = compute_sharpe_trend(oos_sharpes)

    return WalkForwardResult(
        window_results=window_results,
        wfe=wfe,
        oos_sharpe_mean=oos_sharpe_mean,
        oos_sharpe_std=oos_sharpe_std,
        is_sharpe_mean=is_sharpe_mean,
        param_stability=stability,
        param_stability_warning=warn,
        dsr=dsr,
        dsr_pvalue=dsr_pval,
        psr=psr,
        oos_sharpe_ci_lower=ci_lower,
        oos_sharpe_ci_upper=ci_upper,
        sharpe_trend_slope=trend,
    )


# ---------------------------------------------------------------------------
# 步行前进效率 (WFE) 计算
# ---------------------------------------------------------------------------


def _compute_wfe(is_returns: list[float], oos_returns: list[float]) -> float:
    """计算步行前进效率 (Walk-Forward Efficiency)。

    WFE = mean(OOS 收益率%) / mean(IS 收益率%)，钳制在 [0, 10] 区间。

    解释:
        - WFE ≈ 1.0  → IS 和 OOS 表现一致，策略泛化良好。
        - WFE < 0.5   → OOS 显著弱于 IS，可能存在过拟合。
        - WFE > 1.5   → OOS 优于 IS，可能窗口数不足或市场结构变化。
        - WFE = 0.0   → IS 平均收益接近零或为负，无法评估。

    参数:
        is_returns:  各窗口 IS（样本内）收益率百分比列表。
        oos_returns: 各窗口 OOS（样本外）收益率百分比列表。

    返回:
        float: 钳制在 [0.0, 10.0] 区间的 WFE 值。
               若 IS 平均收益接近于 0，返回 0.0。

    示例:
        >>> _compute_wfe([12.0, 8.0, 15.0], [10.0, 6.0, 14.0])
        0.857...
    """
    if not is_returns or not oos_returns:
        return 0.0

    mean_is = float(np.mean(is_returns))
    mean_oos = float(np.mean(oos_returns))

    # ── 避免除零 ──────────────────────────────────────────────
    if abs(mean_is) < 1e-8:
        return 0.0

    wfe = mean_oos / mean_is
    return max(0.0, min(10.0, wfe))


# ---------------------------------------------------------------------------
# 参数稳定性评分
# ---------------------------------------------------------------------------


def compute_parameter_stability(
    window_results: list[dict],
) -> tuple[float, bool]:
    """计算跨窗口的参数稳定性评分（基于变异系数）。

    对各参数的跨窗口最优值计算变异系数（CV = σ/μ），
    稳定性 = 1 - mean(CV)，钳制在 [0, 1]。
    若稳定性 < 0.6，返回警告。

    解释:
        - ≥ 0.8 → 参数稳定，策略对不同时段鲁棒。
        - 0.6~0.8 → 中等，部分参数对时段敏感。
        - < 0.6 → 不稳定，参数是"刀锋边缘"——微小变化导致剧烈波动。

    参数:
        window_results: 步行前进各窗口的结果列表（需包含 ``best_params`` 键）。

    返回:
        tuple[float, bool]: (稳定性评分, 是否需要警告)。
    """
    if not window_results:
        return 0.0, False

    param_values: dict[str, list[float]] = {}
    for wr in window_results:
        params = wr.get("best_params", {})
        for key, val in params.items():
            if isinstance(val, (int, float)):
                param_values.setdefault(key, []).append(float(val))

    if not param_values:
        return 0.0, False

    cvs: list[float] = []
    for values in param_values.values():
        if len(values) < 2:
            continue
        mu = np.mean(values)
        if abs(mu) < 1e-8:
            cvs.append(0.0)
        else:
            sigma = np.std(values, ddof=1)
            cvs.append(sigma / abs(mu))

    if not cvs:
        return 1.0, False

    mean_cv = float(np.mean(cvs))
    stability = max(0.0, min(1.0, 1.0 - mean_cv))
    warning = stability < 0.6
    return stability, warning


# ---------------------------------------------------------------------------
# 缩减夏普比率 (DSR) — 多重测试选择偏差校正
# ---------------------------------------------------------------------------


def compute_dsr(
    oos_sharpes: list[float],
    n_trials: int,
    is_sharpes: list[float] | None = None,
) -> tuple[float, float]:
    """计算缩减夏普比率 (Deflated Sharpe Ratio)。

    基于 López de Prado & Bailey (2014) 的方法：
    在多次试验的选择偏差下，对观察到的夏普比率进行统计显著性检验。

    DSR = Prob[真实Sharpe > E[max Sharpe | N次试验, 零假设下]]

    参数:
        oos_sharpes: 各窗口的样本外夏普比率列表。
        n_trials:    优化过程中测试的参数组合总数（试验次数）。
        is_sharpes:  各窗口的样本内夏普比率列表（可选，用于计算方差）。

    返回:
        tuple[float, float]: (DSR值, p值)。
            - DSR > 0.5 且 p < 0.05 → 统计显著（策略的表现不太可能是纯运气）。
            - DSR < 0.5 → 策略未能击败多次试验的期望最大值。
    """
    if not oos_sharpes or n_trials <= 1:
        return 0.0, 1.0

    n = len(oos_sharpes)
    mean_sharpe = float(np.mean(oos_sharpes))
    std_sharpe = float(np.std(oos_sharpes, ddof=1)) if n > 1 else 1e-8

    # ── 零假设下多次试验的最大夏普比率期望值 ──────────────
    # E[max] ≈ sqrt(2 * ln(N))  (极值理论)
    # 方差修正: Var[max] ≈ 1  (渐进)
    expected_max = np.sqrt(2.0 * np.log(max(n_trials, 2)))

    # ── 非正态性调整：偏度和峰度 ──────────────────────────
    # Sharpe 的方差受收益分布非正态性影响 (Lo, 2002)
    if n >= 3:
        from scipy import stats as sp_stats

        skew = float(sp_stats.skew(oos_sharpes))
        kurt = float(sp_stats.kurtosis(oos_sharpes, fisher=True))
        # 调整后的标准差
        adj_factor = (
            1.0
            + (skew / 6.0) * (2.0 * mean_sharpe)
            - ((kurt - 3.0) / 24.0) * (mean_sharpe**2)
        )
        std_adj = std_sharpe * max(abs(adj_factor), 0.5)
    else:
        std_adj = std_sharpe

    # ── DSR 计算 ──────────────────────────────────────────
    # DSR = Φ((SR * sqrt(n-1) - E[max]) / sqrt(Var[max]))
    # 简化：使用标准正态 CDF
    z_stat = (mean_sharpe * np.sqrt(max(n - 1, 1)) - expected_max) / max(std_adj, 1e-8)

    # 标准正态 CDF
    from math import erf, sqrt as m_sqrt

    dsr = 0.5 * (1.0 + erf(z_stat / m_sqrt(2.0)))
    # p-value = 1 - dsr (单尾)
    pvalue = 1.0 - dsr

    return max(0.0, min(1.0, dsr)), max(0.0, min(1.0, pvalue))


def compute_psr(
    oos_sharpes: list[float],
    benchmark: float = 0.0,
) -> tuple[float, float]:
    """计算概率夏普比率 (Probabilistic Sharpe Ratio)。

    回答：**单个策略**的真实 Sharpe 超过 benchmark 的概率是多少？
    与 DSR 不同，PSR 不假设在多个候选策略中挑选，适用于 WFA 单策略验证。

    PSR = Φ((SR - benchmark) / std_err)

    参数:
        oos_sharpes: 各窗口 OOS Sharpe 列表。
        benchmark:   基准 Sharpe（默认 0.0，即测试策略是否显著盈利）。

    返回:
        tuple[float, float]: (PSR值, 基准以下概率)。
            PSR > 0.95 → 95% 置信度策略真实 Sharpe > benchmark。
    """
    if not oos_sharpes:
        return 0.0, 1.0
    n = len(oos_sharpes)
    if n < 2:
        return 0.5, 0.5
    mean_sr = float(np.mean(oos_sharpes))
    std_sr = float(np.std(oos_sharpes, ddof=1))
    if std_sr < 1e-8:
        std_sr = 1e-8
    se = std_sr / np.sqrt(n)
    z = (mean_sr - benchmark) / se
    from math import erf, sqrt as m_sqrt

    psr = 0.5 * (1.0 + erf(z / m_sqrt(2.0)))
    return max(0.0, min(1.0, psr)), max(0.0, min(1.0, 1.0 - psr))


def bootstrap_confidence_interval(
    oos_sharpes: list[float],
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap 法计算 Sharpe 均值的置信区间。

    从 OOS Sharpe 值中有放回地重抽样 n_bootstrap 次，
    每次计算均值，取百分位数作为置信区间。

    参数:
        oos_sharpes: 各窗口 OOS Sharpe 列表。
        n_bootstrap:  Bootstrap 重抽样次数。
        ci_level:    置信水平（默认 0.95 → 95% CI）。
        seed:        随机种子。

    返回:
        tuple[float, float]: (下界, 上界)。
    """
    if not oos_sharpes or len(oos_sharpes) < 2:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.array(oos_sharpes, dtype=np.float64)
    n = len(arr)
    means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = float(np.mean(sample))
    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.quantile(means, alpha))
    upper = float(np.quantile(means, 1.0 - alpha))
    return lower, upper


def compute_sharpe_trend(
    oos_sharpes: list[float],
) -> float:
    """计算 OOS Sharpe 随时间的线性回归斜率。

    正值 → 策略在改善。负值 → 策略在衰减。接近零 → 保持稳定。

    参数:
        oos_sharpes: 按时间顺序排列的各窗口 OOS Sharpe 列表。

    返回:
        float: 每个窗口的 Sharpe 变化率（斜率 / 窗口）。
    """
    if not oos_sharpes or len(oos_sharpes) < 3:
        return 0.0
    x = np.arange(len(oos_sharpes), dtype=np.float64)
    y = np.array(oos_sharpes, dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2))
    return slope


# ---------------------------------------------------------------------------
# 报告输出
# ---------------------------------------------------------------------------


def print_walk_forward_report(
    result: WalkForwardResult,
    top_n: int = 10,
) -> None:
    """将步行前进分析结果以格式化表格输出到 stdout。

    输出内容:
        - 逐窗口明细表：窗口编号、IS Sharpe、OOS Sharpe、
          OOS 收益率%、交易笔数、测试区间。
        - 汇总统计：WFE、OOS Sharpe 均值±标准差、IS Sharpe 均值、
          参数稳定性、DSR（若已计算）。

    参数:
        result: :class:`WalkForwardResult` 分析结果对象。
        top_n:  最多展示的窗口数（默认10，-1 表示全部）。
    """
    wr = result.window_results

    # ── 汇总统计 ───────────────────────────────────────────────
    print()
    print("=" * 78)
    print("  步行前进分析报告 (Walk-Forward Analysis Report)")
    print("=" * 78)
    print()

    if not wr:
        print("  [无有效窗口] — 数据集长度不足以生成任何满足条件的窗口。")
        print()
        return

    print(f"  有效窗口数:           {len(wr)}")
    print(f"  步行前进效率 (WFE):    {result.wfe:.4f}")
    print(f"  OOS Sharpe 均值:       {result.oos_sharpe_mean:.4f} ± {result.oos_sharpe_std:.4f}")
    print(f"  IS  Sharpe 均值:       {result.is_sharpe_mean:.4f}")
    print()

    if result.param_stability > 0:
        print(f"  参数稳定性:            {result.param_stability:.4f}"
              f"{' ⚠️ 稳定性不足' if result.param_stability_warning else ''}")
        print()

    if result.dsr > 0:
        print(f"  缩减夏普比率 (DSR):    {result.dsr:.4f}  (p={result.dsr_pvalue:.4f})")
        print()

    # ── 逐窗口明细表 ───────────────────────────────────────────
    print("-" * 78)
    header = (
        f"{'窗口':>4}  {'IS Sharpe':>9}  {'OOS Sharpe':>10}  "
        f"{'OOS 收益%':>9}  {'交易数':>6}  {'测试区间'}"
    )
    print(header)
    print("-" * 78)

    display = wr if top_n < 0 else wr[:top_n]

    for w in display:
        test_range = f"{w.get('test_start', '?')} ~ {w.get('test_end', '?')}"
        print(
            f"{w['window']:>4}  "
            f"{w['is_sharpe']:>9.4f}  "
            f"{w['oos_sharpe']:>10.4f}  "
            f"{w['oos_return_pct']:>9.2f}  "
            f"{w['n_trades']:>6}  "
            f"{test_range}"
        )

    if top_n > 0 and len(wr) > top_n:
        print(f"  ... 还有 {len(wr) - top_n} 个窗口未显示")

    print("-" * 78)
    print()

    # ── WFE 解读 ───────────────────────────────────────────────
    if result.wfe >= 0.8:
        print("  ✅ WFE ≥ 0.8 — OOS 保持了 IS 80% 以上的收益能力，策略泛化良好。")
    elif result.wfe >= 0.5:
        print("  ⚠️  WFE 在 0.5~0.8 之间 — 策略有一定泛化能力，但存在衰减，建议关注。")
    elif result.wfe > 0:
        print("  ❌ WFE < 0.5 — OOS 表现显著弱于 IS，可能存在过拟合，需重新审视参数。")
    else:
        print("  ❓ WFE = 0 — IS 平均收益接近零，无法评估泛化能力。")

    print()
    print("  📊 统计检验:")
    psr_icon = "✅" if result.psr > 0.95 else "⚠️"
    print(f"  PSR(Benchmark=0): {result.psr:.4f}  {psr_icon}",
          f"{'→ 95%+置信策略真实Sharpe>0' if result.psr > 0.95 else ''}")
    print(f"  Bootstrap 95%CI: [{result.oos_sharpe_ci_lower:.2f}, {result.oos_sharpe_ci_upper:.2f}]")
    trend_icon = "📈" if result.sharpe_trend_slope > 0 else "📉"
    print(f"  Sharpe 趋势(每窗口): {result.sharpe_trend_slope:+.3f} {trend_icon}")
    print()
    print("=" * 78)
    print()


def save_walk_forward_csv(
    result: WalkForwardResult,
    filepath: str,
) -> None:
    """将步行前进逐窗口结果保存为 CSV 文件。

    CSV 列:
        ``window``, ``is_sharpe``, ``oos_sharpe``, ``is_return_pct``,
        ``oos_return_pct``, ``n_trades``, ``train_start``, ``train_end``,
        ``test_start``, ``test_end``, ``best_params``。

    参数:
        result:   :class:`WalkForwardResult` 分析结果对象。
        filepath: 输出 CSV 文件路径。
    """
    wr = result.window_results
    if not wr:
        return

    # ── 确保输出目录存在 ───────────────────────────────────────
    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # ── 提取参数键名 ──────────────────────────────────────────
    param_keys: list[str] = []
    seen_keys: set[str] = set()
    for w in wr:
        params = w.get("best_params", {})
        for k in params:
            if k not in seen_keys:
                param_keys.append(k)
                seen_keys.add(k)

    # ── 组合列名 ──────────────────────────────────────────────
    fieldnames = [
        "window", "is_sharpe", "oos_sharpe",
        "is_return_pct", "oos_return_pct", "n_trades",
        "train_start", "train_end", "test_start", "test_end",
    ] + param_keys

    # ── 写入 CSV ──────────────────────────────────────────────
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for w in wr:
            row: dict = {
                "window": w["window"],
                "is_sharpe": w["is_sharpe"],
                "oos_sharpe": w["oos_sharpe"],
                "is_return_pct": w["is_return_pct"],
                "oos_return_pct": w["oos_return_pct"],
                "n_trades": w["n_trades"],
                "train_start": w.get("train_start", ""),
                "train_end": w.get("train_end", ""),
                "test_start": w.get("test_start", ""),
                "test_end": w.get("test_end", ""),
            }
            # ── 参数展开到独立列 ────────────────────────────
            params = w.get("best_params", {})
            for k in param_keys:
                row[k] = params.get(k, "")
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _base_config_to_flat_params(base_config: dict) -> dict[str, float]:
    """从嵌套配置字典提取扁平化的数值参数。

    遍历 ``base_config`` 的所有二级键，将数值型参数
    （int 或 float，排除 bool）转换为点号命名的扁平字典，
    格式与 :func:`src.optimizer.evaluate_trial` 的 ``trial_params`` 参数一致。

    参数:
        base_config: 嵌套配置字典，结构如
                     ``{"atr": {"sl_multiplier": 1.5}, "psar": {"step": 0.02}, ...}``。

    返回:
        dict[str, float]: 扁平化参数字典，键为 ``"section.key"`` 形式。
                          仅包含 int/float 类型的参数，
                          排除 bool（如 ``allow_hedging``）。

    示例:
        >>> cfg = {"atr": {"short_period": 14, "sl_multiplier": 1.5}, "risk": {"allow_hedging": False}}
        >>> _base_config_to_flat_params(cfg)
        {'atr.short_period': 14, 'atr.sl_multiplier': 1.5}
    """
    params: dict[str, float] = {}
    for section, subs in base_config.items():
        if not isinstance(subs, dict):
            continue
        for key, val in subs.items():
            # ── 仅提取数值类型，排除布尔值 ──────────────────
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                params[f"{section}.{key}"] = float(val)
    return params


def _dt64_to_date_str(dt: np.datetime64) -> str:
    """将 numpy datetime64 转换为 'YYYY-MM-DD' 格式字符串。

    参数:
        dt: numpy datetime64 时间戳。

    返回:
        str: ISO 日期字符串，如 ``"2020-06-15"``。

    示例:
        >>> _dt64_to_date_str(np.datetime64("2020-06-15T12:00"))
        '2020-06-15'
    """
    return str(dt.astype("datetime64[D]"))
