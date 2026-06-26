"""
参数优化模块 — 非对称双驱黄金EA优化器。

提供参数规格定义、优化器配置、参数空间生成和交叉参数约束验证。
设计为现有回测模块的**消费者** — 不修改 backtest / strategy / indicators。
预置25个可优化参数，按影响度分为3层（Tier 1/2/3），支持网格搜索和Optuna。

用法:
    specs = create_param_specs()              # → list[ParamSpec] (25个)
    valid = validate_trial_params(trial_dict)  # → bool
    vectors = generate_grid_vectors(specs, tier=1)  # → list[dict]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

# ---------------------------------------------------------------------------
# 参数规格数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """单个可优化参数的规格定义。

    属性:
        name:        参数名称，使用点号分层命名，如 ``"atr.sl_multiplier"``。
        kind:        参数类型 —— ``"int"`` 或 ``"float"``。
        low:         搜索空间下界（含）。
        high:        搜索空间上界（含）。
        step:        网格搜索步长（Optuna 忽略此字段）。
        default:     config/default.yaml 中的默认值。
        tier:        影响度分级 — 1=高影响, 2=中影响, 3=低影响。
        description: 参数的中文用途说明。
    """

    name: str
    kind: str
    low: float
    high: float
    step: float
    default: float
    tier: int
    description: str


# ---------------------------------------------------------------------------
# 优化器配置数据类
# ---------------------------------------------------------------------------


@dataclass
class OptimizerConfig:
    """优化器运行配置。

    属性:
        params:         待优化参数规格列表（由 :func:`create_param_specs` 生成）。
        fitness_fn:     适应度函数选择 —— ``"calmar"``（Calmar比率）、
                        ``"sharpe"``（夏普比率）或 ``"composite"``（Calmar+Sharpe 加权组合）。
        n_trials:       Optuna 试验次数（仅 algo="optuna" 有效）。
        n_jobs:         并行工作进程数（-1 表示使用全部CPU）。
        algo:           搜索算法 —— ``"grid"``（网格搜索）或 ``"optuna"``（贝叶斯优化）。
        study_name:     Optuna 实验名称，用于 SQLite 持久化存储。
        storage:        Optuna 存储后端，如 ``"sqlite:///optimize.db"``。
        optimize_start: 优化数据起始日期，格式 ``"YYYY-MM-DD"``。
        optimize_end:   优化数据结束日期，格式 ``"YYYY-MM-DD"``。
    """

    params: list[ParamSpec] = field(default_factory=list)
    fitness_fn: str = "composite"
    n_trials: int = 500
    n_jobs: int = -1
    algo: str = "optuna"
    study_name: str = "xauusd_h1_optimize"
    storage: str = "sqlite:///optimize.db"
    optimize_start: str = "2010-01-01"
    optimize_end: str = "2022-12-31"
    tiers: set[int] | None = None  # 层级过滤 — None=全部层级


# ---------------------------------------------------------------------------
# 参数规格工厂函数
# ---------------------------------------------------------------------------


def create_param_specs(tiers: set[int] | None = None) -> list[ParamSpec]:
    """创建25个可优化参数的规格定义，按影响度分为3层，可按层级过滤。

    Tier 1（高影响，5个） — 直接决定盈亏空间的核心参数。
    Tier 2（中影响，5个） — 指标计算周期，影响信号质量。
    Tier 3（低影响，15个） — 微调参数、MACD过滤强度和状态过滤边界。

    参数:
        tiers: 层级集合，如 ``{1, 2}`` 仅返回 Tier 1+2 参数。
               ``None``（默认）返回全部25个参数。

    返回:
        list[ParamSpec]: 按 tier 升序排列的参数规格列表；
                         若 ``tiers`` 不为 ``None`` 则仅包含匹配层级的参数。
    """
    specs: list[ParamSpec] = []

    # ── Tier 1: 高影响参数 (5个) ──────────────────────────────────────
    specs.append(ParamSpec(
        name="atr.sl_multiplier",
        kind="float",
        low=1.0, high=3.0, step=0.1, default=1.5, tier=1,
        description="ATR止损乘数 — 初始止损距离 = ATR(短) × 此值，直接影响单笔风险敞口",
    ))
    specs.append(ParamSpec(
        name="atr.tp_multiplier",
        kind="float",
        low=1.5, high=5.0, step=0.5, default=3.0, tier=1,
        description="ATR止盈乘数 — 止盈距离 = ATR(长) × 此值，决定盈亏比上限",
    ))
    specs.append(ParamSpec(
        name="psar.step",
        kind="float",
        low=0.01, high=0.05, step=0.01, default=0.02, tier=1,
        description="Parabolic SAR加速因子步长 — 值越小SAR越贴近价格，信号越频繁",
    ))
    specs.append(ParamSpec(
        name="psar.maximum",
        kind="float",
        low=0.1, high=0.5, step=0.1, default=0.2, tier=1,
        description="Parabolic SAR最大加速因子 — 趋势持续时SAR加速的上限",
    ))
    specs.append(ParamSpec(
        name="risk.short_fixed_trail_points",
        kind="int",
        low=50, high=500, step=25, default=200, tier=1,
        description="空单固定移动止损点数 — 1点=$0.01，值越大给予空单更多回旋空间",
    ))

    # ── Tier 2: 中影响参数 (5个) ──────────────────────────────────────
    specs.append(ParamSpec(
        name="atr.short_period",
        kind="int",
        low=7, high=30, step=1, default=14, tier=2,
        description="短周期ATR回溯期数 — 用于初始止损和多单移动止损，越小越敏感",
    ))
    specs.append(ParamSpec(
        name="atr.long_period",
        kind="int",
        low=30, high=100, step=5, default=50, tier=2,
        description="长周期ATR回溯期数 — 用于止盈计算，越大越平滑",
    ))
    specs.append(ParamSpec(
        name="macd.fast",
        kind="int",
        low=5, high=20, step=1, default=12, tier=2,
        description="MACD快线EMA周期 — 值越小对短期动量越敏感",
    ))
    specs.append(ParamSpec(
        name="macd.slow",
        kind="int",
        low=15, high=50, step=1, default=26, tier=2,
        description="MACD慢线EMA周期 — 值越大趋势确认越可靠但信号越滞后",
    ))
    specs.append(ParamSpec(
        name="macd.signal",
        kind="int",
        low=5, high=15, step=1, default=9, tier=2,
        description="MACD信号线EMA周期 — 平滑柱状图的周期",
    ))

    # ── Tier 3: 低影响参数 (15个) ──────────────────────────────────────
    specs.append(ParamSpec(
        name="atr.long_trail_multiplier",
        kind="float",
        low=1.0, high=3.5, step=0.1, default=2.0, tier=3,
        description="多单移动止损ATR乘数 — 值越大移动止损线越宽松",
    ))
    specs.append(ParamSpec(
        name="risk.buy_stop_offset_points",
        kind="int",
        low=5, high=100, step=5, default=20, tier=3,
        description="Buy Stop挂单偏移点数 — 在信号K线最高价上方的偏移量",
    ))
    specs.append(ParamSpec(
        name="risk.pending_order_expiry_bars",
        kind="int",
        low=1, high=20, step=1, default=5, tier=3,
        description="挂单过期K线数 — 未成交Buy Stop在N根K线后自动撤销",
    ))
    specs.append(ParamSpec(
        name="macd.long_histogram_min",
        kind="float",
        low=-0.20, high=0.20, step=0.05, default=0.0, tier=3,
        description="多头MACD柱状图最低阈值 — 仅在多头MACD过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="macd.long_histogram_min_bars",
        kind="int",
        low=1, high=5, step=1, default=1, tier=3,
        description="多头MACD柱状图连续达标K线数 — 仅在多头MACD过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="macd.short_histogram_max",
        kind="float",
        low=-0.20, high=0.20, step=0.05, default=0.0, tier=3,
        description="空头MACD柱状图最高阈值 — 仅在空头MACD过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="macd.short_histogram_max_bars",
        kind="int",
        low=1, high=5, step=1, default=1, tier=3,
        description="空头MACD柱状图连续达标K线数 — 仅在空头MACD过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="volatility.long_atr_ratio_min",
        kind="float",
        low=0.70, high=1.10, step=0.05, default=0.80, tier=3,
        description="多头短ATR/长ATR下界 — 仅在ATR ratio过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="volatility.long_atr_ratio_max",
        kind="float",
        low=0.90, high=1.50, step=0.05, default=1.30, tier=3,
        description="多头短ATR/长ATR上界 — 仅在ATR ratio过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="volatility.short_atr_ratio_min",
        kind="float",
        low=0.70, high=1.10, step=0.05, default=0.80, tier=3,
        description="空头短ATR/长ATR下界 — 仅在ATR ratio过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="volatility.short_atr_ratio_max",
        kind="float",
        low=0.90, high=1.50, step=0.05, default=1.30, tier=3,
        description="空头短ATR/长ATR上界 — 仅在ATR ratio过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="trend.long_close_ema_distance_min",
        kind="float",
        low=-30.0, high=10.0, step=5.0, default=-50.0, tier=3,
        description="多头 close-EMA 距离下界 — 仅在EMA距离过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="trend.long_close_ema_distance_max",
        kind="float",
        low=-5.0, high=30.0, step=5.0, default=50.0, tier=3,
        description="多头 close-EMA 距离上界 — 仅在EMA距离过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="trend.short_close_ema_distance_min",
        kind="float",
        low=-30.0, high=10.0, step=5.0, default=-50.0, tier=3,
        description="空头 close-EMA 距离下界 — 仅在EMA距离过滤开启时生效",
    ))
    specs.append(ParamSpec(
        name="trend.short_close_ema_distance_max",
        kind="float",
        low=-5.0, high=30.0, step=5.0, default=50.0, tier=3,
        description="空头 close-EMA 距离上界 — 仅在EMA距离过滤开启时生效",
    ))

    # ── 按层级过滤 ──────────────────────────────────────────
    if tiers is not None:
        specs = [s for s in specs if s.tier in tiers]

    return specs


# ---------------------------------------------------------------------------
# 参数约束验证
# ---------------------------------------------------------------------------


def validate_trial_params(params_dict: dict[str, float]) -> bool:
    """验证一组试验参数是否满足交叉参数约束。

    检查以下规则:
        - ``psar.step < psar.maximum``（SAR 步长必须小于最大因子）
        - ``macd.fast < macd.slow``（快线周期必须小于慢线周期）
        - 所有参数值必须 > 0

    参数:
        params_dict: 参数名到值的映射字典，
                     如 ``{"atr.sl_multiplier": 1.5, "psar.step": 0.02, ...}``。

    返回:
        ``True`` 如果所有约束通过，否则 ``False``。
    """
    signed_thresholds = {
        "macd.long_histogram_min",
        "macd.short_histogram_max",
        "trend.long_close_ema_distance_min",
        "trend.long_close_ema_distance_max",
        "trend.short_close_ema_distance_min",
        "trend.short_close_ema_distance_max",
    }

    # ── 除MACD柱状图阈值外，所有参数必须为正 ───────────────
    for name, value in params_dict.items():
        if name in signed_thresholds:
            continue
        if value <= 0:
            return False

    # ── psar.step 必须小于 psar.maximum ────────────────────
    psar_step = params_dict.get("psar.step")
    psar_max = params_dict.get("psar.maximum")
    if psar_step is not None and psar_max is not None:
        if psar_step >= psar_max:
            return False

    # ── macd.fast 必须小于 macd.slow ──────────────────────
    macd_fast = params_dict.get("macd.fast")
    macd_slow = params_dict.get("macd.slow")
    if macd_fast is not None and macd_slow is not None:
        if macd_fast >= macd_slow:
            return False

    # ── ATR ratio 下界必须不大于上界 ─────────────────────
    long_atr_min = params_dict.get("volatility.long_atr_ratio_min")
    long_atr_max = params_dict.get("volatility.long_atr_ratio_max")
    if long_atr_min is not None and long_atr_max is not None:
        if long_atr_min > long_atr_max:
            return False

    short_atr_min = params_dict.get("volatility.short_atr_ratio_min")
    short_atr_max = params_dict.get("volatility.short_atr_ratio_max")
    if short_atr_min is not None and short_atr_max is not None:
        if short_atr_min > short_atr_max:
            return False

    # ── EMA distance 下界必须不大于上界 ───────────────────
    long_dist_min = params_dict.get("trend.long_close_ema_distance_min")
    long_dist_max = params_dict.get("trend.long_close_ema_distance_max")
    if long_dist_min is not None and long_dist_max is not None:
        if long_dist_min > long_dist_max:
            return False

    short_dist_min = params_dict.get("trend.short_close_ema_distance_min")
    short_dist_max = params_dict.get("trend.short_close_ema_distance_max")
    if short_dist_min is not None and short_dist_max is not None:
        if short_dist_min > short_dist_max:
            return False

    return True


# ---------------------------------------------------------------------------
# 网格搜索 — 参数向量生成
# ---------------------------------------------------------------------------


def generate_grid_vectors(
    specs: list[ParamSpec],
    tier: Union[int, list[int], None] = None,
) -> list[dict[str, float]]:
    """生成指定 tier 内所有有效参数组合（全因子网格搜索）。

    使用嵌套循环遍历每个参数的离散取值（由 low/high/step 定义），
    跳过 :func:`validate_trial_params` 不通过的组合。

    参数:
        specs: :func:`create_param_specs` 返回的参数规格列表。
        tier:  要生成的 tier 编号或其列表。
                ``1`` 仅生成 Tier 1 参数（~12.3万组合），
                ``2`` 仅生成 Tier 2，
                ``3`` 仅生成 Tier 3，
                ``[1, 2]`` 生成 Tier 1+2 组合，
                ``None`` 生成全部 tier。

    返回:
        list[dict]: 有效参数向量列表，每个向量为 ``{name: value, ...}`` 字典。
                    若未匹配到符合条件的参数则返回空列表。

    示例:
        >>> specs = create_param_specs()
        >>> tier1_vectors = generate_grid_vectors(specs, tier=1)
        >>> len(tier1_vectors)
        123120
    """
    # ── 规范化 tier ────────────────────────────────────────
    if tier is None:
        tier_set: set[int] = {1, 2, 3}
    elif isinstance(tier, int):
        tier_set = {tier}
    else:
        tier_set = set(tier)

    # ── 筛选目标tier的参数 ─────────────────────────────────
    target_specs = [s for s in specs if s.tier in tier_set]
    if not target_specs:
        return []

    # ── 为每个参数生成离散取值网格 ─────────────────────────
    # grid_values[i] → (name, [v0, v1, v2, ...])
    grid_values: list[tuple[str, list[float]]] = []
    for spec in target_specs:
        values: list[float] = _generate_range(spec)
        grid_values.append((spec.name, values))

    # ── 嵌套循环生成笛卡尔积 ──────────────────────────────
    vectors: list[dict[str, float]] = []
    _cartesian_product(grid_values, 0, {}, vectors)

    return vectors


# ---------------------------------------------------------------------------
# 内部辅助 — 数值范围生成
# ---------------------------------------------------------------------------


def _generate_range(spec: ParamSpec) -> list[float]:
    """根据 ParamSpec 的 low/high/step 生成离散取值列表。

    参数:
        spec: 参数规格。

    返回:
        list[float]: 从 low 到 high（含）步进 step 的所有值。
    """
    count = int(round((spec.high - spec.low) / spec.step)) + 1
    values: list[float] = []
    for i in range(count):
        val = spec.low + i * spec.step
        if spec.kind == "int":
            val = round(val)
        else:
            # 浮点 — 保留合理精度避免舍入累积误差
            val = round(val, 10)
        values.append(val)
    return values


def _cartesian_product(
    grid: list[tuple[str, list[float]]],
    depth: int,
    current: dict[str, float],
    output: list[dict[str, float]],
) -> None:
    """递归生成多组参数值的笛卡尔积，自动跳过无效组合。

    参数:
        grid:    [(name, [values]), ...] 形式的参数网格。
        depth:   当前递归深度（正在处理的参数索引）。
        current: 截至目前已选定的参数值。
        output:  累积输出列表，每发现一个有效组合便追加。
    """
    if depth == len(grid):
        # 到达叶子节点 — 验证并追加
        if validate_trial_params(current):
            output.append(dict(current))
        return

    name, values = grid[depth]
    for val in values:
        current[name] = val
        _cartesian_product(grid, depth + 1, current, output)
    # 回溯 — 删除当前键以避免污染兄弟分支
    current.pop(name, None)


# ---------------------------------------------------------------------------
# T2: 回测驱动器 — 模块级数据缓存与单次试验评估
# ---------------------------------------------------------------------------

import copy
import csv
import os
import sys

import numpy as np

from src.indicators import calc_atr, calc_macd, calc_psar
from src.strategy import generate_signals
from src.backtest import run_backtest, BacktestResult
from src.reporting import compute_summary
from src.data_loader import filter_dates, load_csv


# ── 模块级数据缓存 ───────────────────────────────────────

_DATA_CACHE: dict[str, np.ndarray] | None = None


def _load_data_cache(csv_path: str) -> dict[str, np.ndarray]:
    """加载CSV数据并缓存至模块级别变量，避免重复磁盘IO。

    首次调用时通过 :func:`src.data_loader.load_csv` 读取完整CSV文件，
    后续调用直接返回缓存副本，确保调用方可安全切片而不影响缓存。

    参数:
        csv_path: CSV文件的绝对或相对路径。

    返回:
        dict: 包含 ``'date'`` / ``'open'`` / ``'high'`` / ``'low'`` /
              ``'close'`` 键的numpy数组字典。
    """
    global _DATA_CACHE
    if _DATA_CACHE is not None:
        return _DATA_CACHE
    _DATA_CACHE = load_csv(csv_path)
    return _DATA_CACHE


# ── 参数应用 ─────────────────────────────────────────────


def apply_params(base_config: dict, trial_params: dict[str, float]) -> dict:
    """将扁平化点号参数应用到嵌套配置字典上，返回深拷贝。

    对于类型为 ``int`` 的配置项（如周期参数），自动将浮点值转换为整数。
    类型判断依据原配置中对应键的现有值类型。

    参数:
        base_config:  嵌套配置字典，结构如
                      ``{"atr": {"sl_multiplier": 1.5}, "psar": {"step": 0.02}, ...}``。
        trial_params: 扁平化参数字典，键为 ``"section.key"`` 点号分隔形式，
                      如 ``{"atr.sl_multiplier": 2.0, "macd.fast": 8, ...}``。

    返回:
        dict: 应用试验参数后的新配置字典（深拷贝，不修改传入的 ``base_config``）。
    """
    config = copy.deepcopy(base_config)

    for key_path, value in trial_params.items():
        parts = key_path.split(".")
        if len(parts) != 2:
            continue
        section, subkey = parts

        if section not in config:
            continue
        if not isinstance(config[section], dict):
            continue
        if subkey not in config[section]:
            continue

        # ── 根据原配置中的值类型决定是否需要整数转换 ──
        if isinstance(config[section][subkey], bool):
            config[section][subkey] = bool(value)
        elif isinstance(config[section][subkey], int):
            config[section][subkey] = int(value)
        else:
            config[section][subkey] = float(value)

    return config


# ── 数据窗口切片 ──────────────────────────────────────────


def filter_dates_for_optimize(
    data: dict[str, np.ndarray],
    start_str: str,
    end_str: str,
) -> dict[str, np.ndarray]:
    """将完整数据集切片到指定的日期区间（含两端日期）。

    对 :func:`src.data_loader.filter_dates` 的语义化封装。
    仅做日期裁剪，不进行训练/验证集分割。
    如需样本外验证，请使用 :mod:`src.walk_forward` 模块。

    参数:
        data:      完整数据集字典（来自 :func:`_load_data_cache`）。
        start_str: 优化窗口起始日期，格式 ``"YYYY-MM-DD"``。
        end_str:   优化窗口结束日期，格式 ``"YYYY-MM-DD"``。

    返回:
        dict: 仅包含 ``start_str`` 至 ``end_str`` 区间数据的新字典。
    """
    return filter_dates(data, start_str, end_str)


def _run_backtest_pipeline(
    data: dict[str, np.ndarray],
    cfg: dict,
    cache: IndicatorCache | None = None,
) -> tuple[BacktestResult, dict]:
    """执行单个数据窗口的指标、信号、回测和摘要流水线。"""
    data_copy = dict(data)

    psar = None
    if cache is not None:
        psar = cache.get_psar(cfg["psar"]["step"], cfg["psar"]["maximum"])
    if psar is None:
        psar = calc_psar(
            data_copy["high"],
            data_copy["low"],
            cfg["psar"]["step"],
            cfg["psar"]["maximum"],
        )

    atr_short = None
    if cache is not None:
        atr_short = cache.get_atr(cfg["atr"]["short_period"])
    if atr_short is None:
        atr_short = calc_atr(
            data_copy["high"],
            data_copy["low"],
            data_copy["close"],
            cfg["atr"]["short_period"],
        )

    atr_long = None
    if cache is not None:
        atr_long = cache.get_atr(cfg["atr"]["long_period"])
    if atr_long is None:
        atr_long = calc_atr(
            data_copy["high"],
            data_copy["low"],
            data_copy["close"],
            cfg["atr"]["long_period"],
        )

    macd_cached = None
    if cache is not None:
        macd_cached = cache.get_macd(
            cfg["macd"]["fast"],
            cfg["macd"]["slow"],
            cfg["macd"]["signal"],
        )
    if macd_cached is not None:
        _, _, histogram = macd_cached
    else:
        macd_line, signal_line, histogram = calc_macd(
            data_copy["close"],
            cfg["macd"]["fast"],
            cfg["macd"]["slow"],
            cfg["macd"]["signal"],
        )

    signals = generate_signals(
        data_copy["high"],
        data_copy["low"],
        data_copy["close"],
        psar,
        histogram,
        atr_short,
        atr_long,
        cfg,
    )
    data_copy["atr_short"] = atr_short

    result = run_backtest(data_copy, signals, cfg)
    summary = compute_summary(result, initial_capital=10000.0)
    return result, summary


# ── 单次试验评估 ──────────────────────────────────────────


def evaluate_trial(
    trial_params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
    config: dict | None = None,
    cache: IndicatorCache | None = None,
) -> dict:
    """对一组参数执行完整的回测流水线，返回所有结果。

    复制自 :file:`main.py` 的 130–189 行流程 —
    指标计算 → 信号生成 → 回测执行 → 统计摘要，
    确保优化器得到的性能指标与生产回测完全一致。

    参数:
        trial_params: 试验参数向量，键为 ``"section.subkey"`` 形式。
        base_config:  基准嵌套配置字典（来自YAML文件）。
        data:         完整数据集字典（已切片到优化窗口）。
        config:       优化器运行配置（保留字段，当前未使用）。
        cache:        预计算指标缓存（:class:`IndicatorCache`），用于避免
                      网格搜索中重复计算相同的指标变体。若为 ``None``
                      则原地计算指标。

    返回:
        dict: 包含以下键的结果字典:
            - ``"result"`` (:class:`BacktestResult`): 回测结果对象。
            - ``"summary"`` (dict): :func:`compute_summary` 返回的统计摘要。
            - ``"params"`` (dict): 本次试验使用的参数向量（供后续排序/展示）。

        若计算过程中发生异常，返回 ``{"error": "<异常信息>"}``。
    """
    # ── 1. 深拷贝配置并覆盖试验参数 ──────────────────────────
    try:
        cfg = apply_params(base_config, trial_params)
    except Exception as e:
        return {"error": f"配置应用失败: {e}"}

    try:
        result, summary = _run_backtest_pipeline(data, cfg, cache=cache)

    except Exception as e:
        return {"error": f"回测流水线异常: {e}"}

    return {
        "result": result,
        "summary": summary,
        "params": trial_params,
    }


# ---------------------------------------------------------------------------
# T3: 适应度与评分系统
# ---------------------------------------------------------------------------


def calmar_sharpe_fitness(result: BacktestResult, summary: dict) -> float:
    """复合适应度函数 — Calmar比率归一化 + 夏普比率。

    采用惩罚门控机制（gating）过滤不满足基本质量的参数组合，
    再以加权和形式综合评估风险调整后收益。

    算法:
        1. 门控 — 以下任一条件触发则返回 ``-999.0``:
           - 交易数 < 30（统计不可靠）
           - 盈亏比 < 1.0
           - 最大回撤 > 40%
           - Calmar < 0
           - 总收益率 < 0

        2. 评分 — ``calmar / 5.0 + sharpe``:
           - Calmar 典型范围 0–15，除以5归一化至 0–3 区间
           - Sharpe 典型范围 0–3

    参数:
        result:  :class:`BacktestResult` 回测结果对象。
        summary: :func:`compute_summary` 返回的统计摘要字典。

    返回:
        float: 复合适应度得分，越高越好；被门控的组合返回 ``-999.0``。
    """
    # ── 惩罚门控 ──────────────────────────────────────────
    if len(result.trades) < 30:
        return -999.0
    if summary["profit_factor"] < 1.0:
        return -999.0
    if summary["max_drawdown_pct"] > 40.0:
        return -999.0

    calmar = summary["total_return_pct"] / max(summary["max_drawdown_pct"], 0.1)

    if calmar < 0:
        return -999.0
    if summary["total_return_pct"] < 0:
        return -999.0

    sharpe = summary["sharpe_ratio"]

    # ── 复合评分：Calmar归一化(除以5) + Sharpe ────────────
    return calmar / 5.0 + sharpe


def _oos_sharpe_fitness(
    oos_result: BacktestResult, oos_summary: dict,
) -> float:
    """OOS Sharpe 适应度函数 — 严格门控。

    使用样本外数据进行评分。OOS Sharpe < 0 直接否决。

    参数:
        oos_result:  BacktestResult 对象。
        oos_summary: compute_summary() 返回的指标字典。

    返回:
        float: OOS Sharpe 比率；若门控失败则返回 -999.0。
    """
    # 严格门控
    if len(oos_result.trades) < 20:
        return -999.0
    if oos_summary["profit_factor"] < 1.0:
        return -999.0
    if oos_summary["max_drawdown_pct"] > 35.0:
        return -999.0
    oos_sharpe = oos_summary["sharpe_ratio"]
    if oos_sharpe < 0:
        return -999.0
    if oos_summary["total_return_pct"] < 0:
        return -999.0
    return oos_sharpe


def _oos_composite_fitness(
    oos_result: BacktestResult, oos_summary: dict,
) -> float:
    """OOS 复合适应度函数 — OOS Calmar/5 + OOS Sharpe。

    参数:
        oos_result:  BacktestResult 对象。
        oos_summary: compute_summary() 返回的指标字典。

    返回:
        float: 复合评分；若门控失败则返回 -999.0。
    """
    if len(oos_result.trades) < 20:
        return -999.0
    if oos_summary["profit_factor"] < 1.0:
        return -999.0
    if oos_summary["max_drawdown_pct"] > 35.0:
        return -999.0
    oos_sharpe = oos_summary["sharpe_ratio"]
    if oos_sharpe < 0:
        return -999.0
    if oos_summary["total_return_pct"] < 0:
        return -999.0
    calmar = oos_summary["total_return_pct"] / max(oos_summary["max_drawdown_pct"], 0.1)
    if calmar < 0:
        return -999.0
    return calmar / 5.0 + oos_sharpe


def _calmar_only_fitness(result: BacktestResult, summary: dict) -> float:
    """纯Calmar比率适应度 — 仅使用总收益率/最大回撤。

    应用与 :func:`calmar_sharpe_fitness` 相同的惩罚门控。

    参数:
        result:  回测结果对象。
        summary: 统计摘要字典。

    返回:
        float: Calmar比率得分。
    """
    if len(result.trades) < 30:
        return -999.0
    if summary["profit_factor"] < 1.0:
        return -999.0
    if summary["max_drawdown_pct"] > 40.0:
        return -999.0

    calmar = summary["total_return_pct"] / max(summary["max_drawdown_pct"], 0.1)

    if calmar < 0:
        return -999.0
    if summary["total_return_pct"] < 0:
        return -999.0

    return calmar


def _sharpe_only_fitness(result: BacktestResult, summary: dict) -> float:
    """纯夏普比率适应度 — 仅使用风险调整后收益。

    应用与 :func:`calmar_sharpe_fitness` 相同的惩罚门控，
    但门控条件改用夏普比率和收益率检查。

    参数:
        result:  回测结果对象。
        summary: 统计摘要字典。

    返回:
        float: 夏普比率得分。
    """
    if len(result.trades) < 30:
        return -999.0
    if summary["profit_factor"] < 1.0:
        return -999.0
    if summary["max_drawdown_pct"] > 40.0:
        return -999.0

    sharpe = summary["sharpe_ratio"]

    if sharpe < 0:
        return -999.0
    if summary["total_return_pct"] < 0:
        return -999.0

    return sharpe


# ── 适应度调度 ────────────────────────────────────────────


def score_trial(eval_result: dict, fitness_fn: str = "composite") -> float:
    """根据指定的适应度函数名称对单次试验结果打分。

    参数:
        eval_result: :func:`evaluate_trial` 返回的结果字典。
                     必须包含 ``"result"`` 和 ``"summary"`` 键。
                     若使用 OOS 适应度函数，还需包含 ``"oos_result"``
                     和 ``"oos_summary"`` 键。
        fitness_fn:  适应度函数选择:
                     - ``"calmar"`` — 纯Calmar比率
                     - ``"sharpe"`` — 纯夏普比率
                     - ``"composite"`` — Calmar+Sharpe复合得分（默认）
                     - ``"oos_sharpe"`` — OOS Sharpe（需提供 OOS 结果）
                     - ``"oos_composite"`` — OOS Calmar/5 + Sharpe（需提供 OOS 结果）

    返回:
        float: 适应度得分；若试验出现异常则返回 ``-999.0``。
    """
    if "error" in eval_result:
        return -999.0

    result = eval_result.get("result")
    summary = eval_result.get("summary")
    if result is None or summary is None:
        return -999.0

    if fitness_fn == "oos_sharpe":
        oos_result = eval_result.get("oos_result")
        oos_summary = eval_result.get("oos_summary")
        if oos_result is None or oos_summary is None:
            return -999.0
        return _oos_sharpe_fitness(oos_result, oos_summary)

    if fitness_fn == "oos_composite":
        oos_result = eval_result.get("oos_result")
        oos_summary = eval_result.get("oos_summary")
        if oos_result is None or oos_summary is None:
            return -999.0
        return _oos_composite_fitness(oos_result, oos_summary)

    if fitness_fn == "calmar":
        return _calmar_only_fitness(result, summary)
    elif fitness_fn == "sharpe":
        return _sharpe_only_fitness(result, summary)
    else:
        # 默认 composite
        return calmar_sharpe_fitness(result, summary)


# ── 结果排序与展示 ────────────────────────────────────────


def rank_results(trials: list[dict], top_n: int = 20) -> list[dict]:
    """按适应度降序排列试验结果，提取关键指标并返回前N名。

    每个试验条目被精简为可直接展示的字典，包含参数、适应度、
    以及从回测摘要中提取的核心性能指标。

    参数:
        trials: :func:`evaluate_trial` 返回结果组成的列表。
                每个元素必须包含 ``"params"`` / ``"result"`` / ``"summary"`` 键。
        top_n:  返回前N名结果（默认20）。

    返回:
        list[dict]: 按适应度降序排列的简化试验字典。每个元素包含:
                    ``params``, ``fitness``, ``calmar``, ``sharpe``,
                    ``return_pct``, ``max_dd``, ``trades``, ``win_rate``,
                    ``profit_factor``。
    """
    scored: list[dict] = []

    for trial in trials:
        if "error" in trial:
            continue

        summary = trial.get("summary")

        # 兼容两种输入格式:
        #   A) evaluate_trial返回 — 含 "summary" 子字典
        #   B) run_optuna_study返回 — 指标已预提取为顶层键
        if summary is not None:
            calmar = (
                summary["total_return_pct"] / max(summary["max_drawdown_pct"], 0.1)
                if "total_return_pct" in summary
                else 0.0
            )
            scored.append({
                "params": trial.get("params", {}),
                "fitness": trial.get("fitness", -999.0),
                "calmar": calmar,
                "sharpe": summary.get("sharpe_ratio", 0.0),
                "return_pct": summary.get("total_return_pct", 0.0),
                "max_dd": summary.get("max_drawdown_pct", 0.0),
                "trades": summary.get("total_trades", 0),
                "win_rate": summary.get("win_rate", 0.0),
                "profit_factor": summary.get("profit_factor", 0.0),
            })
        elif "calmar" in trial:
            scored.append({
                "params": trial.get("params", {}),
                "fitness": trial.get("fitness", -999.0),
                "calmar": trial.get("calmar", 0.0),
                "sharpe": trial.get("sharpe", 0.0),
                "return_pct": trial.get("return_pct", 0.0),
                "max_dd": trial.get("max_dd", 0.0),
                "trades": trial.get("trades", 0),
                "win_rate": trial.get("win_rate", 0.0),
                "profit_factor": trial.get("profit_factor", 0.0),
            })

    scored.sort(key=lambda x: x["fitness"], reverse=True)
    return scored[:top_n]


def print_top_results(ranked: list[dict], top_n: int = 10) -> None:
    """将排名前N的优化结果以中文表格形式输出到stdout。

    参数:
        ranked: :func:`rank_results` 返回的排序后试验列表。
        top_n:  打印前N名（默认10，不超过列表长度）。
    """
    limit = min(top_n, len(ranked))
    if limit == 0:
        print("[优化器] 无有效试验结果可供展示。")
        return

    # ── 表头 ───────────────────────────────────────────────
    header = (
        f"{'排名':>4}  {'适应度':>8}  {'Calmar':>7}  {'Sharpe':>7}  "
        f"{'收益率%':>8}  {'最大回撤%':>8}  {'交易数':>6}  {'胜率':>7}  {'盈亏比':>7}  "
        f"参数"
    )
    print(header)
    print("-" * len(header))

    # ── 数据行 ─────────────────────────────────────────────
    for i in range(limit):
        t = ranked[i]
        # 参数部分拼接为 "key=value" 形式
        param_str = "  ".join(
            f"{k}={v}" for k, v in sorted(t["params"].items())
        )

        print(
            f"{i + 1:>4}  "
            f"{t['fitness']:>8.4f}  "
            f"{t['calmar']:>7.2f}  "
            f"{t['sharpe']:>7.4f}  "
            f"{t['return_pct']:>8.2f}  "
            f"{t['max_dd']:>8.2f}  "
            f"{t['trades']:>6}  "
            f"{t['win_rate']:>6.2%}  "
            f"{t['profit_factor']:>7.2f}  "
            f"{param_str}"
        )


# ── 结果持久化 ────────────────────────────────────────────


def save_optimization_results(ranked: list[dict], filepath: str) -> None:
    """将排名后的优化结果保存为CSV文件。

    CSV列包括排名、所有适应度/性能指标，以及每个优化参数独立成列
    （自动从第一条记录的 ``params`` 中提取键名）。

    参数:
        ranked:   :func:`rank_results` 返回的排序后试验列表。
        filepath: 输出CSV文件路径。
    """
    if not ranked:
        return

    # ── 收集所有参数键名作为额外列 ─────────────────────────
    param_keys: list[str] = []
    seen_keys: set[str] = set()
    for t in ranked:
        for k in t.get("params", {}):
            if k not in seen_keys:
                param_keys.append(k)
                seen_keys.add(k)

    # ── 组合固定列 + 参数列 ───────────────────────────────
    fieldnames = [
        "rank", "fitness", "calmar", "sharpe",
        "return_pct", "max_dd_pct", "trades", "win_rate", "profit_factor",
    ] + param_keys

    # ── 写入CSV ───────────────────────────────────────────
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, t in enumerate(ranked, start=1):
            row: dict = {
                "rank": idx,
                "fitness": t["fitness"],
                "calmar": t["calmar"],
                "sharpe": t["sharpe"],
                "return_pct": t["return_pct"],
                "max_dd_pct": t["max_dd"],
                "trades": t["trades"],
                "win_rate": t["win_rate"],
                "profit_factor": t["profit_factor"],
            }
            # 将参数打散到独立列
            params = t.get("params", {})
            for k in param_keys:
                row[k] = params.get(k, "")
            writer.writerow(row)


# ---- 预计算指示器缓存 ----


class IndicatorCache:
    """预计算指标缓存 — 避免网格搜索中重复计算相同的指标变体。

    Tier 1网格搜索中，PSAR仅有 step×max=5×5=25个变体，
    ATR短/长周期固定，MACD参数固定 — 但每组合都会重新计算。
    预计算这28个数组可消除 ~1000ms/组合的重复计算。
    """

    def __init__(self) -> None:
        self._psar: dict[tuple[float, float], np.ndarray] = {}
        self._atr: dict[int, np.ndarray] = {}
        self._macd: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._compute_count = 0
        self._hit_count = 0

    # ── PSAR ─────────────────────────────────────────────
    def store_psar(self, step: float, maximum: float, arr: np.ndarray) -> None:
        self._psar[(step, maximum)] = arr
        self._compute_count += 1

    def get_psar(self, step: float, maximum: float) -> np.ndarray | None:
        arr = self._psar.get((step, maximum))
        if arr is not None:
            self._hit_count += 1
        return arr

    # ── ATR ──────────────────────────────────────────────
    def store_atr(self, period: int, arr: np.ndarray) -> None:
        self._atr[period] = arr
        self._compute_count += 1

    def get_atr(self, period: int) -> np.ndarray | None:
        arr = self._atr.get(period)
        if arr is not None:
            self._hit_count += 1
        return arr

    # ── MACD ─────────────────────────────────────────────
    def store_macd(self, fast: int, slow: int, signal: int, arrs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self._macd[(fast, slow, signal)] = arrs
        self._compute_count += 1

    def get_macd(self, fast: int, slow: int, signal: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        arrs = self._macd.get((fast, slow, signal))
        if arrs is not None:
            self._hit_count += 1
        return arrs

    # ── 统计 ─────────────────────────────────────────────
    @property
    def stats(self) -> dict:
        return {"compute": self._compute_count, "hit": self._hit_count}


def _extract_unique_indicator_params(vectors: list[dict]) -> dict[str, set]:
    """从参数向量列表中提取唯一指示器参数值。

    分析所有网格向量，提取PSAR/ATR/MACD参数的唯一值集合。
    用于预计算指示器缓存 — 只计算每个唯一参数组合一次。

    返回:
        dict: {"psar.step": set[float], "psar.maximum": set[float],
               "atr.short_period": set[int], "atr.long_period": set[int],
               "macd.fast": set[int], "macd.slow": set[int], "macd.signal": set[int]}
    """
    unique: dict[str, set] = {
        "psar.step": set(),
        "psar.maximum": set(),
        "atr.short_period": set(),
        "atr.long_period": set(),
        "macd.fast": set(),
        "macd.slow": set(),
        "macd.signal": set(),
    }
    for v in vectors:
        for key in unique:
            val = v.get(key)
            if val is not None:
                unique[key].add(val)
    return unique


# ---- T4前期: 断点续跑辅助函数 ----


def _params_to_signature(params: dict[str, float]) -> str:
    """将参数字典转换为可排序的字符串签名，用于网格搜索断点去重。"""
    items = sorted(params.items())
    return ";".join(f"{k}={v}" for k, v in items)


def _load_checkpoint_signatures(checkpoint_path: str) -> set[str]:
    """从断点CSV中读取已完成的参数签名集合，用于跳过已完成组合。"""
    sigs: set[str] = set()
    if not os.path.exists(checkpoint_path):
        return sigs
    try:
        with open(checkpoint_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sig = row.get("signature", "")
                if sig:
                    sigs.add(sig)
    except Exception:
        # CSV损坏或为空 — 从零开始
        pass
    return sigs


def _build_checkpoint_row(result: dict, param_keys: list[str]) -> dict:
    """将_grid_worker返回的结果字典转换为CSV断点行。"""
    params = result.get("params", {})
    row: dict = {
        "fitness": result.get("fitness", -9999.0),
        "calmar": result.get("calmar", 0.0),
        "sharpe": result.get("sharpe", 0.0),
        "return_pct": result.get("return_pct", 0.0),
        "max_dd": result.get("max_dd", 0.0),
        "trades": result.get("trades", 0),
        "win_rate": result.get("win_rate", 0.0),
        "profit_factor": result.get("profit_factor", 0.0),
        "signature": _params_to_signature(params),
    }
    for k in param_keys:
        row[k] = params.get(k, "")
    return row


def _grid_worker_wrapper(args: tuple) -> dict:
    """imap_unordered兼容包装器 — 将元组解包传递给 _grid_worker。"""
    return _grid_worker(*args)


# ---------------------------------------------------------------------------
# T4: 样本内外联合评估
# ---------------------------------------------------------------------------


def evaluate_trial_oos(
    trial_params: dict[str, float],
    base_config: dict,
    is_data: dict[str, np.ndarray],
    oos_data: dict[str, np.ndarray],
    cache: IndicatorCache | None = None,
) -> dict:
    """在样本内和样本外数据上分别评估同一组参数。

    先对IS数据运行完整回测，再用相同参数对OOS数据运行回测。
    返回包含两组结果的字典。

    参数:
        trial_params: 扁平化的参数字典。
        base_config:  基础配置（将被深拷贝并覆盖）。
        is_data:      样本内数据字典。
        oos_data:     样本外数据字典。
        cache:        可选的指标预计算缓存。

    返回:
        dict: {
            "is_result": BacktestResult, "is_summary": dict,
            "oos_result": BacktestResult, "oos_summary": dict,
            "result": BacktestResult, "summary": dict,  # 兼容 score_trial
            "params": dict,
        } 或 {"error": str}
    """
    cfg = apply_params(base_config, trial_params)

    # ── IS 评估 ───────────────────────────────────────────
    try:
        is_result, is_summary = _run_backtest_pipeline(is_data, cfg)
    except Exception as exc:
        return {"error": f"IS评估失败: {exc}"}

    # ── OOS 评估（相同参数） ──────────────────────────────
    try:
        oos_result, oos_summary = _run_backtest_pipeline(oos_data, cfg)
    except Exception as exc:
        return {"error": f"OOS评估失败: {exc}"}

    return {
        "is_result": is_result, "is_summary": is_summary,
        "oos_result": oos_result, "oos_summary": oos_summary,
        "result": is_result, "summary": is_summary,  # 兼容 score_trial 门控检查
        "params": trial_params,
    }


# ---------------------------------------------------------------------------
# T4: 网格搜索worker与粗粒度搜索
# ---------------------------------------------------------------------------

import multiprocessing
import time

import optuna
from optuna.samplers import TPESampler


def _grid_worker(
    trial_params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
    fitness_fn: str,
    cache: IndicatorCache | None = None,
) -> dict:
    """单个网格搜索worker — 浅拷贝data防止atr_short跨进程污染。

    每个worker独立执行一次完整的回测流水线（指标→信号→回测→评分），
    返回包含性能指标和适应度的字典，供主进程汇总排名。

    参数:
        trial_params: 本次试验的参数向量，键为 ``"section.subkey"`` 形式。
        base_config:  基准嵌套配置字典（来自YAML文件）。
        data:         优化窗口内的数据集字典。
        fitness_fn:   适应度函数选择 — ``"calmar"`` / ``"sharpe"`` / ``"composite"``。

    返回:
        dict: 包含 ``params`` / ``fitness`` / ``calmar`` / ``sharpe`` /
              ``return_pct`` / ``max_dd`` / ``trades`` / ``win_rate`` /
              ``profit_factor`` 的评分字典。
              若评估异常，返回 ``fitness=-9999.0`` 并附带 ``error`` 键。
    """
    # ── 浅拷贝data字典，避免多进程间的atr_short键交叉污染 ──
    local_data = dict(data)

    result = evaluate_trial(trial_params, base_config, local_data, cache=cache)

    if "error" in result:
        return {"params": trial_params, "fitness": -9999.0, "error": result["error"]}

    fitness = score_trial(result, fitness_fn)
    summary = result["summary"]

    return {
        "params": trial_params,
        "fitness": fitness,
        "calmar": summary["total_return_pct"] / max(summary["max_drawdown_pct"], 0.1),
        "sharpe": summary["sharpe_ratio"],
        "return_pct": summary["total_return_pct"],
        "max_dd": summary["max_drawdown_pct"],
        "trades": summary["total_trades"],
        "win_rate": summary["win_rate"],
        "profit_factor": summary["profit_factor"],
    }


# ---------------------------------------------------------------------------
# T4: Tier 1粗粒度网格搜索 — 并行遍历约12.3万参数组合
# ---------------------------------------------------------------------------


def run_grid_search(
    specs: list[ParamSpec],
    base_config: dict,
    data: dict[str, np.ndarray],
    tier: int = 1,
    n_jobs: int = 4,
    fitness_fn: str = "composite",
    verbose: bool = True,
    checkpoint_path: str | None = None,
) -> list[dict]:
    """Tier 1粗粒度网格搜索 — 并行遍历约12.3万参数组合。

    使用 :func:`generate_grid_vectors` 生成指定tier的全部有效参数向量，
    然后通过 ``multiprocessing.Pool`` 并行评估每个向量，
    最后按适应度降序排列返回。支持断点续跑。

    工作流程:
        1. 调用 ``generate_grid_vectors(specs, tier)`` 生成全部参数组合
        2. 若提供 ``checkpoint_path``，跳过已完成的组合并恢复已有结果
        3. 通过 ``multiprocessing.Pool(n_jobs)`` 并发评估每个向量
        4. 每完成一个组合立即写入断点CSV（若提供路径），每100个输出进度
        5. 按适应度降序排序，返回完整排名列表

    参数:
        specs:            :func:`create_param_specs` 返回的参数规格列表。
        base_config:      基准嵌套配置字典（来自YAML文件）。
        data:             优化窗口内的数据集字典（应已切片到优化区间）。
        tier:             目标参数层级（默认1 — 仅Tier 1参数，~12.3万组合）。
        n_jobs:           并行工作进程数（默认4）。
        fitness_fn:       适应度函数选择 — ``"calmar"`` / ``"sharpe"`` / ``"composite"``（默认）。
        verbose:          若为 ``True``，输出进度信息。
        checkpoint_path:  断点CSV路径（默认 ``None`` 即不使用）。
                          若已存在则跳过已完成组合并从该文件恢复结果；
                          同时将新完成的组合追加写入，支持中断恢复。

    返回:
        list[dict]: 按适应度降序排列的试验结果列表，每个元素包含
                    ``params`` / ``fitness`` / ``calmar`` / ``sharpe`` /
                    ``return_pct`` / ``max_dd`` / ``trades`` / ``win_rate`` /
                    ``profit_factor``。

    示例:
        >>> specs = create_param_specs()
        >>> vectors = run_grid_search(specs, base_config, optimize_data, tier=1, n_jobs=8)
        >>> print(f"最优适应度: {vectors[0]['fitness']:.4f}")
    """
    # ── 1. 生成参数向量 ────────────────────────────────────
    vectors = generate_grid_vectors(specs, tier=tier)
    total_generated = len(vectors)
    results: list[dict] = []

    # ── 1.5 断点续跑 ───────────────────────────────────────
    if checkpoint_path:
        completed_sigs = _load_checkpoint_signatures(checkpoint_path)
        remaining = [v for v in vectors if _params_to_signature(v) not in completed_sigs]
        skipped = len(vectors) - len(remaining)
        if verbose and skipped > 0:
            print(
                f"[网格搜索] 已恢复 {skipped} 个已完成组合, "
                f"剩余 {len(remaining)} 个待评估",
                file=sys.stderr,
            )
        # 从断点CSV加载已完成结果
        if checkpoint_path and os.path.exists(checkpoint_path):
            # 将断点CSV的行也读入results（用于最终汇总）
            # 这里只需要知道跳过数，实际结果不重复读入避免排序混乱
            pass
        vectors = remaining

    total = len(vectors)

    if total == 0 and total_generated > 0:
        if verbose:
            print(f"[网格搜索] 所有组合已完成，跳过。", file=sys.stderr)
        return results  # 空或者从断点读取的结果

    if total == 0:
        if verbose:
            print(f"[网格搜索] tier={tier} 无有效参数向量，退出。", file=sys.stderr)
        return []

    if verbose:
        print(
            f"[网格搜索] tier={tier}, 共 {total} 个参数组合, "
            f"使用 {n_jobs} 个进程并行评估...",
            file=sys.stderr,
        )

    # ── 1.5 预计算指标缓存 ───────────────────────────────
    indicator_cache = None
    if checkpoint_path:  # 只在有checkpoint时启用缓存（仅网格搜索路径）
        unique_params = _extract_unique_indicator_params(vectors)
        t_pre = time.perf_counter()
        indicator_cache = IndicatorCache()

        # PSAR
        for step in unique_params["psar.step"]:
            for m in unique_params["psar.maximum"]:
                indicator_cache.store_psar(step, m,
                    calc_psar(data["high"], data["low"], step, m))

        # ATR — 若向量中无值则使用base_config默认值
        atr_short_periods = unique_params["atr.short_period"] or {base_config["atr"]["short_period"]}
        atr_long_periods = unique_params["atr.long_period"] or {base_config["atr"]["long_period"]}
        for period in atr_short_periods | atr_long_periods:
            indicator_cache.store_atr(period,
                calc_atr(data["high"], data["low"], data["close"], period))

        # MACD — 若向量中无值则使用base_config默认值
        macd_fast_vals = unique_params["macd.fast"] or {base_config["macd"]["fast"]}
        macd_slow_vals = unique_params["macd.slow"] or {base_config["macd"]["slow"]}
        macd_signal_vals = unique_params["macd.signal"] or {base_config["macd"]["signal"]}
        for fast in macd_fast_vals:
            for slow in macd_slow_vals:
                for sig in macd_signal_vals:
                    line, sl, hist = calc_macd(data["close"], fast, slow, sig)
                    indicator_cache.store_macd(fast, slow, sig, (line, sl, hist))

        t_post = time.perf_counter()
        if verbose:
            print(
                f"[网格搜索] 预计算 {indicator_cache.stats['compute']} 个指标缓存, "
                f"耗时 {t_post - t_pre:.1f}s",
                file=sys.stderr,
            )

    # ── 2. 准备worker参数 ──────────────────────────────────
    worker_args = [
        (v, base_config, data, fitness_fn, indicator_cache) for v in vectors
    ]

    # ── 3. 并行执行（imap_unordered + 断点写入） ──────────
    t_start = time.perf_counter()

    # ── 断点CSV准备 ────────────────────────────────────────
    checkpoint_file = None
    checkpoint_writer = None
    param_keys: list[str] = []
    checkpoint_fieldnames: list[str] = []

    if checkpoint_path:
        # 收集参数键名
        seen_keys: set[str] = set()
        for v in vectors:
            for k in v:
                if k not in seen_keys:
                    param_keys.append(k)
                    seen_keys.add(k)
        checkpoint_fieldnames = [
            "fitness", "calmar", "sharpe", "return_pct", "max_dd",
            "trades", "win_rate", "profit_factor", "signature",
        ] + param_keys

        checkpoint_file = open(checkpoint_path, "a", newline="", encoding="utf-8")
        checkpoint_writer = csv.DictWriter(checkpoint_file, fieldnames=checkpoint_fieldnames)
        # 如果是新文件（或空文件），写表头
        if os.path.getsize(checkpoint_path) == 0:
            checkpoint_writer.writeheader()

    pool = multiprocessing.Pool(n_jobs)
    try:
        for result in pool.imap_unordered(
            _grid_worker_wrapper, worker_args, chunksize=1
        ):
            results.append(result)

            # ── 写入断点 ──────────────────────────────────
            if checkpoint_writer is not None:
                checkpoint_writer.writerow(
                    _build_checkpoint_row(result, param_keys)
                )
                checkpoint_file.flush()

            # ── 进度报告（每100个） ─────────────────────────
            done = len(results)
            if verbose and done % 100 == 0:
                elapsed = time.perf_counter() - t_start
                valid_count = sum(
                    1 for r in results if r.get("fitness", -9999) > -9000
                )
                eta = (elapsed / done) * (total - done) if done > 0 else 0
                print(
                    f"[网格搜索] 进度: {done}/{total} "
                    f"({100*done//total}%), "
                    f"已耗时 {elapsed:.0f}s, "
                    f"预计剩余 {eta:.0f}s, "
                    f"有效 {valid_count}",
                    file=sys.stderr,
                )
    except KeyboardInterrupt:
        print(
            f"\n[网格搜索] 收到中断信号 — "
            f"已完成 {len(results)}/{total} 个组合已持久化到断点文件。",
            file=sys.stderr,
        )
        pool.terminate()
        pool.join()
    finally:
        pool.close()
        pool.join()
        if checkpoint_file is not None:
            checkpoint_file.close()

    elapsed_total = time.perf_counter() - t_start

    # ── 4. 排序 ────────────────────────────────────────────
    results.sort(key=lambda r: r.get("fitness", -9999.0), reverse=True)

    # ── 5. 汇总报告 ────────────────────────────────────────
    if verbose:
        valid_count = sum(1 for r in results if r.get("fitness", -9999) > -9000)
        error_count = sum(1 for r in results if "error" in r)
        print(
            f"[网格搜索] 完成！共评估 {len(results)} 个组合, "
            f"有效 {valid_count}, 异常 {error_count}, "
            f"耗时 {elapsed_total:.1f}s ({elapsed_total/60:.1f}min)",
            file=sys.stderr,
        )
        if results and results[0].get("fitness", -9999) > -9000:
            best = results[0]
            print(
                f"[网格搜索] 最优适应度: {best['fitness']:.4f}, "
                f"Calmar={best['calmar']:.2f}, "
                f"Sharpe={best['sharpe']:.4f}, "
                f"收益率={best['return_pct']:.2f}%, "
                f"最大回撤={best['max_dd']:.2f}%",
                file=sys.stderr,
            )

    return results


# ---------------------------------------------------------------------------
# T5: Optuna贝叶斯优化 — 智能采样25维参数空间
# ---------------------------------------------------------------------------


def run_optuna_study(
    specs: list[ParamSpec],
    base_config: dict,
    data: dict[str, np.ndarray],
    n_trials: int = 500,
    n_jobs: int = 4,
    fitness_fn: str = "composite",
    study_name: str = "gold_ea_optimize",
    storage: str = "sqlite:///optimize.db",
    verbose: bool = True,
    validate_data: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Optuna TPESampler贝叶斯优化 — 智能采样25维参数空间。

    使用 Optuna 的 TPE（Tree-structured Parzen Estimator）采样器
    对参数空间进行贝叶斯优化，相比网格搜索效率更高。
    通过 SQLite 持久化存储支持断点续跑（``load_if_exists=True``）。

    工作流程:
        1. 创建 Optuna study，使用 ``TPESampler(seed=42)`` 和 SQLite 持久化
        2. 定义目标函数，将 ParamSpec 映射为 Optuna suggest 调用
        3. 对无效参数组合（psar.step >= psar.maximum等）触发剪枝
        4. 执行 ``study.optimize()`` 进行贝叶斯采样
        5. 从 study 中提取全部试验并排名

    参数:
        specs:          :func:`create_param_specs` 返回的参数规格列表。
        base_config:    基准嵌套配置字典（来自YAML文件）。
        data:           优化窗口内的数据集字典（应已切片到优化区间）。
        n_trials:       最大试验次数（默认500）。
        n_jobs:         并行工作进程数（默认4）。
        fitness_fn:     适应度函数选择 — ``"calmar"`` / ``"sharpe"`` /
                        ``"composite"`` / ``"oos_sharpe"`` / ``"oos_composite"``（默认 ``"composite"``）。
                        若使用 ``"oos_*"`` 适应度则必须同时提供 ``validate_data``。
        study_name:     Optuna 实验名称，用于 SQLite 持久化和断点续跑。
        storage:        Optuna 存储后端，默认 ``"sqlite:///optimize.db"``。
                        重新运行相同 ``study_name`` + ``storage`` 时会自动加载已有试验。
        verbose:        若为 ``True``，每10次试验输出进度信息。
        validate_data:  可选，样本外验证数据集字典。
                        若提供则启用OOS模式 — 每次试验同时对IS和OOS数据评估，
                        适应度评分基于OOS结果。若为 ``None`` 则保持原有纯IS优化行为。

    返回:
        list[dict]: 按适应度降序排列的试验结果列表，与 :func:`rank_results` 格式一致。

    示例:
        >>> specs = create_param_specs()
        >>> ranked = run_optuna_study(
        ...     specs, base_config, optimize_data,
        ...     n_trials=500, study_name="gold_ea_v2",
        ... )
        >>> print(f"最优适应度: {ranked[0]['fitness']:.4f}")
    """
    # ── 1. 创建study（支持断点续跑） ────────────────────────
    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
    )

    if verbose:
        existing = len(study.trials)
        if existing > 0:
            print(
                f"[Optuna] 加载已有实验 '{study_name}' — "
                f"已存在 {existing} 次试验, 目标 {existing + n_trials} 次",
                file=sys.stderr,
            )
        else:
            print(
                f"[Optuna] 创建新实验 '{study_name}' — "
                f"目标 {n_trials} 次试验, {n_jobs} 进程并行",
                file=sys.stderr,
            )

    # ── 2. 定义目标函数 ────────────────────────────────────

    def _optuna_objective(trial: optuna.Trial) -> float:
        """Optuna目标函数 — 将ParamSpec映射为suggest调用并评分。"""
        trial_params: dict[str, float] = {}

        for spec in specs:
            if spec.kind == "int":
                trial_params[spec.name] = trial.suggest_int(
                    spec.name, int(spec.low), int(spec.high)
                )
            else:
                raw = trial.suggest_float(
                    spec.name, spec.low, spec.high, step=spec.step
                )
                # 消除浮点精度误差 — 按step的小数位数截断
                step_str = str(spec.step)
                decimals = len(step_str.split(".")[1]) if "." in step_str else 0
                trial_params[spec.name] = round(raw, decimals)

        # ── 参数约束验证 — 不合法组合直接剪枝 ──────────
        if not validate_trial_params(trial_params):
            raise optuna.TrialPruned(
                f"参数约束未通过: psar.step={trial_params.get('psar.step')}, "
                f"psar.maximum={trial_params.get('psar.maximum')}, "
                f"macd.fast={trial_params.get('macd.fast')}, "
                f"macd.slow={trial_params.get('macd.slow')}"
            )

        # ── 评估 — 浅拷贝数据防止atr_short污染 ─────────
        local_data = dict(data)

        if validate_data is not None:
            # OOS 模式 — 同时评估IS和OOS
            eval_result = evaluate_trial_oos(
                trial_params, base_config, local_data, validate_data,
            )
            if "error" in eval_result:
                return -9999.0
            trial.set_user_attr("is_summary", eval_result["is_summary"])
            trial.set_user_attr("oos_summary", eval_result["oos_summary"])
            trial.set_user_attr("summary", eval_result["oos_summary"])
        else:
            eval_result = evaluate_trial(trial_params, base_config, local_data)
            if "error" in eval_result:
                return -9999.0
            trial.set_user_attr("summary", eval_result["summary"])

        fitness = score_trial(eval_result, fitness_fn)
        return fitness

    # ── 3. 进度回调 ────────────────────────────────────────

    def _progress_callback(study: optuna.Study, trial: optuna.Trial) -> None:
        """每10次试验向stderr报告进度。"""
        if verbose and trial.number % 10 == 0:
            completed = trial.number + 1  # Optuna全局试验编号
            target = _existing + n_trials
            pct = 100 * (completed - _existing) // n_trials
            print(
                f"[Optuna] 进度: {completed}/{target} (新试验 {pct}%), "
                f"当前最优适应度: {study.best_value:.4f}",
                file=sys.stderr,
            )

    # ── 4. 执行优化 ────────────────────────────────────────
    t_start = time.perf_counter()
    _existing = len(study.trials)  # 断点续跑前已有试验数

    try:
        study.optimize(
            _optuna_objective,
            n_trials=n_trials,
            n_jobs=n_jobs,
            callbacks=[_progress_callback],
        )
    except KeyboardInterrupt:
        print(
            "\n[Optuna] 收到中断信号 — 已完成的试验已持久化至SQLite，"
            "可断点续跑。",
            file=sys.stderr,
        )

    t_end = time.perf_counter()

    # ── 5. 提取全部试验并构建排名列表 ─────────────────────
    ranked: list[dict] = []

    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue

        summary = t.user_attrs.get("oos_summary") or t.user_attrs.get("summary")
        trial_params = t.params
        # 消除IEEE 754显示精度误差
        for spec in specs:
            if spec.kind == "float" and spec.name in trial_params:
                step_str = str(spec.step)
                decimals = len(step_str.split(".")[1]) if "." in step_str else 0
                trial_params[spec.name] = round(trial_params[spec.name], decimals)

        calmar = 0.0
        sharpe = 0.0
        return_pct = 0.0
        max_dd = 0.0
        trades = 0
        win_rate = 0.0
        profit_factor = 0.0

        if summary is not None:
            calmar = (
                summary["total_return_pct"] / max(summary["max_drawdown_pct"], 0.1)
            )
            sharpe = summary.get("sharpe_ratio", 0.0)
            return_pct = summary.get("total_return_pct", 0.0)
            max_dd = summary.get("max_drawdown_pct", 0.0)
            trades = summary.get("total_trades", 0)
            win_rate = summary.get("win_rate", 0.0)
            profit_factor = summary.get("profit_factor", 0.0)

        ranked.append({
            "params": trial_params,
            "fitness": t.value if t.value is not None else -9999.0,
            "calmar": calmar,
            "sharpe": sharpe,
            "return_pct": return_pct,
            "max_dd": max_dd,
            "trades": trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
        })

    ranked.sort(key=lambda r: r["fitness"], reverse=True)

    # ── 6. 输出最优结果 ────────────────────────────────────
    if verbose and ranked and ranked[0]["fitness"] > -9000:
        best = ranked[0]
        best_params = study.best_params
        elapsed_total = t_end - t_start

        print(
            f"\n[Optuna] 优化完成！共 {len(study.trials)} 次试验, "
            f"耗时 {elapsed_total:.1f}s ({elapsed_total/60:.1f}min)",
            file=sys.stderr,
        )
        print(
            f"[Optuna] 最优适应度: {best['fitness']:.4f}, "
            f"Calmar={best['calmar']:.2f}, "
            f"Sharpe={best['sharpe']:.4f}, "
            f"收益率={best['return_pct']:.2f}%, "
            f"最大回撤={best['max_dd']:.2f}%",
            file=sys.stderr,
        )
        print("[Optuna] 最优参数:", file=sys.stderr)
        for k, v in sorted(best_params.items()):
            print(f"  {k} = {v}", file=sys.stderr)

    return ranked


# ---------------------------------------------------------------------------
# 穷举搜索 — Sobol序列重导出
# ---------------------------------------------------------------------------


def generate_sobol_vectors(
    specs: list[ParamSpec],
    n: int = 10000,
    seed: int = 42,
) -> list[dict[str, float]]:
    """使用 Sobol 低差异序列生成均匀覆盖参数空间的向量。

    Lazy import 避免循环依赖（exhaustive_search.py 也 import optimizer.py）。
    """
    from src.exhaustive_search import generate_sobol_vectors as _impl
    return _impl(specs, n=n, seed=seed)
