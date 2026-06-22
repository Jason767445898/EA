"""
穷举参数搜索模块 — Sobol序列覆盖 + 多起点Optuna编排。

提供确定性参数空间覆盖（Sobol低差异序列）和多起点贝叶斯优化
（多随机种子 TPE），合并结果以最大化参数空间探索广度。

用法::

    from src.optimizer import create_param_specs
    from src.exhaustive_search import generate_sobol_vectors, run_multi_seed_optuna

    specs = create_param_specs()
    sobol_vectors = generate_sobol_vectors(specs, n=10000)
    pooled = run_multi_seed_optuna(specs, data, config, seeds=range(8))
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.stats import qmc

from src.optimizer import (
    ParamSpec,
    evaluate_trial,
    evaluate_trial_oos,
    score_trial,
    validate_trial_params,
)


# ---------------------------------------------------------------------------
# Sobol 序列参数向量生成
# ---------------------------------------------------------------------------


def generate_sobol_vectors(
    specs: list[ParamSpec],
    n: int = 10000,
    seed: int = 42,
) -> list[dict[str, float]]:
    """使用 Sobol 低差异序列生成均匀覆盖参数空间的向量。

    Sobol 序列在超立方体中比纯随机采样更均匀，确保参数空间的
    每个区域都被探索，避免随机采样的"盲区"。

    参数:
        specs: 参数规格列表（由 :func:`~src.optimizer.create_param_specs` 生成）。
        n:     要生成的采样点数量（实际有效向量数可能因约束过滤略少）。
        seed:  随机种子，确保可复现性。

    返回:
        list[dict]: 通过 :func:`~src.optimizer.validate_trial_params` 的有效参数向量列表。
    """
    if not specs or n <= 0:
        return []

    d = len(specs)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    points = sampler.random(n=n)

    vectors: list[dict[str, float]] = []
    for i in range(n):
        params: dict[str, float] = {}
        for j, spec in enumerate(specs):
            raw = points[i, j]
            value = _denormalize(raw, spec)
            params[spec.name] = value

        if validate_trial_params(params):
            vectors.append(params)

    return vectors


def _denormalize(raw: float, spec: ParamSpec) -> float:
    """将 [0,1] 值映射到参数范围并按步长离散化。

    参数:
        raw:  [0,1] 区间内的归一化值。
        spec: 参数规格，定义 low/high/step/kind。

    返回:
        映射后的真实参数值。
    """
    value = spec.low + raw * (spec.high - spec.low)

    if spec.kind == "int":
        return float(round(value))

    # 浮点参数 — 按步长离散化
    steps = round((value - spec.low) / spec.step)
    max_steps = int(round((spec.high - spec.low) / spec.step))
    clipped = max(0, min(steps, max_steps))
    result = spec.low + clipped * spec.step
    # 四舍五入到步长精度，避免浮点累积误差
    decimals = len(str(spec.step).split(".")[1]) if "." in str(spec.step) else 0
    return round(result, decimals)


# ---------------------------------------------------------------------------
# 多起点 Optuna 编排
# ---------------------------------------------------------------------------


def run_multi_seed_optuna(
    specs: list[ParamSpec],
    data: dict[str, np.ndarray],
    config: dict,
    seeds: list[int] | None = None,
    n_trials: int = 500,
    validate_data: dict[str, np.ndarray] | None = None,
    fitness_fn: str = "oos_composite",
    n_jobs: int = 4,
    study_name_base: str = "exhaustive",
    storage: str = "sqlite:///optimize_exhaustive.db",
) -> list[dict]:
    """多随机种子并行运行 Optuna TPE，合并所有 trial 结果。

    每个种子独立创建 Optuna study，以不同随机起点探索参数空间。
    所有 study 的结果合并后返回，供后续反过拟合过滤使用。

    参数:
        specs:            参数规格列表。
        data:             完整 IS 数据集字典（含 ``high/low/close/date`` 键）。
        config:           基准嵌套配置字典（来自 YAML 文件）。
        seeds:            随机种子列表，默认 ``[42, 43, ..., 49]`` 共 8 个。
        n_trials:         每个种子的 Optuna 试验次数。
        validate_data:    OOS 验证数据（``fitness_fn="oos_composite"`` 时必填）。
        fitness_fn:       适应度函数选择，同 :func:`~src.optimizer.score_trial`。
        n_jobs:           每个 Optuna study 的并行 worker 数。
        study_name_base:  study 名称前缀。
        storage:          Optuna SQLite 存储路径。

    返回:
        list[dict]: 所有 study 的合并 trial 结果列表（去重）。
    """
    import optuna
    from optuna.samplers import TPESampler

    if seeds is None:
        seeds = list(range(42, 50))  # 8 seeds

    all_trials: list[dict] = []
    seen_signatures: set[str] = set()

    for seed in seeds:
        study_name = f"{study_name_base}_seed{seed}"
        sampler = TPESampler(seed=seed, n_startup_trials=min(50, n_trials // 10))

        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            sampler=sampler,
            direction="maximize",
        )

        # ── 目标函数（闭包捕获 specs/config/data/validate_data/fitness_fn） ─
        def objective(trial: optuna.Trial) -> float:
            """Optuna 目标函数 — 参数映射 → 约束验证 → 回测 → 评分。"""
            params: dict[str, float] = {}

            for spec in specs:
                if spec.kind == "int":
                    params[spec.name] = trial.suggest_int(
                        spec.name, int(spec.low), int(spec.high),
                    )
                else:
                    raw = trial.suggest_float(
                        spec.name, spec.low, spec.high, step=spec.step,
                    )
                    # 消除浮点精度误差
                    step_str = str(spec.step)
                    decimals = len(step_str.split(".")[1]) if "." in step_str else 0
                    params[spec.name] = round(raw, decimals)

            if not validate_trial_params(params):
                raise optuna.TrialPruned(
                    f"参数约束未通过: psar.step={params.get('psar.step')}, "
                    f"psar.maximum={params.get('psar.maximum')}, "
                    f"macd.fast={params.get('macd.fast')}, "
                    f"macd.slow={params.get('macd.slow')}"
                )

            # 浅拷贝 data 防止 atr_short 跨进程污染
            local_data = dict(data)

            if validate_data is not None:
                eval_result = evaluate_trial_oos(
                    params, config, local_data, validate_data,
                )
            else:
                eval_result = evaluate_trial(params, config, local_data)

            if "error" in eval_result:
                return -9999.0

            trial.set_user_attr("summary", eval_result.get("summary", {}))
            return score_trial(eval_result, fitness_fn)

        print(
            f"[Exhaustive] Seed {seed}: running {n_trials} trials...",
            file=sys.stderr,
        )
        study.optimize(
            objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=True,
        )

        # ── 收集结果（跨种子去重） ──
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                sig = _params_to_signature(trial.params)
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    all_trials.append({
                        "params": dict(trial.params),
                        "fitness": trial.value,
                        "seed": seed,
                    })

    return all_trials


def _params_to_signature(params: dict[str, float]) -> str:
    """将参数字典转换为可排序的字符串签名，用于去重。"""
    items = sorted(params.items())
    return ";".join(f"{k}={v}" for k, v in items)
