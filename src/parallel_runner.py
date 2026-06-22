"""
批量回测并行执行器 — 多进程并行评估参数组合。

通过 multiprocessing.Pool 在多核 CPU 上并行执行回测，
显著加速网格搜索和多起点 Optuna 的参数评估阶段。
每核独立加载数据切片，避免跨进程共享大数据。
"""

from __future__ import annotations

import copy
import multiprocessing
from dataclasses import dataclass

import numpy as np


@dataclass
class BatchBacktestRunner:
    """批量回测并行执行器。

    属性:
        n_jobs: 并行工作进程数。None 表示使用 ``cpu_count()``。
    """

    n_jobs: int | None = None

    def evaluate_batch(
        self,
        param_sets: list[dict[str, float]],
        data: dict[str, np.ndarray],
        config: dict,
    ) -> list[dict]:
        """并行评估多组参数的回测表现。

        参数:
            param_sets: 参数向量列表，每个元素为 ``{name: value}``。
                        键使用点号分层命名，如 ``"atr.sl_multiplier"``。
            data:        完整数据集字典（open/high/low/close/date）。
            config:      基准嵌套配置字典（来自 :func:`src.config.DEFAULT_CONFIG`）。

        返回:
            list[dict]: 与 param_sets 等长的结果列表，每项包含:
                        ``params``, ``fitness``, ``sharpe``, ``return_pct``,
                        ``max_dd_pct``, ``trades``, ``profit_factor``,
                        或 ``error`` (若回测失败)。
        """
        if not param_sets:
            return []

        n_jobs = self.n_jobs or multiprocessing.cpu_count()
        # 限制最多使用 8 核以避免内存压力
        n_jobs = min(n_jobs, 8, len(param_sets))

        if n_jobs <= 1:
            return [_evaluate_single(ps, data, config) for ps in param_sets]

        with multiprocessing.Pool(processes=n_jobs) as pool:
            args = [(ps, data, config) for ps in param_sets]
            results = pool.starmap(_evaluate_single, args)

        return results


def _evaluate_single(
    params: dict[str, float],
    data: dict[str, np.ndarray],
    config: dict,
) -> dict:
    """评估单个参数组合（独立进程入口，按需导入避免模块级开销）。

    在深拷贝配置后覆盖参数，计算指标、生成信号、
    运行回测并评分。异常时返回 ``{"params": ..., "error": ...}``。
    """
    from src.indicators import calc_atr, calc_macd, calc_psar
    from src.strategy import generate_signals
    from src.backtest import run_backtest
    from src.reporting import compute_summary
    from src.optimizer import score_trial

    try:
        # ── 深拷贝配置并覆盖参数 ──
        cfg = copy.deepcopy(config)
        _apply_params(cfg, params)

        # ── 计算指标 ──
        psar = calc_psar(
            data["high"], data["low"],
            float(cfg["psar"]["step"]),
            float(cfg["psar"]["maximum"]),
        )
        atr_short = calc_atr(
            data["high"], data["low"], data["close"],
            int(cfg["atr"]["short_period"]),
        )
        atr_long = calc_atr(
            data["high"], data["low"], data["close"],
            int(cfg["atr"]["long_period"]),
        )
        _macd_line, _signal_line, histogram = calc_macd(
            data["close"],
            int(cfg["macd"]["fast"]),
            int(cfg["macd"]["slow"]),
            int(cfg["macd"]["signal"]),
        )

        # ── 注入 atr_short 到 data（回测引擎多头移动止损需要） ──
        local_data = dict(data)
        local_data["atr_short"] = atr_short

        # ── 生成信号 ──
        signals = generate_signals(
            local_data["high"],
            local_data["low"],
            local_data["close"],
            psar,
            histogram,
            atr_short,
            atr_long,
            cfg,
        )

        # ── 运行回测 ──
        result = run_backtest(local_data, signals, cfg)

        # ── 计算摘要 ──
        summary = compute_summary(result)

        # ── 适应度评分 ──
        trial = {"result": result, "summary": summary}
        fitness = score_trial(trial, "composite")

        return {
            "params": params,
            "result": result,
            "summary": summary,
            "fitness": fitness,
            "sharpe": summary.get("sharpe_ratio", 0.0),
            "return_pct": summary.get("total_return_pct", 0.0),
            "max_dd_pct": summary.get("max_drawdown_pct", 0.0),
            "trades": summary.get("total_trades", 0),
            "profit_factor": summary.get("profit_factor", 0.0),
            "win_rate": summary.get("win_rate", 0.0),
        }
    except Exception as exc:
        return {"params": params, "error": str(exc)}


def _apply_params(config: dict, params: dict[str, float]) -> None:
    """将点号分隔的参数字典写入嵌套配置结构。

    将 ``"atr.sl_multiplier"`` 映射到 ``config["atr"]["sl_multiplier"]``，
    保持原配置中值的类型（int/bool/float）。

    参数:
        config: 嵌套配置字典（原地修改）。
        params: 扁平化参数字典，键为 ``"section.subkey"`` 形式。
    """
    for key_path, value in params.items():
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

        # ── 根据原配置中的值类型决定是否需要类型转换 ──
        if isinstance(config[section][subkey], bool):
            config[section][subkey] = bool(value)
        elif isinstance(config[section][subkey], int):
            config[section][subkey] = int(value)
        else:
            config[section][subkey] = float(value)
