"""市场状态检测模块。

基于ADX对每根K线进行分类：趋势市 vs 震荡市，
用于双策略状态切换（Path A2: dual-strategy regime switching）。

设计规则:
  - 纯NumPy — 无pandas。
  - 所有参数从*config*字典读取 — 无硬编码。
  - 返回整数数组: 0 = 趋势市, 1 = 震荡市。
"""

from __future__ import annotations

import numpy as np


def detect_regime(
    adx: np.ndarray,
    config: dict,
) -> np.ndarray:
    """根据ADX检测每根K线的市场状态。

    ADX > ``regime.adx_min`` → 趋势市 (0)
    ADX ≤ ``regime.adx_min`` → 震荡市 (1)
    NaN ADX → 震荡市 (1, 安全默认值)

    参数:
        adx:    来自 :func:`src.indicators.calc_adx` 的ADX一维数组。
        config: 合并后的配置字典（参见 :mod:`src.config`）。

    返回:
        int8类型一维数组，与*adx*等长。
        0 = 趋势市, 1 = 震荡市。
    """
    adx = np.asarray(adx, dtype=np.float64)
    threshold = float(config["regime"]["adx_min"])
    n = len(adx)

    result = np.ones(n, dtype=np.int8)
    trending_mask = ~np.isnan(adx) & (adx > threshold)
    result[trending_mask] = 0

    return result
