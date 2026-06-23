"""
市场状态检测模块的测试（src/regime.py）。

覆盖范围：趋势市/震荡市分类、NaN处理、边界情况。
"""

import copy

import numpy as np
import pytest

from src.regime import detect_regime
from src.config import DEFAULT_CONFIG


def _make_cfg(**overrides) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


class TestDetectRegime:
    """detect_regime() — 基于ADX的趋势/震荡分类。"""

    def test_trending_when_adx_above_threshold(self) -> None:
        """ADX > 阈值 → 趋势市 (0)。"""
        cfg = _make_cfg(regime={"adx_min": 25})
        n = 50
        adx = np.full(n, 30.0, dtype=np.float64)
        result = detect_regime(adx, cfg)
        assert result.dtype == np.int8
        assert np.all(result == 0), "全部应分类为趋势市"

    def test_ranging_when_adx_below_threshold(self) -> None:
        """ADX ≤ 阈值 → 震荡市 (1)。"""
        cfg = _make_cfg(regime={"adx_min": 25})
        n = 50
        adx = np.full(n, 20.0, dtype=np.float64)
        result = detect_regime(adx, cfg)
        assert np.all(result == 1), "全部应分类为震荡市"

    def test_nan_adx_defaults_to_ranging(self) -> None:
        """NaN ADX → 震荡市 (1, 安全默认值)。"""
        cfg = _make_cfg(regime={"adx_min": 25})
        n = 30
        adx = np.full(n, np.nan, dtype=np.float64)
        result = detect_regime(adx, cfg)
        assert np.all(result == 1), "NaN应默认为震荡市"

    def test_mixed_adx_values(self) -> None:
        """混合ADX值 → 按阈值正确分类。"""
        cfg = _make_cfg(regime={"adx_min": 25})
        adx = np.array([
            np.nan, 10.0, 20.0, 25.0, 26.0, 30.0, 50.0, np.nan,
        ], dtype=np.float64)
        result = detect_regime(adx, cfg)
        assert result[0] == 1  # NaN → ranging
        assert result[1] == 1  # 10 → ranging
        assert result[2] == 1  # 20 → ranging
        assert result[3] == 1  # 25 ≤ 25 → ranging
        assert result[4] == 0  # 26 > 25 → trending
        assert result[5] == 0  # 30 → trending
        assert result[6] == 0  # 50 → trending
        assert result[7] == 1  # NaN → ranging

    def test_adx_equals_threshold_is_ranging(self) -> None:
        """ADX 恰好等于阈值 → 震荡市 (1, 非趋势市)。"""
        cfg = _make_cfg(regime={"adx_min": 25})
        adx = np.array([25.0], dtype=np.float64)
        result = detect_regime(adx, cfg)
        assert result[0] == 1, "ADX等于阈值 → 震荡市"
