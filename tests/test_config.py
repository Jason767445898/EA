"""YAML配置加载器的测试（src/config.py）。"""

from __future__ import annotations

import pytest

from src.config import DEFAULT_CONFIG, _validate_config, load_config


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------

@pytest.fixture
def default_cfg() -> dict:
    """返回从config/default.yaml加载的配置。"""
    return load_config()


# ---------------------------------------------------------------------------
# 结构测试
# ---------------------------------------------------------------------------

class TestLoadDefaultConfig:
    """test_load_default_config：加载config/default.yaml，验证所有
    顶级键都存在。"""

    def test_top_level_keys(self, default_cfg: dict) -> None:
        expected = {"atr", "psar", "macd", "risk", "volatility"}
        assert expected.issubset(default_cfg.keys()), (
            f"Missing top-level keys. Got: {set(default_cfg.keys())}"
        )

    def test_atr_has_all_params(self, default_cfg: dict) -> None:
        atr_keys = {"short_period", "long_period", "sl_multiplier",
                    "tp_multiplier", "long_trail_multiplier"}
        assert atr_keys.issubset(default_cfg["atr"].keys())

    def test_psar_has_all_params(self, default_cfg: dict) -> None:
        assert {"step", "maximum"}.issubset(default_cfg["psar"].keys())

    def test_macd_has_all_params(self, default_cfg: dict) -> None:
        assert {
            "fast", "slow", "signal",
            "long_filter_enabled", "long_histogram_min",
            "long_histogram_min_bars",
            "short_filter_enabled", "short_histogram_max",
            "short_histogram_max_bars",
        }.issubset(default_cfg["macd"].keys())

    def test_trend_has_all_params(self, default_cfg: dict) -> None:
        assert {
            "long_ema_filter_enabled", "long_ema_period",
            "short_ema_filter_enabled", "short_ema_period",
            "ema_distance_filter_enabled",
            "long_close_ema_distance_min", "long_close_ema_distance_max",
            "short_close_ema_distance_min", "short_close_ema_distance_max",
        }.issubset(default_cfg["trend"].keys())

    def test_volatility_has_all_params(self, default_cfg: dict) -> None:
        assert {
            "atr_ratio_filter_enabled",
            "long_atr_ratio_min", "long_atr_ratio_max",
            "short_atr_ratio_min", "short_atr_ratio_max",
        }.issubset(default_cfg["volatility"].keys())

    def test_risk_has_all_params(self, default_cfg: dict) -> None:
        risk_keys = {"enable_long", "enable_short",
                     "short_fixed_trail_points", "buy_stop_offset_points",
                     "fixed_lot_size", "allow_hedging", "allow_pyramiding",
                     "pending_order_expiry_bars"}
        assert risk_keys.issubset(default_cfg["risk"].keys())


# ---------------------------------------------------------------------------
# 默认值正确性
# ---------------------------------------------------------------------------

class TestDefaultValuesCorrect:
    """test_default_values_correct：验证特定的默认值。"""

    def test_atr_short_period(self, default_cfg: dict) -> None:
        assert default_cfg["atr"]["short_period"] == 14

    def test_psar_step(self, default_cfg: dict) -> None:
        assert default_cfg["psar"]["step"] == 0.02

    def test_macd_fast(self, default_cfg: dict) -> None:
        assert default_cfg["macd"]["fast"] == 12

    def test_long_macd_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["macd"]["long_filter_enabled"] is False
        assert default_cfg["macd"]["long_histogram_min"] == 0.0
        assert default_cfg["macd"]["long_histogram_min_bars"] == 1

    def test_long_trend_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["trend"]["long_ema_filter_enabled"] is False
        assert default_cfg["trend"]["long_ema_period"] == 200

    def test_short_macd_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["macd"]["short_filter_enabled"] is False
        assert default_cfg["macd"]["short_histogram_max"] == 0.0
        assert default_cfg["macd"]["short_histogram_max_bars"] == 1

    def test_short_trend_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["trend"]["short_ema_filter_enabled"] is False
        assert default_cfg["trend"]["short_ema_period"] == 200

    def test_ema_distance_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["trend"]["ema_distance_filter_enabled"] is False
        assert default_cfg["trend"]["long_close_ema_distance_min"] == -50.0
        assert default_cfg["trend"]["long_close_ema_distance_max"] == 50.0
        assert default_cfg["trend"]["short_close_ema_distance_min"] == -50.0
        assert default_cfg["trend"]["short_close_ema_distance_max"] == 50.0

    def test_atr_ratio_filter_disabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["volatility"]["atr_ratio_filter_enabled"] is False
        assert default_cfg["volatility"]["long_atr_ratio_min"] == 0.80
        assert default_cfg["volatility"]["long_atr_ratio_max"] == 1.30
        assert default_cfg["volatility"]["short_atr_ratio_min"] == 0.80
        assert default_cfg["volatility"]["short_atr_ratio_max"] == 1.30

    def test_risk_fixed_lot_size(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["fixed_lot_size"] == 0.1

    def test_risk_allow_hedging(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["allow_hedging"] is False

    def test_risk_allow_pyramiding(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["allow_pyramiding"] is False

    def test_risk_pending_expiry(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["pending_order_expiry_bars"] == 5

    def test_direction_flags_enabled_by_default(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["enable_long"] is True
        assert default_cfg["risk"]["enable_short"] is True


# ---------------------------------------------------------------------------
# 缺失键合并（部分配置继承默认值）
# ---------------------------------------------------------------------------

class TestMissingKeyUsesDefault:
    """test_missing_key_uses_default：加载部分配置并验证
    缺失的部分从默认值中填充。"""

    def test_partial_atr_only(self, tmp_path) -> None:
        partial = tmp_path / "partial.yaml"
        partial.write_text("atr:\n  short_period: 20\n")
        cfg = load_config(str(partial))
        # 提供的值
        assert cfg["atr"]["short_period"] == 20
        # 默认值保留
        assert cfg["atr"]["long_period"] == 50
        assert cfg["psar"]["step"] == 0.02
        assert cfg["macd"]["fast"] == 12
        assert cfg["risk"]["fixed_lot_size"] == 0.1

    def test_partial_risk_only(self, tmp_path) -> None:
        partial = tmp_path / "partial.yaml"
        partial.write_text("risk:\n  fixed_lot_size: 1.0\n")
        cfg = load_config(str(partial))
        assert cfg["risk"]["fixed_lot_size"] == 1.0
        assert cfg["atr"]["short_period"] == 14

    def test_empty_user_config_returns_defaults(self, tmp_path) -> None:
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        cfg = load_config(str(empty))
        assert cfg == DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# 验证：无效的ATR周期
# ---------------------------------------------------------------------------

class TestInvalidAtrPeriodRejected:
    """test_invalid_atr_period_rejected：atr的short_period为0必须抛出异常。"""

    def test_short_period_zero(self) -> None:
        cfg = _make_cfg({"atr": {"short_period": 0}})
        with pytest.raises(ValueError, match="short_period"):
            _validate_config(cfg)

    def test_short_period_negative(self) -> None:
        cfg = _make_cfg({"atr": {"short_period": -5}})
        with pytest.raises(ValueError, match="short_period"):
            _validate_config(cfg)

    def test_long_period_zero(self) -> None:
        cfg = _make_cfg({"atr": {"long_period": 0}})
        with pytest.raises(ValueError, match="long_period"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# 验证：PSAR步长必须小于最大值
# ---------------------------------------------------------------------------

class TestInvalidPsarStepRejected:
    """test_invalid_psar_step_rejected：psar.step大于psar.maximum必须抛出异常。"""

    def test_step_greater_than_maximum(self) -> None:
        cfg = _make_cfg({"psar": {"step": 0.3, "maximum": 0.2}})
        with pytest.raises(ValueError, match="step"):
            _validate_config(cfg)

    def test_step_equals_maximum(self) -> None:
        cfg = _make_cfg({"psar": {"step": 0.2, "maximum": 0.2}})
        with pytest.raises(ValueError, match="step"):
            _validate_config(cfg)

    def test_step_less_than_maximum_ok(self) -> None:
        cfg = _make_cfg({"psar": {"step": 0.02, "maximum": 0.2}})
        _validate_config(cfg)  # 不应报错


# ---------------------------------------------------------------------------
# 验证：负数手数
# ---------------------------------------------------------------------------

class TestInvalidLotSizeRejected:
    """test_invalid_lot_size_rejected：负数手数必须抛出异常。"""

    def test_negative_lot_size(self) -> None:
        cfg = _make_cfg({"risk": {"fixed_lot_size": -0.1}})
        with pytest.raises(ValueError, match="fixed_lot_size"):
            _validate_config(cfg)

    def test_zero_lot_size(self) -> None:
        cfg = _make_cfg({"risk": {"fixed_lot_size": 0}})
        with pytest.raises(ValueError, match="fixed_lot_size"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# 所有数值参数均为正数
# ---------------------------------------------------------------------------

class TestAllNumericParamsPositive:
    """test_all_numeric_params_positive：验证每个数值参数大于0。"""

    # 使用默认配置作为参考——每个数值必须大于0
    NUMERIC_LEAVES = [
        ["atr", "short_period"],
        ["atr", "long_period"],
        ["atr", "sl_multiplier"],
        ["atr", "tp_multiplier"],
        ["atr", "long_trail_multiplier"],
        ["psar", "step"],
        ["psar", "maximum"],
        ["macd", "fast"],
        ["macd", "slow"],
        ["macd", "signal"],
        ["risk", "short_fixed_trail_points"],
        ["risk", "buy_stop_offset_points"],
        ["risk", "fixed_lot_size"],
        ["risk", "pending_order_expiry_bars"],
    ]

    def test_all_positive(self, default_cfg: dict) -> None:
        for keys in self.NUMERIC_LEAVES:
            val = _deep_get(default_cfg, keys)
            assert isinstance(val, (int, float)), f"{'.'.join(keys)} is not numeric"
            assert val > 0, f"{'.'.join(keys)} == {val}, expected > 0"


# ---------------------------------------------------------------------------
# 布尔参数必须为布尔类型
# ---------------------------------------------------------------------------

class TestBooleanParamsValid:
    """test_boolean_params_valid：allow_hedging和allow_pyramiding必须是布尔类型。"""

    BOOL_KEYS = [
        ["risk", "allow_hedging"],
        ["risk", "allow_pyramiding"],
    ]

    def test_are_boolean(self, default_cfg: dict) -> None:
        for keys in self.BOOL_KEYS:
            val = _deep_get(default_cfg, keys)
            assert isinstance(val, bool), f"{'.'.join(keys)} is {type(val)}, expected bool"

    def test_non_bool_rejected(self) -> None:
        cfg = _make_cfg({"risk": {"allow_hedging": "yes"}})
        with pytest.raises(ValueError, match="allow_hedging"):
            _validate_config(cfg)

    def test_integer_rejected(self) -> None:
        cfg = _make_cfg({"risk": {"allow_pyramiding": 1}})
        with pytest.raises(ValueError, match="allow_pyramiding"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# 验证：整数字段必须为整数
# ---------------------------------------------------------------------------

class TestIntegerParamsAreWholeNumbers:
    """ATR周期、MACD周期、过期K线数必须是整数。"""

    INT_KEYS = [
        ["atr", "short_period"],
        ["atr", "long_period"],
        ["macd", "fast"],
        ["macd", "slow"],
        ["macd", "signal"],
        ["risk", "pending_order_expiry_bars"],
    ]

    def test_float_rejected(self) -> None:
        for keys in self.INT_KEYS:
            cfg = _make_cfg(_nested_set(keys, 12.5))
            with pytest.raises(ValueError, match=keys[-1]):
                _validate_config(cfg)


# ---------------------------------------------------------------------------
# 验证：空头追踪止损/买入止损偏移量大于0
# ---------------------------------------------------------------------------

class TestTrailingAndOffsetPositive:
    """short_fixed_trail_points和buy_stop_offset_points必须大于0。"""

    def test_trail_points_zero(self) -> None:
        cfg = _make_cfg({"risk": {"short_fixed_trail_points": 0}})
        with pytest.raises(ValueError, match="short_fixed_trail_points"):
            _validate_config(cfg)

    def test_offset_negative(self) -> None:
        cfg = _make_cfg({"risk": {"buy_stop_offset_points": -1}})
        with pytest.raises(ValueError, match="buy_stop_offset_points"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _make_cfg(overrides: dict) -> dict:
    """从DEFAULT_CONFIG开始创建配置字典，然后叠加
    *overrides*（一层嵌套，例如{'atr': {'short_period': 0}}）。"""
    cfg = _deep_merge(DEFAULT_CONFIG, overrides)
    return cfg


def _deep_get(d: dict, keys: list) -> object:
    """遍历嵌套字典，例如_deep_get(d, ['atr', 'short_period'])。"""
    for k in keys:
        d = d[k]
    return d


def _nested_set(keys: list, value: object) -> dict:
    """为单个叶子路径构建嵌套字典，例如
    _nested_set(['atr', 'short_period'], 12.5) -> {'atr': {'short_period': 12.5}}。
    """
    result = {}
    current = result
    for k in keys[:-1]:
        current[k] = {}
        current = current[k]
    current[keys[-1]] = value
    return result


def _deep_merge(base: dict, override: dict) -> dict:
    """将*override*递归合并到*base*的*副本*中。"""
    merged = {}
    for k in base:
        merged[k] = _deep_copy(base[k])
    for k in override:
        if k in merged and isinstance(merged[k], dict) and isinstance(override[k], dict):
            merged[k] = _deep_merge(merged[k], override[k])
        else:
            merged[k] = _deep_copy(override[k])
    return merged


def _deep_copy(obj: object) -> object:
    """对基本嵌套结构（字典、列表、标量）的简单深拷贝。"""
    if isinstance(obj, dict):
        return {k: _deep_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy(v) for v in obj]
    return obj
