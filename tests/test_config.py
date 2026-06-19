"""Tests for the YAML config loader (src/config.py)."""

from __future__ import annotations

import pytest

from src.config import DEFAULT_CONFIG, _validate_config, load_config


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_cfg() -> dict:
    """Return the config loaded from config/default.yaml."""
    return load_config()


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------

class TestLoadDefaultConfig:
    """test_load_default_config: load config/default.yaml, verify all
    top-level keys exist."""

    def test_top_level_keys(self, default_cfg: dict) -> None:
        expected = {"atr", "psar", "macd", "risk"}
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
        assert {"fast", "slow", "signal"}.issubset(default_cfg["macd"].keys())

    def test_risk_has_all_params(self, default_cfg: dict) -> None:
        risk_keys = {"short_fixed_trail_points", "buy_stop_offset_points",
                     "fixed_lot_size", "allow_hedging", "allow_pyramiding",
                     "pending_order_expiry_bars"}
        assert risk_keys.issubset(default_cfg["risk"].keys())


# ---------------------------------------------------------------------------
# Default value correctness
# ---------------------------------------------------------------------------

class TestDefaultValuesCorrect:
    """test_default_values_correct: verify specific default values."""

    def test_atr_short_period(self, default_cfg: dict) -> None:
        assert default_cfg["atr"]["short_period"] == 14

    def test_psar_step(self, default_cfg: dict) -> None:
        assert default_cfg["psar"]["step"] == 0.02

    def test_macd_fast(self, default_cfg: dict) -> None:
        assert default_cfg["macd"]["fast"] == 12

    def test_risk_fixed_lot_size(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["fixed_lot_size"] == 0.1

    def test_risk_allow_hedging(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["allow_hedging"] is False

    def test_risk_allow_pyramiding(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["allow_pyramiding"] is False

    def test_risk_pending_expiry(self, default_cfg: dict) -> None:
        assert default_cfg["risk"]["pending_order_expiry_bars"] == 5


# ---------------------------------------------------------------------------
# Missing-key merging (partial config inherits defaults)
# ---------------------------------------------------------------------------

class TestMissingKeyUsesDefault:
    """test_missing_key_uses_default: load a partial config and verify
    missing sections are filled from defaults."""

    def test_partial_atr_only(self, tmp_path) -> None:
        partial = tmp_path / "partial.yaml"
        partial.write_text("atr:\n  short_period: 20\n")
        cfg = load_config(str(partial))
        # Provided value
        assert cfg["atr"]["short_period"] == 20
        # Defaults preserved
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
# Validation: invalid ATR period
# ---------------------------------------------------------------------------

class TestInvalidAtrPeriodRejected:
    """test_invalid_atr_period_rejected: atr short_period = 0 must raise."""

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
# Validation: PSAR step must be < maximum
# ---------------------------------------------------------------------------

class TestInvalidPsarStepRejected:
    """test_invalid_psar_step_rejected: psar.step > psar.maximum must raise."""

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
        _validate_config(cfg)  # no error


# ---------------------------------------------------------------------------
# Validation: negative lot size
# ---------------------------------------------------------------------------

class TestInvalidLotSizeRejected:
    """test_invalid_lot_size_rejected: negative lot size must raise."""

    def test_negative_lot_size(self) -> None:
        cfg = _make_cfg({"risk": {"fixed_lot_size": -0.1}})
        with pytest.raises(ValueError, match="fixed_lot_size"):
            _validate_config(cfg)

    def test_zero_lot_size(self) -> None:
        cfg = _make_cfg({"risk": {"fixed_lot_size": 0}})
        with pytest.raises(ValueError, match="fixed_lot_size"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# All numeric params are positive
# ---------------------------------------------------------------------------

class TestAllNumericParamsPositive:
    """test_all_numeric_params_positive: verify every numeric param > 0."""

    # Use the default config as reference — every numeric value must be > 0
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
# Boolean params are boolean
# ---------------------------------------------------------------------------

class TestBooleanParamsValid:
    """test_boolean_params_valid: allow_hedging and allow_pyramiding are bool."""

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
# Validation: integer fields must be whole numbers
# ---------------------------------------------------------------------------

class TestIntegerParamsAreWholeNumbers:
    """ATR periods, MACD periods, expiry bars must be integers."""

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
# Validation: short trailing / buy stop offset > 0
# ---------------------------------------------------------------------------

class TestTrailingAndOffsetPositive:
    """short_fixed_trail_points and buy_stop_offset_points must be > 0."""

    def test_trail_points_zero(self) -> None:
        cfg = _make_cfg({"risk": {"short_fixed_trail_points": 0}})
        with pytest.raises(ValueError, match="short_fixed_trail_points"):
            _validate_config(cfg)

    def test_offset_negative(self) -> None:
        cfg = _make_cfg({"risk": {"buy_stop_offset_points": -1}})
        with pytest.raises(ValueError, match="buy_stop_offset_points"):
            _validate_config(cfg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cfg(overrides: dict) -> dict:
    """Create a config dict starting from DEFAULT_CONFIG, then overlay
    *overrides* (one level of nesting, e.g. {'atr': {'short_period': 0}})."""
    cfg = _deep_merge(DEFAULT_CONFIG, overrides)
    return cfg


def _deep_get(d: dict, keys: list) -> object:
    """Traverse nested dicts, e.g. _deep_get(d, ['atr', 'short_period'])."""
    for k in keys:
        d = d[k]
    return d


def _nested_set(keys: list, value: object) -> dict:
    """Build a nested dict for a single leaf path, e.g.
    _nested_set(['atr', 'short_period'], 12.5) -> {'atr': {'short_period': 12.5}}.
    """
    result = {}
    current = result
    for k in keys[:-1]:
        current[k] = {}
        current = current[k]
    current[keys[-1]] = value
    return result


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a *copy* of *base*."""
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
    """Simple deep copy for basic nested structures (dicts, lists, scalars)."""
    if isinstance(obj, dict):
        return {k: _deep_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy(v) for v in obj]
    return obj
