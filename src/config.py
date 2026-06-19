"""YAML config loader with default merging and schema validation.

Provides:
    DEFAULT_CONFIG — authoritative default parameter dict.
    load_config(filepath)  — load YAML, deep-merge with defaults, validate.
    _validate_config(config)  — raises ValueError on invalid parameters.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

import yaml


# ---------------------------------------------------------------------------
# DEFAULT_CONFIG — single source of truth for all default values
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    "atr": {
        "short_period": 14,
        "long_period": 50,
        "sl_multiplier": 1.5,
        "tp_multiplier": 3.0,
        "long_trail_multiplier": 2.0,
    },
    "psar": {
        "step": 0.02,
        "maximum": 0.2,
    },
    "macd": {
        "fast": 12,
        "slow": 26,
        "signal": 9,
    },
    "risk": {
        "short_fixed_trail_points": 200,
        "buy_stop_offset_points": 20,
        "fixed_lot_size": 0.1,
        "allow_hedging": False,
        "allow_pyramiding": False,
        "pending_order_expiry_bars": 5,
    },
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(filepath: str = "config/default.yaml") -> dict:
    """Load a YAML config file, deep-merge with DEFAULT_CONFIG, and validate.

    Args:
        filepath: Path to the YAML configuration file.
                  Defaults to ``config/default.yaml``.

    Returns:
        A validated configuration dictionary with all keys present.

    Raises:
        FileNotFoundError: If *filepath* does not exist.
        ValueError:        If the merged config fails validation.
    """
    with open(filepath, "r") as fh:
        user_cfg: dict = yaml.safe_load(fh) or {}

    merged = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), user_cfg)
    _validate_config(merged)
    return merged


def _validate_config(config: dict) -> None:
    """Validate *config* in-place, raising ``ValueError`` on invalid values."""

    # ------------------------------------------------------------------
    # Helper predicates
    # ------------------------------------------------------------------
    def _fail(name: str, msg: str) -> None:
        raise ValueError(f"Invalid config: {name} {msg}")

    def _must_be_positive(val: object, name: str) -> None:
        if not isinstance(val, (int, float)):
            _fail(name, f"must be numeric, got {type(val).__name__}")
        if val <= 0:
            _fail(name, f"must be > 0, got {val}")

    def _must_be_int(val: object, name: str) -> None:
        # Allow floats that represent whole numbers (e.g. 14.0)
        if isinstance(val, float) and val == int(val):
            return
        if not isinstance(val, int):
            _fail(name, f"must be an integer, got {type(val).__name__} ({val})")

    def _must_be_bool(val: object, name: str) -> None:
        if not isinstance(val, bool):
            _fail(name, f"must be a boolean, got {type(val).__name__} ({val})")

    # ------------------------------------------------------------------
    # ATR
    # ------------------------------------------------------------------
    atr = config.get("atr", {})
    for period_key in ("short_period", "long_period"):
        _must_be_positive(atr.get(period_key, 0), f"atr.{period_key}")
        _must_be_int(atr.get(period_key, 0), f"atr.{period_key}")

    for float_key in ("sl_multiplier", "tp_multiplier", "long_trail_multiplier"):
        _must_be_positive(atr.get(float_key, 0), f"atr.{float_key}")

    # ------------------------------------------------------------------
    # PSAR
    # ------------------------------------------------------------------
    psar = config.get("psar", {})
    _must_be_positive(psar.get("step", 0), "psar.step")
    _must_be_positive(psar.get("maximum", 0), "psar.maximum")

    if psar.get("step", 0) >= psar.get("maximum", 0):
        _fail("psar.step", f"({psar['step']}) must be < psar.maximum ({psar['maximum']})")

    # ------------------------------------------------------------------
    # MACD
    # ------------------------------------------------------------------
    macd = config.get("macd", {})
    for int_key in ("fast", "slow", "signal"):
        _must_be_positive(macd.get(int_key, 0), f"macd.{int_key}")
        _must_be_int(macd.get(int_key, 0), f"macd.{int_key}")

    # ------------------------------------------------------------------
    # Risk
    # ------------------------------------------------------------------
    risk = config.get("risk", {})

    _must_be_positive(risk.get("fixed_lot_size", 0), "risk.fixed_lot_size")
    _must_be_positive(risk.get("short_fixed_trail_points", 0),
                      "risk.short_fixed_trail_points")
    _must_be_positive(risk.get("buy_stop_offset_points", 0),
                      "risk.buy_stop_offset_points")
    _must_be_positive(risk.get("pending_order_expiry_bars", 0),
                      "risk.pending_order_expiry_bars")
    _must_be_int(risk.get("pending_order_expiry_bars", 0),
                 "risk.pending_order_expiry_bars")

    _must_be_bool(risk.get("allow_hedging", False), "risk.allow_hedging")
    _must_be_bool(risk.get("allow_pyramiding", False), "risk.allow_pyramiding")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (mutates *base*).

    For keys present in both *base* and *override*:
      - If both values are dicts, recurse.
      - Otherwise *override* wins.
    """
    for key in override:
        if key in base and isinstance(base[key], dict) and isinstance(override[key], dict):
            _deep_merge(base[key], override[key])
        else:
            base[key] = override[key]
    return base
