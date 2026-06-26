"""YAML配置加载器，支持默认值合并与模式验证。

提供:
    DEFAULT_CONFIG — 权威默认参数字典。
    load_config(filepath)  — 加载YAML，与默认值深度合并，验证。
    _validate_config(config)  — 对无效参数抛出ValueError。
"""

from __future__ import annotations

import copy
from typing import Any, Dict

import yaml


# ---------------------------------------------------------------------------
# DEFAULT_CONFIG — 所有默认值的单一权威来源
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
        "long_filter_enabled": False,
        "long_histogram_min": 0.0,
        "long_histogram_min_bars": 1,
        "short_filter_enabled": False,
        "short_histogram_max": 0.0,
        "short_histogram_max_bars": 1,
    },
    "trend": {
        "long_ema_filter_enabled": False,
        "long_ema_period": 200,
        "short_ema_filter_enabled": False,
        "short_ema_period": 200,
        "ema_distance_filter_enabled": False,
        "long_close_ema_distance_min": -50.0,
        "long_close_ema_distance_max": 50.0,
        "short_close_ema_distance_min": -50.0,
        "short_close_ema_distance_max": 50.0,
    },
    "volatility": {
        "atr_ratio_filter_enabled": False,
        "long_atr_ratio_min": 0.80,
        "long_atr_ratio_max": 1.30,
        "short_atr_ratio_min": 0.80,
        "short_atr_ratio_max": 1.30,
    },
    "risk": {
        "enable_long": True,
        "enable_short": True,
        "short_fixed_trail_points": 200,
        "buy_stop_offset_points": 20,
        "long_entry_price_mode": "signal_high",
        "fixed_lot_size": 0.1,
        "position_sizing": "risk_pct",
        "risk_per_trade_pct": 1.0,
        "min_lot_size": 0.01,
        "max_lot_size": 10.0,
        "lot_step": 0.01,
        "allow_hedging": False,
        "allow_pyramiding": False,
        "pending_order_expiry_bars": 5,
    },
    "execution": {
        "entry_commission": 3.5,
        "exit_commission": 3.5,
        "spread_points": 10,
        "slippage_points": 2,
        "long_swap_per_lot_per_day": -30.0,
        "short_swap_per_lot_per_day": -10.0,
    },
    "news_filter": {
        "enabled": True,
        "avoid_windows": [
            {
                "name": "美国重要数据默认窗口",
                "weekday": 4,
                "start": "20:00",
                "end": "22:00",
            },
        ],
    },
}

# ---------------------------------------------------------------------------
# 公共API
# ---------------------------------------------------------------------------

def load_config(filepath: str = "config/default.yaml") -> dict:
    """加载YAML配置文件，与DEFAULT_CONFIG深度合并，并验证。

    参数:
        filepath: YAML配置文件的路径。
                  默认为 ``config/default.yaml``。

    返回:
        经过验证的配置字典，包含所有键。

    抛出:
        FileNotFoundError: 如果*filepath*不存在。
        ValueError:        如果合并后的配置验证失败。
    """
    with open(filepath, "r") as fh:
        user_cfg: dict = yaml.safe_load(fh) or {}

    merged = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), user_cfg)
    _validate_config(merged)
    return merged


def _validate_config(config: dict) -> None:
    """原地验证*config*，对无效值抛出``ValueError``。"""

    # ------------------------------------------------------------------
    # 辅助谓词
    # ------------------------------------------------------------------
    def _fail(name: str, msg: str) -> None:
        raise ValueError(f"配置无效: {name} {msg}")

    def _must_be_positive(val: object, name: str) -> None:
        if not isinstance(val, (int, float)):
            _fail(name, f"必须是数字，实际为 {type(val).__name__}")
        if val <= 0:
            _fail(name, f"必须 > 0，实际为 {val}")

    def _must_be_int(val: object, name: str) -> None:
        # 允许表示整数的浮点数（例如14.0）
        if isinstance(val, float) and val == int(val):
            return
        if not isinstance(val, int):
            _fail(name, f"必须是整数，实际为 {type(val).__name__} ({val})")

    def _must_be_bool(val: object, name: str) -> None:
        if not isinstance(val, bool):
            _fail(name, f"必须是布尔值，实际为 {type(val).__name__} ({val})")

    # ------------------------------------------------------------------
    # ATR验证
    # ------------------------------------------------------------------
    atr = config.get("atr", {})
    for period_key in ("short_period", "long_period"):
        _must_be_positive(atr.get(period_key, 0), f"atr.{period_key}")
        _must_be_int(atr.get(period_key, 0), f"atr.{period_key}")

    for float_key in ("sl_multiplier", "tp_multiplier", "long_trail_multiplier"):
        _must_be_positive(atr.get(float_key, 0), f"atr.{float_key}")

    # ------------------------------------------------------------------
    # PSAR验证
    # ------------------------------------------------------------------
    psar = config.get("psar", {})
    _must_be_positive(psar.get("step", 0), "psar.step")
    _must_be_positive(psar.get("maximum", 0), "psar.maximum")

    if psar.get("step", 0) >= psar.get("maximum", 0):
        _fail("psar.step", f"({psar['step']}) 必须小于 psar.maximum ({psar['maximum']})")

    # ------------------------------------------------------------------
    # MACD验证
    # ------------------------------------------------------------------
    macd = config.get("macd", {})
    for int_key in ("fast", "slow", "signal"):
        _must_be_positive(macd.get(int_key, 0), f"macd.{int_key}")
        _must_be_int(macd.get(int_key, 0), f"macd.{int_key}")
    _must_be_bool(macd.get("long_filter_enabled", False),
                  "macd.long_filter_enabled")
    _must_be_bool(macd.get("short_filter_enabled", False),
                  "macd.short_filter_enabled")
    if not isinstance(macd.get("long_histogram_min", 0.0), (int, float)):
        _fail("macd.long_histogram_min", "必须是数字")
    if not isinstance(macd.get("short_histogram_max", 0.0), (int, float)):
        _fail("macd.short_histogram_max", "必须是数字")
    _must_be_positive(macd.get("long_histogram_min_bars", 1),
                      "macd.long_histogram_min_bars")
    _must_be_int(macd.get("long_histogram_min_bars", 1),
                 "macd.long_histogram_min_bars")
    _must_be_positive(macd.get("short_histogram_max_bars", 1),
                      "macd.short_histogram_max_bars")
    _must_be_int(macd.get("short_histogram_max_bars", 1),
                 "macd.short_histogram_max_bars")

    # ------------------------------------------------------------------
    # 趋势过滤验证
    # ------------------------------------------------------------------
    trend = config.get("trend", {})
    _must_be_bool(trend.get("long_ema_filter_enabled", False),
                  "trend.long_ema_filter_enabled")
    _must_be_bool(trend.get("short_ema_filter_enabled", False),
                  "trend.short_ema_filter_enabled")
    _must_be_bool(trend.get("ema_distance_filter_enabled", False),
                  "trend.ema_distance_filter_enabled")
    _must_be_positive(trend.get("long_ema_period", 200),
                      "trend.long_ema_period")
    _must_be_int(trend.get("long_ema_period", 200),
                 "trend.long_ema_period")
    _must_be_positive(trend.get("short_ema_period", 200),
                      "trend.short_ema_period")
    _must_be_int(trend.get("short_ema_period", 200),
                 "trend.short_ema_period")
    for key in (
        "long_close_ema_distance_min",
        "long_close_ema_distance_max",
        "short_close_ema_distance_min",
        "short_close_ema_distance_max",
    ):
        if not isinstance(trend.get(key, 0.0), (int, float)):
            _fail(f"trend.{key}", "必须是数字")
    if trend.get("long_close_ema_distance_min", 0) > trend.get("long_close_ema_distance_max", 0):
        _fail("trend.long_close_ema_distance_min", "必须 <= trend.long_close_ema_distance_max")
    if trend.get("short_close_ema_distance_min", 0) > trend.get("short_close_ema_distance_max", 0):
        _fail("trend.short_close_ema_distance_min", "必须 <= trend.short_close_ema_distance_max")

    # ------------------------------------------------------------------
    # 波动率过滤验证
    # ------------------------------------------------------------------
    volatility = config.get("volatility", {})
    _must_be_bool(volatility.get("atr_ratio_filter_enabled", False),
                  "volatility.atr_ratio_filter_enabled")
    for key in (
        "long_atr_ratio_min",
        "long_atr_ratio_max",
        "short_atr_ratio_min",
        "short_atr_ratio_max",
    ):
        _must_be_positive(volatility.get(key, 0), f"volatility.{key}")
    if volatility.get("long_atr_ratio_min", 0) > volatility.get("long_atr_ratio_max", 0):
        _fail("volatility.long_atr_ratio_min", "必须 <= volatility.long_atr_ratio_max")
    if volatility.get("short_atr_ratio_min", 0) > volatility.get("short_atr_ratio_max", 0):
        _fail("volatility.short_atr_ratio_min", "必须 <= volatility.short_atr_ratio_max")

    # ------------------------------------------------------------------
    # 风险验证
    # ------------------------------------------------------------------
    risk = config.get("risk", {})

    _must_be_bool(risk.get("enable_long", True), "risk.enable_long")
    _must_be_bool(risk.get("enable_short", True), "risk.enable_short")
    _must_be_positive(risk.get("fixed_lot_size", 0), "risk.fixed_lot_size")
    _must_be_positive(risk.get("risk_per_trade_pct", 0), "risk.risk_per_trade_pct")
    _must_be_positive(risk.get("min_lot_size", 0), "risk.min_lot_size")
    _must_be_positive(risk.get("max_lot_size", 0), "risk.max_lot_size")
    _must_be_positive(risk.get("lot_step", 0), "risk.lot_step")
    if risk.get("min_lot_size", 0) > risk.get("max_lot_size", 0):
        _fail("risk.min_lot_size", "必须 <= risk.max_lot_size")
    if risk.get("position_sizing") not in ("fixed", "risk_pct"):
        _fail("risk.position_sizing", "必须是 'fixed' 或 'risk_pct'")
    if risk.get("long_entry_price_mode") not in ("signal_high", "sar"):
        _fail("risk.long_entry_price_mode", "必须是 'signal_high' 或 'sar'")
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

    # ------------------------------------------------------------------
    # 执行成本验证
    # ------------------------------------------------------------------
    execution = config.get("execution", {})
    for key in (
        "entry_commission",
        "exit_commission",
        "spread_points",
        "slippage_points",
    ):
        if not isinstance(execution.get(key, 0), (int, float)):
            _fail(f"execution.{key}", f"必须是数字，实际为 {type(execution.get(key)).__name__}")
        if execution.get(key, 0) < 0:
            _fail(f"execution.{key}", f"必须 >= 0，实际为 {execution[key]}")

    for key in ("long_swap_per_lot_per_day", "short_swap_per_lot_per_day"):
        if not isinstance(execution.get(key, 0), (int, float)):
            _fail(f"execution.{key}", f"必须是数字，实际为 {type(execution.get(key)).__name__}")

    # ------------------------------------------------------------------
    # 重要数据过滤验证
    # ------------------------------------------------------------------
    news_filter = config.get("news_filter", {})
    _must_be_bool(news_filter.get("enabled", False), "news_filter.enabled")
    windows = news_filter.get("avoid_windows", [])
    if not isinstance(windows, list):
        _fail("news_filter.avoid_windows", "必须是列表")
    for idx, window in enumerate(windows):
        if not isinstance(window, dict):
            _fail(f"news_filter.avoid_windows[{idx}]", "必须是字典")
        weekday = window.get("weekday")
        if weekday is not None:
            _must_be_int(weekday, f"news_filter.avoid_windows[{idx}].weekday")
            if weekday < 0 or weekday > 6:
                _fail(f"news_filter.avoid_windows[{idx}].weekday", "必须在 0..6 之间")
        for key in ("start", "end"):
            val = window.get(key)
            if not isinstance(val, str) or not _is_hhmm(val):
                _fail(f"news_filter.avoid_windows[{idx}].{key}", "必须是 HH:MM 格式")


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """递归地将*override*合并到*base*中（会修改*base*）。

    对于同时在*base*和*override*中存在的键:
      - 如果两个值都是字典，则递归合并。
      - 否则*override*的值胜出。
    """
    for key in override:
        if key in base and isinstance(base[key], dict) and isinstance(override[key], dict):
            _deep_merge(base[key], override[key])
        else:
            base[key] = override[key]
    return base


def _is_hhmm(value: str) -> bool:
    """验证 HH:MM 时间字符串。"""
    try:
        hour_s, minute_s = value.split(":", 1)
        hour = int(hour_s)
        minute = int(minute_s)
    except (ValueError, AttributeError):
        return False
    return 0 <= hour <= 23 and 0 <= minute <= 59
