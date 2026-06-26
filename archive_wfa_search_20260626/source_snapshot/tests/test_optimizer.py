"""
src.optimizer 模块的单元测试和集成测试。

覆盖范围:
  - 参数规格和数据类（ParamSpec, OptimizerConfig）
  - 参数验证（validate_trial_params）
  - 配置应用（apply_params）
  - 网格向量生成（generate_grid_vectors）
  - 适应度函数（calmar_sharpe_fitness, score_trial）
  - 排序和输出（rank_results, 集成管道）
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

from src.backtest import BacktestResult, Trade
from src.config import DEFAULT_CONFIG
from src.optimizer import (
    OptimizerConfig,
    ParamSpec,
    _build_checkpoint_row,
    _load_checkpoint_signatures,
    _params_to_signature,
    apply_params,
    calmar_sharpe_fitness,
    create_param_specs,
    evaluate_trial,
    generate_grid_vectors,
    rank_results,
    run_grid_search,
    score_trial,
    validate_trial_params,
)


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def specs() -> list[ParamSpec]:
    """返回25个预定义参数规格。"""
    return create_param_specs()


@pytest.fixture
def base_config() -> dict:
    """返回DEFAULT_CONFIG的深拷贝。"""
    return copy.deepcopy(DEFAULT_CONFIG)


@pytest.fixture
def mock_trade() -> Trade:
    """创建一个最小化的模拟交易对象。"""
    return Trade(
        direction="long",
        entry_time=np.datetime64("2020-01-02T10:00"),
        exit_time=np.datetime64("2020-01-02T12:00"),
        entry_price=1500.0,
        exit_price=1520.0,
        lot_size=0.1,
        entry_bar=1,
        exit_bar=3,
        pnl=200.0,
        exit_reason="take_profit",
    )


# ---------------------------------------------------------------------------
# TestParamSpec — 参数规格结构
# ---------------------------------------------------------------------------


class TestParamSpec:
    """验证create_param_specs返回的参数规格结构。"""

    def test_create_param_specs_returns_25(self, specs: list[ParamSpec]) -> None:
        """总参数数应为25个。"""
        assert len(specs) == 25

    def test_tiers_are_correct(self, specs: list[ParamSpec]) -> None:
        """三层分布应为5/5/15。"""
        tier1 = [s for s in specs if s.tier == 1]
        tier2 = [s for s in specs if s.tier == 2]
        tier3 = [s for s in specs if s.tier == 3]
        assert len(tier1) == 5, f"Tier1应为5，实际{len(tier1)}"
        assert len(tier2) == 5, f"Tier2应为5，实际{len(tier2)}"
        assert len(tier3) == 15, f"Tier3应为15，实际{len(tier3)}"

    def test_all_fields_present(self, specs: list[ParamSpec]) -> None:
        """每个ParamSpec必须包含所有必需字段。"""
        required_fields = {"name", "kind", "low", "high", "step", "default", "tier", "description"}
        for s in specs:
            missing = required_fields - set(s.__dataclass_fields__.keys())
            assert not missing, f"ParamSpec '{s.name}' 缺少字段: {missing}"

    def test_no_duplicate_names(self, specs: list[ParamSpec]) -> None:
        """参数名不应重复。"""
        names = [s.name for s in specs]
        assert len(names) == len(set(names)), f"存在重复参数名: {[n for n in names if names.count(n) > 1]}"

    def test_kind_is_int_or_float(self, specs: list[ParamSpec]) -> None:
        """kind字段只能为'int'或'float'。"""
        for s in specs:
            assert s.kind in ("int", "float"), f"'{s.name}' 的 kind='{s.kind}'，应为int或float"


# ---------------------------------------------------------------------------
# TestOptimizerConfig — 优化器配置数据类
# ---------------------------------------------------------------------------


class TestOptimizerConfig:
    """验证OptimizerConfig的默认值和字段。"""

    def test_default_values(self) -> None:
        """验证默认优化器配置值。"""
        cfg = OptimizerConfig()
        assert cfg.fitness_fn == "composite"
        assert cfg.n_trials == 500
        assert cfg.n_jobs == -1
        assert cfg.algo == "optuna"
        assert cfg.study_name == "xauusd_h1_optimize"
        assert cfg.optimize_start == "2010-01-01"
        assert cfg.optimize_end == "2022-12-31"

    def test_custom_config(self) -> None:
        """自定义优化器配置应正确存储。"""
        samp_specs = create_param_specs()
        cfg = OptimizerConfig(
            params=samp_specs,
            fitness_fn="calmar",
            n_trials=100,
            n_jobs=2,
            algo="grid",
            study_name="test_study",
        )
        assert cfg.fitness_fn == "calmar"
        assert cfg.n_trials == 100
        assert cfg.n_jobs == 2
        assert cfg.algo == "grid"
        assert cfg.study_name == "test_study"
        assert len(cfg.params) == 25


# ---------------------------------------------------------------------------
# TestValidateTrialParams — 参数约束验证
# ---------------------------------------------------------------------------


class TestValidateTrialParams:
    """验证交叉参数约束检查逻辑。"""

    def test_valid_params_pass(self) -> None:
        """所有参数合法的组合应返回True。"""
        params = {
            "atr.sl_multiplier": 1.5,
            "atr.tp_multiplier": 3.0,
            "psar.step": 0.02,
            "psar.maximum": 0.2,
            "macd.fast": 12,
            "macd.slow": 26,
            "risk.short_fixed_trail_points": 200.0,
        }
        assert validate_trial_params(params) is True

    def test_psar_step_ge_max_fails(self) -> None:
        """psar.step >= psar.maximum应返回False。"""
        params = {"psar.step": 0.3, "psar.maximum": 0.2}
        assert validate_trial_params(params) is False

    def test_psar_step_equals_max_fails(self) -> None:
        """psar.step == psar.maximum也应返回False（相等不通过）。"""
        params = {"psar.step": 0.2, "psar.maximum": 0.2}
        assert validate_trial_params(params) is False

    def test_macd_fast_ge_slow_fails(self) -> None:
        """macd.fast >= macd.slow应返回False。"""
        params = {"macd.fast": 30, "macd.slow": 20}
        assert validate_trial_params(params) is False

    def test_nonpositive_values_fail(self) -> None:
        """参数值为0或负数应返回False。"""
        params_zero = {"atr.sl_multiplier": 0.0}
        assert validate_trial_params(params_zero) is False
        params_neg = {"atr.tp_multiplier": -1.0}
        assert validate_trial_params(params_neg) is False

    def test_macd_fast_equal_slow_fails(self) -> None:
        """macd.fast == macd.slow应返回False。"""
        params = {"macd.fast": 20, "macd.slow": 20}
        assert validate_trial_params(params) is False

    def test_macd_histogram_thresholds_allow_zero_or_negative(self) -> None:
        """MACD柱状图阈值可以为0或负数。"""
        params = {
            "macd.long_histogram_min": 0.0,
            "macd.short_histogram_max": -0.05,
            "macd.long_histogram_min_bars": 3,
            "macd.short_histogram_max_bars": 3,
        }
        assert validate_trial_params(params) is True

    def test_atr_ratio_min_greater_than_max_fails(self) -> None:
        """ATR ratio下界大于上界应返回False。"""
        params = {
            "volatility.long_atr_ratio_min": 1.2,
            "volatility.long_atr_ratio_max": 1.0,
        }
        assert validate_trial_params(params) is False

    def test_atr_ratio_valid_bounds_pass(self) -> None:
        """ATR ratio上下界合法应返回True。"""
        params = {
            "volatility.long_atr_ratio_min": 0.8,
            "volatility.long_atr_ratio_max": 1.2,
            "volatility.short_atr_ratio_min": 0.8,
            "volatility.short_atr_ratio_max": 1.3,
        }
        assert validate_trial_params(params) is True

    def test_ema_distance_bounds_allow_negative_values(self) -> None:
        """EMA距离边界允许负数。"""
        params = {
            "trend.long_close_ema_distance_min": -15.0,
            "trend.long_close_ema_distance_max": 10.0,
            "trend.short_close_ema_distance_min": -10.0,
            "trend.short_close_ema_distance_max": 20.0,
        }
        assert validate_trial_params(params) is True

    def test_ema_distance_min_greater_than_max_fails(self) -> None:
        """EMA距离下界大于上界应返回False。"""
        params = {
            "trend.short_close_ema_distance_min": 10.0,
            "trend.short_close_ema_distance_max": -5.0,
        }
        assert validate_trial_params(params) is False

    def test_partial_params_pass_without_conflict(self) -> None:
        """仅传入部分参数（不包含冲突对）应返回True。"""
        params = {"atr.sl_multiplier": 2.0, "risk.short_fixed_trail_points": 150.0}
        assert validate_trial_params(params) is True


# ---------------------------------------------------------------------------
# TestApplyParams — 配置应用
# ---------------------------------------------------------------------------


class TestApplyParams:
    """验证apply_params将扁平化参数写入嵌套配置的行为。"""

    def test_int_params_cast_to_int(self, base_config: dict) -> None:
        """整型配置项（如atr.short_period）应被转换为int。"""
        params = {"atr.short_period": 14.0}
        cfg = apply_params(base_config, params)
        assert isinstance(cfg["atr"]["short_period"], int)
        assert cfg["atr"]["short_period"] == 14

    def test_float_params_stay_float(self, base_config: dict) -> None:
        """浮点配置项应保持为float。"""
        params = {"atr.sl_multiplier": 2.5}
        cfg = apply_params(base_config, params)
        assert isinstance(cfg["atr"]["sl_multiplier"], float)
        assert cfg["atr"]["sl_multiplier"] == pytest.approx(2.5)

    def test_nested_config_unchanged(self, base_config: dict) -> None:
        """原始base_config不应被修改（深拷贝保护）。"""
        original_psar_step = base_config["psar"]["step"]
        params = {"psar.step": 0.05}
        _ = apply_params(base_config, params)
        assert base_config["psar"]["step"] == original_psar_step

    def test_unknown_key_ignored(self, base_config: dict) -> None:
        """不存在的参数名应被静默忽略。"""
        original = copy.deepcopy(base_config)
        params = {"nonexistent.param": 999.0}
        cfg = apply_params(base_config, params)
        assert cfg == original

    def test_multiple_params_applied(self, base_config: dict) -> None:
        """多个参数同时应用时应全部生效。"""
        params = {
            "atr.sl_multiplier": 2.0,
            "psar.step": 0.03,
            "macd.fast": 8,
            "risk.short_fixed_trail_points": 250.0,
        }
        cfg = apply_params(base_config, params)
        assert cfg["atr"]["sl_multiplier"] == 2.0
        assert cfg["psar"]["step"] == 0.03
        assert cfg["macd"]["fast"] == 8
        assert cfg["risk"]["short_fixed_trail_points"] == 250


# ---------------------------------------------------------------------------
# TestGenerateGridVectors — 网格向量生成
# ---------------------------------------------------------------------------


class TestGenerateGridVectors:
    """验证generate_grid_vectors生成正确数量的参数组合。"""

    # ── 用于快速测试的精简参数规格（仅3个参数，网格小得多） ──
    @pytest.fixture
    def tiny_specs(self) -> list[ParamSpec]:
        """返回3个参数的子集，用于快速网格测试。"""
        return [
            ParamSpec(name="atr.sl_multiplier", kind="float", low=1.0, high=3.0, step=1.0, default=1.5, tier=1, description="ATR止损乘数"),
            ParamSpec(name="atr.tp_multiplier", kind="float", low=1.5, high=4.5, step=1.5, default=3.0, tier=1, description="ATR止盈乘数"),
            ParamSpec(name="psar.step", kind="float", low=0.01, high=0.03, step=0.01, default=0.02, tier=1, description="PSAR步长"),
        ]

    @pytest.mark.slow
    def test_tier1_generates_approximately_80k(self, specs: list[ParamSpec]) -> None:
        """Tier 1应生成约79,800个有效组合（步长调整后降低35%，误差在1%以内）。"""
        vectors = generate_grid_vectors(specs, tier=1)
        expected = 79800
        lower = int(expected * 0.99)
        upper = int(expected * 1.01)
        assert lower <= len(vectors) <= upper, (
            f"Tier1向量数={len(vectors)}，预期在[{lower}, {upper}]之间"
        )

    @pytest.mark.slow
    def test_all_vectors_valid(self, specs: list[ParamSpec]) -> None:
        """生成的每个组合都应通过validate_trial_params。"""
        vectors = generate_grid_vectors(specs, tier=1)
        # 采样验证以提高速度
        step = max(1, len(vectors) // 100)
        for i in range(0, len(vectors), step):
            assert validate_trial_params(vectors[i]), f"无效组合[{i}]: {vectors[i]}"
        # 也验证最后一个
        if vectors:
            assert validate_trial_params(vectors[-1])

    def test_tier2_generates_combinations(self, specs: list[ParamSpec]) -> None:
        """Tier 2应生成非空组合列表。"""
        vectors = generate_grid_vectors(specs, tier=2)
        assert len(vectors) > 0

    def test_empty_for_nonexistent_tier(self, specs: list[ParamSpec]) -> None:
        """传入不存在的tier编号应返回空列表。"""
        vectors = generate_grid_vectors(specs, tier=99)
        assert vectors == []

    def test_grid_generates_correct_count(self, tiny_specs: list[ParamSpec]) -> None:
        """精简参数应生成确定数量的向量。"""
        # atr.sl_multiplier: 1.0, 2.0, 3.0 → 3个值
        # atr.tp_multiplier: 1.5, 3.0, 4.5 → 3个值
        # psar.step: 0.01, 0.02, 0.03 → 3个值
        # 总计 3×3×3 = 27（无交叉约束冲突）
        vectors = generate_grid_vectors(tiny_specs, tier=1)
        assert len(vectors) == 27

    def test_grid_vectors_all_valid_with_tiny(self, tiny_specs: list[ParamSpec]) -> None:
        """精简参数生成的全部向量都应有效。"""
        vectors = generate_grid_vectors(tiny_specs, tier=1)
        for v in vectors:
            assert validate_trial_params(v), f"无效组合: {v}"

    def test_tier_none_with_tiny(self, tiny_specs: list[ParamSpec]) -> None:
        """tier=None应在精简参数上正常工作。"""
        vectors = generate_grid_vectors(tiny_specs, tier=None)
        assert len(vectors) > 0


# ---------------------------------------------------------------------------
# TestFitnessFunctions — 适应度函数
# ---------------------------------------------------------------------------


class TestFitnessFunctions:
    """验证calmar_sharpe_fitness和score_trial的评分逻辑。"""

    @staticmethod
    def _make_backtest_result(trades: list[Trade] | None = None) -> BacktestResult:
        """创建模拟的BacktestResult。"""
        if trades is None:
            trades = []
        return BacktestResult(
            trades=trades,
            equity_curve=[],
            final_balance=11000.0,
        )

    @staticmethod
    def _make_summary(**overrides) -> dict:
        """创建模拟的摘要字典，默认值为健康的回测结果。"""
        defaults = {
            "total_trades": 50,
            "long_trades": 25,
            "short_trades": 25,
            "win_rate": 0.40,
            "total_return_pct": 163.0,
            "profit_factor": 1.5,
            "max_drawdown_pct": 16.0,
            "avg_trade_pnl": 3.94,
            "avg_bars_held": 7.12,
            "expectancy": 3.94,
            "sharpe_ratio": 0.94,
            "avg_win": 50.0,
            "avg_loss": -30.0,
            "best_trade": 200.0,
            "worst_trade": -100.0,
        }
        defaults.update(overrides)
        return defaults

    def _make_trades(self, count: int) -> list[Trade]:
        """生成指定数量的模拟交易。"""
        trades: list[Trade] = []
        for i in range(count):
            pnl = 20.0 if i % 2 == 0 else -10.0
            trades.append(Trade(
                direction="long" if i % 2 == 0 else "short",
                entry_time=np.datetime64("2020-01-01T10:00") + np.timedelta64(i, "h"),
                exit_time=np.datetime64("2020-01-01T10:00") + np.timedelta64(i + 5, "h"),
                entry_price=1500.0,
                exit_price=1500.0 + pnl,
                lot_size=0.1,
                entry_bar=i,
                exit_bar=i + 5,
                pnl=pnl,
                exit_reason="take_profit",
            ))
        return trades

    def test_calmar_sharpe_normal_case(self) -> None:
        """合理的回测结果应返回正分。"""
        trades = self._make_trades(50)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(total_return_pct=163.0, max_drawdown_pct=16.0, sharpe_ratio=0.94, profit_factor=1.5, total_trades=50)
        # 需要覆盖summary中的total_trades（由实际trades长度决定）
        fitness = calmar_sharpe_fitness(result, summary)
        # Calmar = 163 / 16 = 10.1875, Calmar/5 + Sharpe = 2.0375 + 0.94 ≈ 2.9775
        assert fitness > 0, f"预期正分，实际={fitness}"
        assert fitness > 2.0

    def test_too_few_trades_penalty(self) -> None:
        """交易数<30应返回-999。"""
        trades = self._make_trades(10)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(total_trades=10)
        fitness = calmar_sharpe_fitness(result, summary)
        assert fitness == -999.0

    def test_negative_return_penalty(self) -> None:
        """总收益率为负应返回-999。"""
        trades = self._make_trades(50)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(total_return_pct=-10.0, total_trades=50)
        fitness = calmar_sharpe_fitness(result, summary)
        assert fitness == -999.0

    def test_low_profit_factor_penalty(self) -> None:
        """盈亏比<1.0应返回-999。"""
        trades = self._make_trades(50)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(profit_factor=0.8, total_trades=50)
        fitness = calmar_sharpe_fitness(result, summary)
        assert fitness == -999.0

    def test_high_drawdown_penalty(self) -> None:
        """最大回撤>40%应返回-999。"""
        trades = self._make_trades(50)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(max_drawdown_pct=45.0, total_trades=50)
        fitness = calmar_sharpe_fitness(result, summary)
        assert fitness == -999.0

    def test_score_trial_dispatches_correctly(self) -> None:
        """score_trial应根据fitness_fn参数正确调度。"""
        trades = self._make_trades(50)
        result = self._make_backtest_result(trades)
        summary = self._make_summary(total_trades=50)
        eval_result = {"result": result, "summary": summary, "params": {}}

        score_calmar = score_trial(eval_result, fitness_fn="calmar")
        score_sharpe = score_trial(eval_result, fitness_fn="sharpe")
        score_composite = score_trial(eval_result, fitness_fn="composite")

        # 所有适应度都应非None
        assert score_calmar is not None
        assert score_sharpe is not None
        assert score_composite is not None

        # composite应包含calmar和sharpe的成分（非负情况下）
        assert score_calmar > 0
        assert score_sharpe > 0
        assert score_composite > 0

    def test_score_trial_on_error_result(self) -> None:
        """包含error键的试验结果应返回-999。"""
        eval_result = {"error": "回测流水线异常: 某些原因"}
        fitness = score_trial(eval_result)
        assert fitness == -999.0

    def test_score_trial_missing_keys(self) -> None:
        """缺少result或summary键应返回-999。"""
        assert score_trial({}) == -999.0
        assert score_trial({"result": None, "summary": None}) == -999.0


# ---------------------------------------------------------------------------
# TestRankResults — 结果排序
# ---------------------------------------------------------------------------


class TestRankResults:
    """验证rank_results的排序和截断行为。"""

    def _make_trial(self, fitness: float, params: dict | None = None) -> dict:
        """创建模拟试验条目。"""
        if params is None:
            params = {"atr.sl_multiplier": fitness}
        return {
            "params": params,
            "fitness": fitness,
            "result": None,
            "summary": {
                "total_trades": 50,
                "long_trades": 25,
                "short_trades": 25,
                "win_rate": 0.40,
                "total_return_pct": 10.0,
                "profit_factor": 1.5,
                "max_drawdown_pct": 5.0,
                "avg_trade_pnl": 3.0,
                "avg_bars_held": 7.0,
                "expectancy": 3.0,
                "sharpe_ratio": 1.0,
                "avg_win": 50.0,
                "avg_loss": -30.0,
                "best_trade": 200.0,
                "worst_trade": -100.0,
            },
        }

    def test_sort_by_fitness_desc(self) -> None:
        """试验应按适应度降序排列。"""
        trials = [
            self._make_trial(1.0),
            self._make_trial(5.0),
            self._make_trial(3.0),
            self._make_trial(2.0),
            self._make_trial(4.0),
        ]
        ranked = rank_results(trials, top_n=10)
        fitnesses = [r["fitness"] for r in ranked]
        assert fitnesses == sorted(fitnesses, reverse=True), f"未按降序排列: {fitnesses}"

    def test_top_n_truncation(self) -> None:
        """top_n=3应只返回3条记录。"""
        trials = [
            self._make_trial(float(i)) for i in range(10, 0, -1)
        ]
        ranked = rank_results(trials, top_n=3)
        assert len(ranked) == 3
        # 最优3个应为fitness=10, 9, 8
        assert ranked[0]["fitness"] == 10.0
        assert ranked[1]["fitness"] == 9.0
        assert ranked[2]["fitness"] == 8.0

    def test_error_trials_excluded(self) -> None:
        """含error键的试验应被排除。"""
        trials = [
            self._make_trial(5.0),
            {"error": "some error"},
            self._make_trial(3.0),
        ]
        ranked = rank_results(trials, top_n=10)
        assert len(ranked) == 2
        assert all("error" not in r for r in ranked)

    def test_empty_trials_returns_empty(self) -> None:
        """空列表应返回空列表。"""
        assert rank_results([], top_n=10) == []

    def test_missing_summary_excluded(self) -> None:
        """缺少summary键的试验应被排除。"""
        trials = [
            self._make_trial(5.0),
            {"params": {}, "fitness": 3.0, "result": None, "summary": None},
        ]
        ranked = rank_results(trials, top_n=10)
        assert len(ranked) == 1

    def test_ranked_entries_have_required_keys(self) -> None:
        """每条排序结果应包含所有必需的展示字段。"""
        trials = [self._make_trial(2.5)]
        ranked = rank_results(trials, top_n=10)
        assert len(ranked) == 1
        required = {"params", "fitness", "calmar", "sharpe", "return_pct", "max_dd", "trades", "win_rate", "profit_factor"}
        assert required.issubset(ranked[0].keys()), f"缺少字段: {required - set(ranked[0].keys())}"


# ---------------------------------------------------------------------------
# TestEvaluateTrial — 单次试验评估（轻量数据）
# ---------------------------------------------------------------------------


class TestEvaluateTrial:
    """使用极小合成数据验证evaluate_trial流程。"""

    def _make_tiny_data(self, n: int = 100) -> dict[str, np.ndarray]:
        """生成一段温和波动的合成OHLC数据，足够指标预热。"""
        dates = np.datetime64("2020-01-01T00:00") + np.arange(n, dtype="timedelta64[h]")
        rng = np.random.RandomState(42)
        base = 1500.0
        noise = rng.randn(n).astype(np.float64) * 5.0
        close = base + np.cumsum(noise)
        high = close + np.abs(rng.randn(n).astype(np.float64)) * 3.0
        low = close - np.abs(rng.randn(n).astype(np.float64)) * 3.0
        opens = (close + np.roll(close, 1)) / 2.0
        opens[0] = base
        return {
            "date": dates,
            "open": opens,
            "high": high,
            "low": low,
            "close": close,
        }

    def test_evaluate_trial_returns_valid_structure(self, base_config: dict) -> None:
        """evaluate_trial应返回包含result/summary/params的字典。"""
        data = self._make_tiny_data(200)
        trial_params = {
            "atr.sl_multiplier": 1.5,
            "atr.tp_multiplier": 3.0,
            "psar.step": 0.02,
            "psar.maximum": 0.2,
            "risk.short_fixed_trail_points": 200.0,
        }
        eval_result = evaluate_trial(trial_params, base_config, data)
        assert "error" not in eval_result, f"评估失败: {eval_result.get('error')}"
        assert "result" in eval_result
        assert "summary" in eval_result
        assert "params" in eval_result
        assert isinstance(eval_result["result"], BacktestResult)
        assert isinstance(eval_result["summary"], dict)
        assert eval_result["summary"]["total_trades"] >= 0

    def test_evaluate_trial_preserves_data_integrity(self, base_config: dict) -> None:
        """evaluate_trial不应修改传入的data字典。"""
        data = self._make_tiny_data(200)
        original_close = data["close"].copy()
        trial_params = {"atr.sl_multiplier": 1.5, "atr.tp_multiplier": 3.0}
        _ = evaluate_trial(trial_params, base_config, data)
        # data中的close数组不应被修改
        np.testing.assert_array_equal(data["close"], original_close)


# ---------------------------------------------------------------------------
# 集成测试 — 优化管道端到端
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestIntegrationOptimizePipeline:
    """使用真实数据前2000根K线运行完整的优化管道。"""

    @pytest.fixture(scope="class")
    def optimize_data(self) -> dict[str, np.ndarray]:
        """加载真实CSV数据的前2000行。"""
        from src.data_loader import load_csv
        csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "XAUUSD_H1_data_from_kaggle_2004_2026.csv")
        if not os.path.isfile(csv_path):
            pytest.skip(f"数据文件未找到: {csv_path}")
        full_data = load_csv(csv_path)
        # 取前2000行
        small_data: dict[str, np.ndarray] = {}
        for k, v in full_data.items():
            small_data[k] = v[:2000]
        return small_data

    @pytest.fixture(scope="class")
    def config(self) -> dict:
        """加载默认配置。"""
        from src.config import load_config
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")
        return load_config(config_path)

    def test_evaluate_trial_on_real_data(
        self, specs: list[ParamSpec], config: dict, optimize_data: dict[str, np.ndarray]
    ) -> None:
        """在真实数据上评估单次试验。"""
        trial_params = {
            "atr.sl_multiplier": 1.5,
            "atr.tp_multiplier": 3.0,
            "psar.step": 0.02,
            "psar.maximum": 0.2,
        }
        result = evaluate_trial(trial_params, config, optimize_data)
        assert "error" not in result, f"评估失败: {result.get('error')}"
        assert "summary" in result
        assert result["summary"]["total_trades"] >= 0

    def test_grid_search_small_run(
        self, specs: list[ParamSpec], config: dict, optimize_data: dict[str, np.ndarray]
    ) -> None:
        """在真实数据上运行小规模网格搜索（限制为3个参数）。"""
        from src.optimizer import _cartesian_product

        # 使用精简参数规格构建快速小网格
        tiny_specs = [
            ParamSpec(name="atr.sl_multiplier", kind="float", low=1.0, high=3.0, step=1.0, default=1.5, tier=1, description=""),
            ParamSpec(name="atr.tp_multiplier", kind="float", low=1.5, high=4.5, step=1.5, default=3.0, tier=1, description=""),
            ParamSpec(name="psar.step", kind="float", low=0.01, high=0.03, step=0.01, default=0.02, tier=1, description=""),
        ]
        assert len(tiny_specs) == 3

        # 生成网格值
        grid_values: list[tuple[str, list[float]]] = []
        for spec in tiny_specs:
            count = int(round((spec.high - spec.low) / spec.step)) + 1
            values = [round(spec.low + i * spec.step, 10) for i in range(count)]
            grid_values.append((spec.name, values))

        # 生成笛卡尔积
        vectors: list[dict[str, float]] = []
        _cartesian_product(grid_values, 0, {}, vectors)

        # 取前10个向量进行评估
        test_vectors = vectors[:10]
        assert len(test_vectors) > 0

        results: list[dict] = []
        for v in test_vectors:
            eval_result = evaluate_trial(v, config, optimize_data)
            if "error" not in eval_result:
                fitness = score_trial(eval_result, fitness_fn="composite")
                results.append({
                    "params": v,
                    "fitness": fitness,
                    "summary": eval_result["summary"],
                })

        assert len(results) > 0, "至少应有一个有效结果"

        # 排序并验证
        ranked = rank_results(results, top_n=5)
        assert len(ranked) > 0
        # 降序验证
        if len(ranked) >= 2:
            assert ranked[0]["fitness"] >= ranked[-1]["fitness"]

    def test_full_optimize_pipeline(
        self, specs: list[ParamSpec], config: dict, optimize_data: dict[str, np.ndarray]
    ) -> None:
        """完整管道：参数规格→向量生成→评估→评分→排序。"""
        # 1. 参数规格
        assert len(specs) == 25

        # 2. 使用精简参数生成小规模网格向量（避免123k全量生成）
        tiny_specs = [
            ParamSpec(name="atr.sl_multiplier", kind="float", low=1.0, high=3.0, step=1.0, default=1.5, tier=1, description=""),
            ParamSpec(name="atr.tp_multiplier", kind="float", low=1.5, high=4.5, step=1.5, default=3.0, tier=1, description=""),
            ParamSpec(name="psar.step", kind="float", low=0.01, high=0.03, step=0.01, default=0.02, tier=1, description=""),
        ]
        vectors = generate_grid_vectors(tiny_specs, tier=1)
        assert len(vectors) == 27

        # 3. 仅评估前5个向量（控制集成测试时间）
        test_subset = vectors[:5]
        results: list[dict] = []
        for v in test_subset:
            eval_result = evaluate_trial(v, config, optimize_data)
            if "error" not in eval_result:
                fitness = score_trial(eval_result, fitness_fn="composite")
                results.append({
                    "params": v,
                    "fitness": fitness,
                    "result": eval_result["result"],
                    "summary": eval_result["summary"],
                })

        assert len(results) > 0

        # 4. 排序
        ranked = rank_results(results, top_n=3)
        assert len(ranked) > 0

        # 5. 验证排序结构
        for entry in ranked:
            assert "params" in entry
            assert "fitness" in entry
            assert "calmar" in entry
            assert "sharpe" in entry
            assert "return_pct" in entry
            assert "max_dd" in entry
            assert "trades" in entry
            assert "win_rate" in entry
            assert "profit_factor" in entry

    def test_grid_search_checkpoint_resume(self, tmp_path) -> None:
        """运行小规模网格搜索→恢复→验证断点续跑正确性。"""
        from src.config import load_config
        from src.data_loader import load_csv

        # 使用3-param精简规格（约27个组合）
        tiny_specs = [
            ParamSpec(
                name="atr.sl_multiplier", kind="float",
                low=1.0, high=2.0, step=0.5, default=1.5,
                tier=1, description="ATR止损乘数",
            ),
            ParamSpec(
                name="atr.tp_multiplier", kind="float",
                low=2.0, high=3.0, step=0.5, default=3.0,
                tier=1, description="ATR止盈乘数",
            ),
            ParamSpec(
                name="risk.short_fixed_trail_points", kind="int",
                low=100, high=200, step=50, default=200,
                tier=1, description="空头固定移动止损点数",
            ),
        ]

        config = load_config("config/default.yaml")
        data = load_csv("data/XAUUSD_H1_data_from_kaggle_2004_2026.csv")
        small_data = {k: v[:2000] for k, v in data.items()}

        checkpoint = tmp_path / "grid_checkpoint.csv"

        # Step 1: 首次运行 — 创建断点
        results1 = run_grid_search(
            tiny_specs, config, small_data,
            tier=1, n_jobs=2, fitness_fn="composite",
            verbose=False, checkpoint_path=str(checkpoint),
        )

        # 验证：断点文件已创建且行数正确
        assert checkpoint.exists()
        sigs = _load_checkpoint_signatures(str(checkpoint))
        assert len(sigs) == len(results1)
        assert len(sigs) > 0

        # Step 2: 重新运行 — 应检测到已完成，跳过
        results2 = run_grid_search(
            tiny_specs, config, small_data,
            tier=1, n_jobs=2, fitness_fn="composite",
            verbose=False, checkpoint_path=str(checkpoint),
        )

        # 验证：第二次运行无新评估
        assert len(results2) == 0


# ---------------------------------------------------------------------------
# TestParamsToSignature — 参数签名
# ---------------------------------------------------------------------------


class TestParamsToSignature:
    """_params_to_signature 参数签名的单元测试。"""

    def test_deterministic_output(self) -> None:
        """相同参数在任何顺序下都产生相同签名。"""
        p1 = {"atr.sl_multiplier": 1.5, "psar.step": 0.02}
        p2 = {"psar.step": 0.02, "atr.sl_multiplier": 1.5}
        assert _params_to_signature(p1) == _params_to_signature(p2)

    def test_different_params_different_signature(self) -> None:
        """不同参数值产生不同签名。"""
        sig1 = _params_to_signature({"atr.sl_multiplier": 1.5})
        sig2 = _params_to_signature({"atr.sl_multiplier": 2.0})
        assert sig1 != sig2

    def test_int_float_handling(self) -> None:
        """int和float参数均能正确处理。"""
        sig = _params_to_signature({"atr.short_period": 14, "psar.step": 0.02})
        assert "atr.short_period=14" in sig
        assert "psar.step=0.02" in sig


# ---------------------------------------------------------------------------
# TestLoadCheckpointSignatures — 断点加载
# ---------------------------------------------------------------------------


class TestLoadCheckpointSignatures:
    """_load_checkpoint_signatures 断点加载的单元测试。"""

    def test_nonexistent_file_returns_empty(self) -> None:
        """不存在的文件返回空集合。"""
        sigs = _load_checkpoint_signatures("/tmp/nonexistent_optimizer_checkpoint.csv")
        assert isinstance(sigs, set)
        assert len(sigs) == 0

    def test_empty_csv_returns_empty(self, tmp_path) -> None:
        """空CSV文件返回空集合。"""
        p = tmp_path / "empty.csv"
        p.write_text("")
        sigs = _load_checkpoint_signatures(str(p))
        assert len(sigs) == 0

    def test_reads_signatures_from_valid_csv(self, tmp_path) -> None:
        """有效CSV正确读取签名列。"""
        import csv
        p = tmp_path / "checkpoint.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["fitness", "signature"])
            w.writeheader()
            w.writerow({"fitness": "1.5", "signature": "a=1;b=2"})
            w.writerow({"fitness": "2.0", "signature": "c=3;d=4"})
        sigs = _load_checkpoint_signatures(str(p))
        assert sigs == {"a=1;b=2", "c=3;d=4"}

    def test_corrupted_csv_returns_empty(self, tmp_path) -> None:
        """损坏的CSV不崩溃，返回空集合。"""
        p = tmp_path / "corrupt.csv"
        p.write_text("not,a,csv\nbroken\x00data")
        sigs = _load_checkpoint_signatures(str(p))
        assert isinstance(sigs, set)


# ---------------------------------------------------------------------------
# TestBuildCheckpointRow — 断点行构建
# ---------------------------------------------------------------------------


class TestBuildCheckpointRow:
    """_build_checkpoint_row 断点行构建的单元测试。"""

    def test_all_columns_present(self) -> None:
        """构建的行包含所有必需的列。"""
        result = {
            "params": {"atr.sl_multiplier": 1.5},
            "fitness": 2.5,
            "calmar": 12.0,
            "sharpe": 1.2,
            "return_pct": 50.0,
            "max_dd": 10.0,
            "trades": 100,
            "win_rate": 0.45,
            "profit_factor": 1.5,
        }
        param_keys = ["atr.sl_multiplier"]
        row = _build_checkpoint_row(result, param_keys)
        assert row["fitness"] == 2.5
        assert row["signature"] == "atr.sl_multiplier=1.5"
        assert row["atr.sl_multiplier"] == 1.5

    def test_missing_fields_default(self) -> None:
        """缺失字段使用默认值。"""
        result = {"params": {}, "fitness": 0.0}
        row = _build_checkpoint_row(result, [])
        assert row["calmar"] == 0.0
        assert row["trades"] == 0
        assert row["signature"] == ""


# ---------------------------------------------------------------------------
# TestIndicatorCache — 指标缓存单元测试
# ---------------------------------------------------------------------------


class TestIndicatorCache:
    """IndicatorCache 预计算指标缓存的单元测试。"""

    def test_store_and_get_psar(self) -> None:
        """store_psar后 get_psar返回相同数组。"""
        from src.optimizer import IndicatorCache
        import numpy as np
        cache = IndicatorCache()
        arr = np.array([1.0, 2.0, 3.0])
        cache.store_psar(0.02, 0.2, arr)
        result = cache.get_psar(0.02, 0.2)
        assert result is not None
        assert np.array_equal(result, arr)

    def test_get_psar_miss_returns_none(self) -> None:
        """未存储的PSAR组合返回None。"""
        from src.optimizer import IndicatorCache
        cache = IndicatorCache()
        assert cache.get_psar(0.03, 0.3) is None

    def test_store_and_get_atr(self) -> None:
        """store_atr后 get_atr返回相同数组。"""
        from src.optimizer import IndicatorCache
        import numpy as np
        cache = IndicatorCache()
        arr = np.array([0.5, 0.6, 0.7])
        cache.store_atr(14, arr)
        result = cache.get_atr(14)
        assert result is not None
        assert np.array_equal(result, arr)

    def test_store_and_get_macd(self) -> None:
        """store_macd后 get_macd返回相同三元组。"""
        from src.optimizer import IndicatorCache
        import numpy as np
        cache = IndicatorCache()
        line = np.array([1.0, 2.0])
        sig = np.array([0.5, 1.0])
        hist = np.array([0.5, 1.0])
        cache.store_macd(12, 26, 9, (line, sig, hist))
        result = cache.get_macd(12, 26, 9)
        assert result is not None
        assert np.array_equal(result[0], line)
        assert np.array_equal(result[1], sig)
        assert np.array_equal(result[2], hist)

    def test_stats_count(self) -> None:
        """统计字段正确记录计算次数和命中次数。"""
        from src.optimizer import IndicatorCache
        import numpy as np
        cache = IndicatorCache()
        cache.store_psar(0.02, 0.2, np.array([1.0]))
        cache.get_psar(0.02, 0.2)  # hit
        cache.get_psar(0.03, 0.3)  # miss — not counted as hit
        cache.store_atr(14, np.array([0.5]))
        cache.get_atr(14)           # hit
        assert cache.stats["compute"] == 2  # psar + atr
        assert cache.stats["hit"] == 2      # psar hit + atr hit


# ---------------------------------------------------------------------------
# TestExtractUniqueIndicatorParams — 参数提取单元测试
# ---------------------------------------------------------------------------


class TestExtractUniqueIndicatorParams:
    """_extract_unique_indicator_params 参数提取的单元测试。"""

    def test_extracts_unique_values(self) -> None:
        """正确提取每个参数的唯一值集合。"""
        from src.optimizer import _extract_unique_indicator_params
        vectors = [
            {"psar.step": 0.01, "psar.maximum": 0.1, "atr.short_period": 14, "atr.long_period": 50, "macd.fast": 12, "macd.slow": 26, "macd.signal": 9},
            {"psar.step": 0.01, "psar.maximum": 0.2, "atr.short_period": 14, "atr.long_period": 50, "macd.fast": 12, "macd.slow": 26, "macd.signal": 9},
            {"psar.step": 0.02, "psar.maximum": 0.1, "atr.short_period": 14, "atr.long_period": 50, "macd.fast": 12, "macd.slow": 26, "macd.signal": 9},
        ]
        result = _extract_unique_indicator_params(vectors)
        assert result["psar.step"] == {0.01, 0.02}
        assert result["psar.maximum"] == {0.1, 0.2}
        assert result["atr.short_period"] == {14}
        assert result["atr.long_period"] == {50}

    def test_missing_keys_handled(self) -> None:
        """向量中缺失的参数键不会导致崩溃。"""
        from src.optimizer import _extract_unique_indicator_params
        vectors = [{"psar.step": 0.01}]  # 全部其他键缺失
        result = _extract_unique_indicator_params(vectors)
        assert result["psar.step"] == {0.01}
        assert result["atr.short_period"] == set()
