"""
src.walk_forward 模块的单元测试和集成测试。

覆盖范围:
  - 窗口生成（generate_windows）
  - Walk-Forward 执行（run_walk_forward, WFE）
  - 参数稳定性（compute_parameter_stability）
  - Deflated Sharpe Ratio（compute_dsr）
  - CLI 验证标志集成
"""

from __future__ import annotations

import numpy as np
import pytest

from src.walk_forward import (
    WalkForwardConfig,
    WalkForwardResult,
    compute_dsr,
    compute_parameter_stability,
    generate_windows,
    run_walk_forward,
)

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _make_data(n_bars: int, start_date: str = "2010-01-01") -> dict[str, np.ndarray]:
    """生成合成数据字典，用于测试。

    每根 K 线间隔 1 天，方便与 WalkForwardConfig 的年数参数对齐。
    """
    dates = np.arange(
        np.datetime64(start_date),
        np.datetime64(start_date) + np.timedelta64(n_bars, "D"),
    )[:n_bars]
    price = 1800.0
    return {
        "date": dates,
        "open": np.full(n_bars, price, dtype=float),
        "high": np.full(n_bars, price + 1, dtype=float),
        "low": np.full(n_bars, price - 1, dtype=float),
        "close": np.full(n_bars, price, dtype=float),
        "volume": np.zeros(n_bars, dtype=int),
    }


# ---------------------------------------------------------------------------
# TestGenerateWindows — 窗口生成
# ---------------------------------------------------------------------------


class TestGenerateWindows:
    """验证 generate_windows 生成的训练-测试窗口结构。"""

    def test_correct_window_count(self) -> None:
        """10年数据、5年训练、1年测试、1年步长 → 至少3个窗口。"""
        data = _make_data(3650)  # ~10年 日线数据
        cfg = WalkForwardConfig(train_years=5, test_years=1, step_years=1)
        windows = generate_windows(data, cfg)
        # 10年数据，5+1窗口跨度，步长1 → 预期4~5个窗口
        assert 3 <= len(windows) <= 6
        for train_data, test_data in windows:
            assert "date" in train_data
            assert len(train_data["date"]) > 0
            assert len(test_data["date"]) > 0

    def test_windows_non_overlapping(self) -> None:
        """相邻窗口间的测试区间不应共享 K 线。"""
        data = _make_data(3650)
        cfg = WalkForwardConfig(train_years=5, test_years=1, step_years=1)
        windows = generate_windows(data, cfg)
        prev_test_end = None
        for train_data, test_data in windows:
            test_dates = test_data["date"]
            test_start = test_dates[0]
            test_end = test_dates[-1]
            if prev_test_end is not None:
                # 当前测试区间起点应 >= 上一测试区间终点
                assert test_start >= prev_test_end
            prev_test_end = test_end

    def test_insufficient_data_handled(self) -> None:
        """数据长度不足一个窗口时返回空列表或单个部分窗口。"""
        data = _make_data(150)  # 仅 ~5个月
        cfg = WalkForwardConfig(train_years=5, test_years=1, step_years=1)
        windows = generate_windows(data, cfg)
        # 5个月不够5+1年训练-测试 → 最多1个退化窗口
        assert len(windows) <= 1


# ---------------------------------------------------------------------------
# TestWalkForwardExecution — Walk-Forward 执行
# ---------------------------------------------------------------------------


class TestWalkForwardExecution:
    """验证 run_walk_forward 和 WFE 计算。"""

    def test_wfe_computation(self) -> None:
        """在合成数据上运行 walk-forward，验证 WFE 在 [0, 10] 范围内。"""
        from src.config import load_config
        from src.optimizer import create_param_specs

        # 使用足够数据生成至少1个窗口（~8.2年日线，train=2, test=1）
        data = _make_data(3000, "2010-01-01")
        cfg = WalkForwardConfig(
            train_years=2,
            test_years=1,
            step_years=1,
            min_trades_per_window=0,  # 允许零交易窗口，确保不因门控跳过
        )
        specs = create_param_specs()
        base_config = load_config("config/default.yaml")
        result = run_walk_forward(specs, base_config, data, cfg)
        assert 0 <= result.wfe <= 10
        assert isinstance(result, WalkForwardResult)

    def test_walk_forward_result_structure(self) -> None:
        """验证 WalkForwardResult 的字段存在且类型正确。"""
        result = WalkForwardResult(
            window_results=[
                {
                    "window": 1,
                    "is_sharpe": 0.5,
                    "oos_sharpe": 0.4,
                    "is_return_pct": 12.0,
                    "oos_return_pct": 10.0,
                    "n_trades": 15,
                    "best_params": {"atr.sl_multiplier": 1.5},
                    "train_start": "2010-01-01",
                    "train_end": "2014-12-31",
                    "test_start": "2015-01-01",
                    "test_end": "2015-12-31",
                }
            ],
            wfe=1.5,
            oos_sharpe_mean=0.6,
            oos_sharpe_std=0.2,
            is_sharpe_mean=0.7,
            param_stability=0.8,
            param_stability_warning=False,
            dsr=0.5,
            dsr_pvalue=0.3,
        )
        assert isinstance(result.wfe, float)
        assert isinstance(result.param_stability, float)
        assert isinstance(result.dsr, float)
        assert isinstance(result.dsr_pvalue, float)
        assert isinstance(result.oos_sharpe_mean, float)
        assert isinstance(result.oos_sharpe_std, float)
        assert isinstance(result.is_sharpe_mean, float)
        assert isinstance(result.window_results, list)
        assert len(result.window_results) == 1
        assert isinstance(result.param_stability_warning, bool)
        assert result.param_stability_warning is False


# ---------------------------------------------------------------------------
# TestParameterStability — 参数稳定性
# ---------------------------------------------------------------------------


class TestParameterStability:
    """验证 compute_parameter_stability 的稳定性度量。"""

    def test_identical_params_perfect_stability(self) -> None:
        """所有窗口的最佳参数完全一致 → 稳定性=1.0。"""
        wrs = [
            {"best_params": {"a": 1.0, "b": 2.0}},
            {"best_params": {"a": 1.0, "b": 2.0}},
        ]
        stability, warning = compute_parameter_stability(wrs)
        assert stability == pytest.approx(1.0)
        assert not warning

    def test_variable_params_low_stability(self) -> None:
        """参数在各窗口间差异很大 → 稳定性 < 0.6 且有警告。"""
        wrs = [
            {"best_params": {"a": 1.0}},
            {"best_params": {"a": 2.0}},
            {"best_params": {"a": 5.0}},
        ]
        stability, warning = compute_parameter_stability(wrs)
        assert stability < 0.6
        assert warning


# ---------------------------------------------------------------------------
# TestDSR — Deflated Sharpe Ratio
# ---------------------------------------------------------------------------


class TestDSR:
    """验证 compute_dsr 的 Deflated Sharpe Ratio 计算。"""

    def test_dsr_positive_for_varied_returns(self) -> None:
        """正均值且有波动的 OOS Sharpe → DSR ∈ [0,1], pval ∈ [0,1]。"""
        dsr, pval = compute_dsr([1.0, 1.5, 0.8, 1.2, 0.9], n_trials=10)
        assert 0 <= dsr <= 1
        assert 0 <= pval <= 1

    def test_dsr_near_zero_for_flat_returns(self) -> None:
        """均值接近零的 OOS Sharpe → DSR 应较低。"""
        dsr, pval = compute_dsr([0.0, 0.001, -0.001, 0.0, 0.0], n_trials=100)
        assert dsr < 0.5


# ---------------------------------------------------------------------------
# TestCLIValidateIntegration — CLI 验证标志集成
# ---------------------------------------------------------------------------


class TestCLIValidateIntegration:
    """验证 --validate-start / --validate-end CLI 参数解析。"""

    def test_validate_flags_parsed(self) -> None:
        """--validate-start 和 --validate-end 参数应可被真实CLI解析。"""
        from src.optimize_cli import parse_args

        args = parse_args(
            [
                "--data", "data/XAUUSD_H1_data_from_kaggle_2004_2026.csv",
                "--validate-start", "2023-01-01",
                "--validate-end", "2024-12-31",
            ]
        )
        assert args.validate_start == "2023-01-01"
        assert args.validate_end == "2024-12-31"

        args_default = parse_args(["--data", "data/XAUUSD_H1_data_from_kaggle_2004_2026.csv"])
        assert args_default.validate_start is None
        assert args_default.validate_end is None

    def test_walk_forward_gate_flags_parsed(self) -> None:
        """自动WFA门控参数应可被真实CLI解析。"""
        from src.optimize_cli import parse_args

        args = parse_args([
            "--data", "data/XAUUSD_H1_data_from_kaggle_2004_2026.csv",
            "--wf-mode", "auto",
            "--wf-min-oos-sharpe", "0.5",
            "--wf-min-oos-return", "3.0",
            "--wf-min-oos-pf", "1.2",
            "--wf-max-oos-dd", "20",
            "--wf-min-oos-trades", "300",
        ])
        assert args.wf_mode == "auto"
        assert args.wf_min_oos_sharpe == 0.5
        assert args.wf_min_oos_return == 3.0
        assert args.wf_min_oos_pf == 1.2
        assert args.wf_max_oos_dd == 20
        assert args.wf_min_oos_trades == 300

    def test_skip_walk_forward_backcompat(self) -> None:
        """旧 --skip-walk-forward 参数应保持可用。"""
        from src.optimize_cli import parse_args

        args = parse_args([
            "--data", "data/XAUUSD_H1_data_from_kaggle_2004_2026.csv",
            "--skip-walk-forward",
        ])
        assert args.skip_walk_forward is True


# ---------------------------------------------------------------------------
# TestIntegrationWalkForward — Walk-Forward 完整集成测试（慢）
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestIntegrationWalkForward:
    """使用合成价格数据运行完整 walk-forward 管线。"""

    def test_full_walk_forward_synthetic(self) -> None:
        """生成合成价格数据，运行完整 walk-forward，验证 WFE 在 [0, 3] 范围内。

        注：合成随机游走价格可能不产生交易 → WFE 可能为 0，不影响测试有效性。
        """
        from src.config import load_config
        from src.optimizer import create_param_specs

        rng = np.random.default_rng(42)
        n = 3000  # ~8.2年日线数据
        # 生成随机游走价格
        steps = rng.normal(loc=0.0001, scale=0.005, size=n)
        price = 1800.0 * np.exp(np.cumsum(steps))
        dates = np.arange(
            np.datetime64("2010-01-01"),
            np.datetime64("2010-01-01") + np.timedelta64(n, "D"),
        )[:n]

        open_ = price
        high = open_ * (1 + np.abs(rng.normal(0, 0.002, n)))
        low = open_ * (1 - np.abs(rng.normal(0, 0.002, n)))
        close = price * (1 + rng.normal(0, 0.001, n))

        data = {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.zeros(n, dtype=int),
        }

        cfg = WalkForwardConfig(
            train_years=2,
            test_years=1,
            step_years=1,
            min_trades_per_window=0,  # 允许零交易窗口，确保不因门控跳过
        )
        specs = create_param_specs()
        base_config = load_config("config/default.yaml")
        result = run_walk_forward(specs, base_config, data, cfg)
        assert len(result.window_results) > 0
        assert 0 <= result.wfe <= 3
        assert isinstance(result, WalkForwardResult)
