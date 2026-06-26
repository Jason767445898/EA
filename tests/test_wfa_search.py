"""Tests for src.wfa_search.py"""

from __future__ import annotations

import csv

import numpy as np

from src.optimizer import ParamSpec
from src.wfa_search import (
    WFAFilterThresholds,
    WFAFixedConfig,
    evaluate_wfa_candidate,
    params_from_config,
    run_wfa_candidate_search,
    save_wfa_search_results,
    save_wfa_window_results,
    score_wfa_candidate,
)


def _make_data(n_bars: int = 365 * 7) -> dict[str, np.ndarray]:
    dates = np.arange(
        np.datetime64("2010-01-01"),
        np.datetime64("2010-01-01") + np.timedelta64(n_bars, "D"),
    )[:n_bars]
    price = np.full(n_bars, 1800.0, dtype=float)
    return {
        "date": dates,
        "open": price,
        "high": price + 1.0,
        "low": price - 1.0,
        "close": price,
        "volume": np.zeros(n_bars, dtype=int),
    }


def _specs() -> list[ParamSpec]:
    return [
        ParamSpec(
            name="edge",
            kind="int",
            low=1,
            high=3,
            step=1,
            default=2,
            tier=1,
            description="synthetic edge",
        )
    ]


def _stable_evaluator(
    params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
) -> dict:
    is_window = len(data["date"]) > 500
    edge = float(params.get("edge", 2.0))
    year_offset = int(str(data["date"][0].astype("datetime64[Y]"))[:4]) - 2010
    total_return = 100.0 if is_window else 65.0 * edge / 2.0
    sharpe = 1.5 if is_window else (1.0 + 0.15 * year_offset) * edge / 2.0
    return {
        "params": params,
        "summary": {
            "total_return_pct": total_return,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": 8.0,
            "total_trades": 40,
            "profit_factor": 1.3,
            "win_rate": 0.5,
        },
    }


def _weak_oos_evaluator(
    params: dict[str, float],
    base_config: dict,
    data: dict[str, np.ndarray],
) -> dict:
    is_window = len(data["date"]) > 500
    return {
        "params": params,
        "summary": {
            "total_return_pct": 100.0 if is_window else 10.0,
            "sharpe_ratio": 1.5 if is_window else 0.1,
            "max_drawdown_pct": 8.0,
            "total_trades": 40,
            "profit_factor": 1.1,
            "win_rate": 0.5,
        },
    }


def _wfa_config() -> WFAFixedConfig:
    return WFAFixedConfig(
        train_years=2,
        test_years=1,
        step_years=1,
        n_dsr_trials=2,
        thresholds=WFAFilterThresholds(
            min_windows=2,
            min_wfe=0.5,
            min_window_oos_sharpe=0.0,
            min_positive_window_ratio=1.0,
            min_psr=0.95,
            max_dsr_pvalue=0.05,
            min_param_stability=0.6,
            min_trades_per_window=1,
        ),
    )


class TestWFAFixedCandidateEvaluation:
    """固定参数 WFA 四层评估。"""

    def test_candidate_can_pass_all_four_layers(self) -> None:
        result = evaluate_wfa_candidate(
            {"edge": 2},
            {},
            _make_data(),
            _specs(),
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
        )

        assert result.error is None
        assert len(result.windows) >= 2
        assert result.wfe >= 0.5
        assert result.psr_pass
        assert result.dsr_pass
        assert result.stability_pass
        assert result.all_four_pass

    def test_candidate_fails_when_wfe_is_too_low(self) -> None:
        result = evaluate_wfa_candidate(
            {"edge": 2},
            {},
            _make_data(),
            _specs(),
            wfa_config=_wfa_config(),
            evaluator=_weak_oos_evaluator,
        )

        assert result.error is None
        assert result.wfe < 0.5
        assert not result.wfa_pass
        assert not result.all_four_pass

    def test_score_rewards_wfe_and_dsr(self) -> None:
        thresholds = WFAFilterThresholds(min_wfe=0.5)
        weak = score_wfa_candidate(
            wfe=0.1,
            oos_sharpe_mean=0.5,
            oos_sharpe_std=0.2,
            positive_window_ratio=1.0,
            worst_window_oos_sharpe=0.1,
            psr=0.95,
            dsr_pvalue=0.2,
            param_stability=0.8,
            max_window_oos_drawdown=8.0,
            thresholds=thresholds,
        )
        strong = score_wfa_candidate(
            wfe=0.6,
            oos_sharpe_mean=0.5,
            oos_sharpe_std=0.2,
            positive_window_ratio=1.0,
            worst_window_oos_sharpe=0.1,
            psr=0.95,
            dsr_pvalue=0.01,
            param_stability=0.8,
            max_window_oos_drawdown=8.0,
            thresholds=thresholds,
        )

        assert strong > weak

    def test_score_penalizes_bad_worst_window(self) -> None:
        thresholds = WFAFilterThresholds(
            min_wfe=0.2,
            min_window_oos_sharpe=-0.3,
            min_positive_window_ratio=0.7,
        )
        uneven = score_wfa_candidate(
            wfe=0.7,
            oos_sharpe_mean=1.2,
            oos_sharpe_std=1.8,
            positive_window_ratio=0.7,
            worst_window_oos_sharpe=-1.5,
            psr=0.95,
            dsr_pvalue=0.2,
            param_stability=0.8,
            max_window_oos_drawdown=8.0,
            thresholds=thresholds,
        )
        smoother = score_wfa_candidate(
            wfe=0.3,
            oos_sharpe_mean=0.8,
            oos_sharpe_std=0.5,
            positive_window_ratio=0.85,
            worst_window_oos_sharpe=-0.2,
            psr=0.95,
            dsr_pvalue=0.2,
            param_stability=0.8,
            max_window_oos_drawdown=8.0,
            thresholds=thresholds,
        )

        assert smoother > uneven


class TestWFACandidateSearch:
    """WFA优先搜索流程。"""

    def test_search_returns_ranked_results(self) -> None:
        results = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=3,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
        )

        assert len(results) == 3
        fitnesses = [r.fitness for r in results]
        assert fitnesses == sorted(fitnesses, reverse=True)

    def test_parallel_search_matches_sequential_results(self) -> None:
        sequential = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=3,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
            n_jobs=1,
        )
        parallel = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=3,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
            n_jobs=2,
        )

        assert [r.params for r in parallel] == [r.params for r in sequential]
        assert [r.fitness for r in parallel] == [r.fitness for r in sequential]

    def test_local_search_uses_seed_params(self) -> None:
        results = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=1,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
            seed_params_list=[{"edge": 3}],
            local_radius_steps=1,
        )

        assert len(results) == 1
        assert results[0].params["edge"] == 3

    def test_params_from_config_extracts_nested_values(self) -> None:
        specs = [
            ParamSpec(
                name="atr.sl_multiplier",
                kind="float",
                low=1.0,
                high=3.0,
                step=0.1,
                default=1.5,
                tier=1,
                description="sl",
            ),
            ParamSpec(
                name="risk.short_fixed_trail_points",
                kind="int",
                low=50,
                high=500,
                step=25,
                default=200,
                tier=1,
                description="trail",
            ),
        ]
        params = params_from_config(
            {
                "atr": {"sl_multiplier": 2.34},
                "risk": {"short_fixed_trail_points": 201.0},
            },
            specs,
        )

        assert params["atr.sl_multiplier"] == 2.3
        assert params["risk.short_fixed_trail_points"] == 201

    def test_save_wfa_search_results(self, tmp_path) -> None:
        results = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=2,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
        )
        out = tmp_path / "wfa_candidates.csv"
        save_wfa_search_results(results, str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert len(rows) == 2
        assert "all_four_pass" in rows[0]
        assert "wfe" in rows[0]
        assert "median_window_oos_return" in rows[0]
        assert "edge" in rows[0]

    def test_save_wfa_window_results(self, tmp_path) -> None:
        results = run_wfa_candidate_search(
            _specs(),
            {},
            _make_data(),
            n_samples=2,
            wfa_config=_wfa_config(),
            evaluator=_stable_evaluator,
        )
        out = tmp_path / "wfa_windows.csv"
        save_wfa_window_results(results, str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert rows
        assert "rank" in rows[0]
        assert "window" in rows[0]
        assert "oos_return_pct" in rows[0]
        assert "oos_long_trades" in rows[0]
        assert "oos_short_pnl" in rows[0]
        assert "edge" in rows[0]

    def test_cli_wfa_flags_parse(self) -> None:
        from src.optimize_cli import parse_args

        args = parse_args([
            "--data", "data/XAUUSD_H1_data_from_kaggle_2004_2026.csv",
            "--algo", "wfa",
            "--trials", "7",
            "--wfa-train-years", "3",
            "--wfa-test-years", "1",
            "--wfa-step-years", "1",
            "--wfa-min-wfe", "0.25",
            "--wfa-min-psr", "0.9",
            "--wfa-max-dsr-pvalue", "0.1",
            "--wfa-dsr-trials", "250",
            "--wfa-min-stability", "0.5",
            "--wfa-max-stability-neighbors", "4",
            "--wfa-seed-config", "a.yaml",
            "--wfa-seed-config", "b.yaml",
            "--wfa-local-radius-steps", "2",
        ])

        assert args.algo == "wfa"
        assert args.trials == 7
        assert args.wfa_train_years == 3
        assert args.wfa_min_wfe == 0.25
        assert args.wfa_min_psr == 0.9
        assert args.wfa_max_dsr_pvalue == 0.1
        assert args.wfa_dsr_trials == 250
        assert args.wfa_min_stability == 0.5
        assert args.wfa_max_stability_neighbors == 4
        assert args.wfa_seed_config == ["a.yaml", "b.yaml"]
        assert args.wfa_local_radius_steps == 2
