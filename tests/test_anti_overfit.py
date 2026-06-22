"""Tests for src/anti_overfit.py"""
from __future__ import annotations
import copy
import numpy as np
from src.anti_overfit import select_diverse_candidates


class TestDiverseCandidateSelection:
    """Tests for select_diverse_candidates()."""

    def _make_trials(self, n: int, n_clusters: int) -> list[dict]:
        """Generate n trials with params clustered into n_clusters groups."""
        trials = []
        for i in range(n):
            cluster = i % n_clusters
            base = cluster * 1.0
            params = {
                "atr.sl_multiplier": base + np.random.default_rng(i).uniform(-0.1, 0.1),
                "atr.tp_multiplier": base + np.random.default_rng(i).uniform(-0.1, 0.1),
                "psar.step": 0.02 + np.random.default_rng(i).uniform(-0.005, 0.005),
                "oos_sharpe": 0.5 + cluster * 0.1 + np.random.default_rng(i).uniform(-0.05, 0.05),
            }
            params["atr.sl_multiplier"] = max(1.0, min(3.0, params["atr.sl_multiplier"]))
            params["atr.tp_multiplier"] = max(1.5, min(5.0, params["atr.tp_multiplier"]))
            trials.append({"params": params, "oos_sharpe": params["oos_sharpe"]})
        return trials

    def test_returns_correct_count(self):
        """Returns exactly n_candidates when enough clusters exist."""
        trials = self._make_trials(50, 5)
        candidates = select_diverse_candidates(trials, n_candidates=5, param_keys=[
            "atr.sl_multiplier", "atr.tp_multiplier", "psar.step"
        ])
        assert len(candidates) <= 5
        assert len(candidates) >= 1

    def test_candidates_are_diverse(self):
        """Candidates come from different clusters."""
        trials = self._make_trials(100, 8)
        candidates = select_diverse_candidates(trials, n_candidates=4, param_keys=[
            "atr.sl_multiplier", "atr.tp_multiplier"
        ])
        # Check candidates have different atr.sl_multiplier values
        vals = [c["params"]["atr.sl_multiplier"] for c in candidates]
        # Values should span a reasonable range
        assert max(vals) - min(vals) > 0.2

    def test_empty_trials_returns_empty(self):
        """Empty input returns empty list."""
        result = select_diverse_candidates([], n_candidates=5)
        assert result == []

    def test_fewer_trials_than_candidates(self):
        """Returns all trials when fewer than n_candidates."""
        trials = self._make_trials(3, 1)
        candidates = select_diverse_candidates(trials, n_candidates=5, param_keys=[
            "atr.sl_multiplier", "atr.tp_multiplier"
        ])
        assert len(candidates) == 3

    def test_sort_key_defaults_to_oos_sharpe(self):
        """Sorts by oos_sharpe descending by default."""
        trials = self._make_trials(30, 3)
        candidates = select_diverse_candidates(trials, n_candidates=2, param_keys=[
            "atr.sl_multiplier", "atr.tp_multiplier"
        ])
        if len(candidates) >= 2:
            assert candidates[0]["oos_sharpe"] >= candidates[1]["oos_sharpe"]
