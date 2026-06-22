"""Tests for src/exhaustive_search.py"""
from __future__ import annotations

from src.optimizer import create_param_specs, validate_trial_params
from src.exhaustive_search import generate_sobol_vectors


class TestSobolVectors:
    """Tests for generate_sobol_vectors()."""

    def test_generates_correct_count(self):
        """Returns exactly n vectors after constraint filtering."""
        specs = create_param_specs(tiers={1})
        n = 100
        vectors = generate_sobol_vectors(specs, n=n, seed=42)
        # After filtering for PSAR/MACD constraints, should be close to n
        assert len(vectors) >= n * 0.8  # Allow ~20% rejection
        assert len(vectors) <= n

    def test_all_vectors_pass_validation(self):
        """Every returned vector passes validate_trial_params()."""
        specs = create_param_specs(tiers={1, 2})
        vectors = generate_sobol_vectors(specs, n=50, seed=42)
        for v in vectors:
            assert validate_trial_params(v), f"Failed validation: {v}"

    def test_vectors_within_bounds(self):
        """All parameter values are within their spec bounds."""
        specs = create_param_specs(tiers={1})
        vectors = generate_sobol_vectors(specs, n=50, seed=42)
        for v in vectors:
            for spec in specs:
                val = v[spec.name]
                assert spec.low <= val <= spec.high, \
                    f"{spec.name}={val} not in [{spec.low}, {spec.high}]"

    def test_reproducibility_same_seed(self):
        """Same seed produces identical vectors."""
        specs = create_param_specs(tiers={1})
        v1 = generate_sobol_vectors(specs, n=50, seed=42)
        v2 = generate_sobol_vectors(specs, n=50, seed=42)
        assert v1 == v2

    def test_different_seeds_different_vectors(self):
        """Different seeds produce different vectors."""
        specs = create_param_specs(tiers={1})
        v1 = generate_sobol_vectors(specs, n=50, seed=42)
        v2 = generate_sobol_vectors(specs, n=50, seed=43)
        assert v1 != v2

    def test_handles_tier_filtering(self):
        """Respects tier filtering from specs."""
        specs_t1 = create_param_specs(tiers={1})
        specs_all = create_param_specs()
        v1 = generate_sobol_vectors(specs_t1, n=20, seed=42)
        v2 = generate_sobol_vectors(specs_all, n=20, seed=42)
        # Tier 1 only vectors have fewer params than all-tier vectors
        assert len(v1[0]) < len(v2[0])

    def test_empty_specs_returns_empty(self):
        """Empty spec list returns empty list."""
        assert generate_sobol_vectors([], n=10) == []

    def test_n_zero_returns_empty(self):
        """n=0 returns empty list."""
        specs = create_param_specs(tiers={1})
        assert generate_sobol_vectors(specs, n=0) == []
