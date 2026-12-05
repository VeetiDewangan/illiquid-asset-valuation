"""Tests for reproducible synthetic fixed-income observation generation."""

import pytest

from credence.comparables import EstimatorConfig, estimate_comparable_spread
from credence.schemas import InstrumentObservation
from credence.synthetic_data import (
    generate_synthetic_observations,
    synthetic_ground_truth_spread_bps,
)


class TestSyntheticDataGenerator:
    def test_identical_seeds_produce_identical_observations(self) -> None:
        batch_a = generate_synthetic_observations(n_observations=60, seed=1234)
        batch_b = generate_synthetic_observations(n_observations=60, seed=1234)
        assert batch_a == batch_b
        assert len(batch_a) == 60
        assert all(obs.is_synthetic is True for obs in batch_a)
        assert all(obs.instrument_id.startswith("SYNTH_INST_") for obs in batch_a)
        assert all(obs.issuer_id.startswith("SYNTH_ISSUER_") for obs in batch_a)

    def test_different_seeds_produce_different_scenarios(self) -> None:
        batch_1 = generate_synthetic_observations(n_observations=40, seed=101)
        batch_2 = generate_synthetic_observations(n_observations=40, seed=202)
        assert batch_1 != batch_2

    def test_diversity_and_controlled_outliers(self) -> None:
        obs = generate_synthetic_observations(
            n_observations=150,
            seed=42,
            n_issuers=12,
            noise_std_bps=5.0,
            outlier_fraction=0.10,
            outlier_shock_min_bps=500.0,
            outlier_shock_max_bps=700.0,
        )
        assert len({o.issuer_id for o in obs}) >= 6
        assert len({o.sector for o in obs}) >= 4
        assert len({o.credit_rating for o in obs}) >= 4
        assert len({o.seniority for o in obs}) >= 3
        assert len({o.instrument_type for o in obs}) >= 3
        assert all(o.observed_credit_spread_bps is not None and o.observed_credit_spread_bps >= 5.0 for o in obs)

        # At least ~10% of 150 observations (15) should exhibit elevated outlier spreads.
        high_spread_count = sum(
            1 for o in obs if o.observed_credit_spread_bps is not None and o.observed_credit_spread_bps > 600.0
        )
        assert high_spread_count >= 10

    def test_estimator_recovers_near_ground_truth_despite_outliers(self) -> None:
        pool = generate_synthetic_observations(
            n_observations=600,
            seed=77,
            n_issuers=60,
            noise_std_bps=10.0,
            outlier_fraction=0.08,
            outlier_shock_min_bps=450.0,
            outlier_shock_max_bps=800.0,
        )
        target = InstrumentObservation(
            instrument_id="SYNTH_TARGET",
            issuer_id="SYNTH_ISSUER_TARGET",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            coupon_rate=0.065,
            remaining_maturity_years=5.0,
            observed_credit_spread_bps=None,
            observation_date=pool[0].observation_date,
            is_synthetic=True,
        )
        true_spread = synthetic_ground_truth_spread_bps(
            credit_rating="BBB+",
            seniority="senior_unsecured",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            remaining_maturity_years=5.0,
        )
        estimate = estimate_comparable_spread(
            target,
            pool,
            config=EstimatorConfig(top_k=9, min_similarity=0.55),
        )
        assert estimate.is_sufficient is True
        assert estimate.estimated_spread_bps is not None
        assert abs(estimate.estimated_spread_bps - true_spread) < 40.0

    def test_invalid_generator_parameters_raise(self) -> None:
        with pytest.raises(ValueError, match="n_observations"):
            generate_synthetic_observations(n_observations=0)
        with pytest.raises(TypeError, match="seed"):
            generate_synthetic_observations(seed=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="outlier_fraction"):
            generate_synthetic_observations(outlier_fraction=1.5)
