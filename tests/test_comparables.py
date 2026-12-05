"""Unit and integration tests for comparable similarity, retrieval, and spread estimation."""

from datetime import date
import importlib.util
import math
from pathlib import Path

import pytest

from credence.comparables import (
    EstimatorConfig,
    SimilarityConfig,
    analyze_top_k_sensitivity,
    estimate_comparable_spread,
    evaluate_similarity,
    retrieve_comparables,
    weighted_median,
)
from credence.schemas import BondSpec, InstrumentObservation


def _make_obs(
    instrument_id: str = "INST_TARGET",
    *,
    issuer_id: str = "ISSUER_A",
    sector: str | None = "utilities",
    instrument_type: str | None = "fixed_rate_bullet",
    credit_rating: str | None = "A",
    seniority: str | None = "senior_unsecured",
    coupon_rate: float | None = 0.075,
    remaining_maturity_years: float | None = 5.0,
    observed_credit_spread_bps: float | None = 120.0,
    observation_date: date = date(2026, 6, 15),
    is_synthetic: bool = True,
) -> InstrumentObservation:
    return InstrumentObservation(
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        sector=sector,
        instrument_type=instrument_type,
        credit_rating=credit_rating,
        seniority=seniority,
        coupon_rate=coupon_rate,
        remaining_maturity_years=remaining_maturity_years,
        observed_credit_spread_bps=observed_credit_spread_bps,
        observation_date=observation_date,
        is_synthetic=is_synthetic,
    )


class TestInstrumentObservationValidation:
    @pytest.mark.parametrize("bad_spread", [-0.01, -50.0, math.nan, math.inf, -math.inf])
    def test_invalid_spread_values_rejected(self, bad_spread: float) -> None:
        with pytest.raises(ValueError, match="observed_credit_spread_bps"):
            _make_obs(observed_credit_spread_bps=bad_spread)

    def test_rejects_invalid_types_and_domain_values(self) -> None:
        with pytest.raises(TypeError, match="observed_credit_spread_bps must be a real number"):
            _make_obs(observed_credit_spread_bps=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported credit_rating"):
            _make_obs(credit_rating="AAA+")
        with pytest.raises(ValueError, match="Unsupported seniority"):
            _make_obs(seniority="mezzanine")
        with pytest.raises(ValueError, match="Unsupported instrument_type"):
            _make_obs(instrument_type="equity")
        with pytest.raises(ValueError, match="remaining_maturity_years"):
            _make_obs(remaining_maturity_years=0.0)
        with pytest.raises(ValueError, match="coupon_rate"):
            _make_obs(coupon_rate=-0.02)
        with pytest.raises(ValueError, match="instrument_id"):
            _make_obs(instrument_id="   ")
        with pytest.raises(TypeError, match="is_synthetic must be a bool"):
            _make_obs(is_synthetic="yes")  # type: ignore[arg-type]

    def test_zero_spread_and_none_spread_allowed_on_observation(self) -> None:
        target = _make_obs(observed_credit_spread_bps=None)
        assert target.observed_credit_spread_bps is None
        benchmark = _make_obs(observed_credit_spread_bps=0.0)
        assert benchmark.observed_credit_spread_bps == 0.0


class TestSimilarityEngine:
    def test_exact_matching_instruments(self) -> None:
        target = _make_obs("TARGET", observed_credit_spread_bps=None)
        cand = _make_obs("COMP_1", issuer_id="ISSUER_B", observed_credit_spread_bps=115.0)
        breakdown = evaluate_similarity(target, cand)

        assert breakdown.is_compatible is True
        assert breakdown.exclusion_reason is None
        assert breakdown.similarity_score == pytest.approx(1.0)
        assert breakdown.feature_coverage == pytest.approx(1.0)
        assert breakdown.missing_features == ()
        assert all(v == pytest.approx(1.0) for v in breakdown.feature_similarities.values())
        assert math.fsum(
            c for c in breakdown.feature_contributions.values() if c is not None
        ) == pytest.approx(1.0)

    def test_different_credit_ratings_decay_monotonically(self) -> None:
        target = _make_obs("TARGET", credit_rating="A", observed_credit_spread_bps=None)
        ratings = ("A", "A-", "BBB+", "BBB", "BB+")
        scores = [
            evaluate_similarity(target, _make_obs(f"C_{r}", credit_rating=r)).similarity_score
            for r in ratings
        ]
        assert scores[0] == pytest.approx(1.0)
        for prev, nxt in zip(scores, scores[1:]):
            assert nxt < prev

    def test_different_maturities(self) -> None:
        target = _make_obs("TARGET", remaining_maturity_years=5.0, observed_credit_spread_bps=None)
        close_mat = _make_obs("C_5_5", remaining_maturity_years=5.5)
        far_mat = _make_obs("C_10", remaining_maturity_years=10.0)
        b_close = evaluate_similarity(target, close_mat)
        b_far = evaluate_similarity(target, far_mat)
        assert b_close.feature_similarities["remaining_maturity_years"] == pytest.approx(1.0 - 0.5 / 5.5)
        assert b_far.feature_similarities["remaining_maturity_years"] == pytest.approx(0.5)
        assert b_close.similarity_score > b_far.similarity_score

    def test_different_sectors(self) -> None:
        target = _make_obs("TARGET", sector="utilities", observed_credit_spread_bps=None)
        same_sector = _make_obs("C_SAME", sector="utilities")
        diff_sector = _make_obs("C_DIFF", sector="energy")
        b_same = evaluate_similarity(target, same_sector)
        b_diff = evaluate_similarity(target, diff_sector)
        assert b_same.feature_similarities["sector"] == 1.0
        assert b_diff.feature_similarities["sector"] == 0.0
        assert b_same.similarity_score - b_diff.similarity_score == pytest.approx(0.15)

    def test_incompatible_seniority_excluded_and_same_tier_graded(self) -> None:
        target = _make_obs("TARGET", seniority="senior_unsecured", observed_credit_spread_bps=None)
        sub = _make_obs("C_SUB", seniority="subordinated")
        secured = _make_obs("C_SEC", seniority="secured")

        b_sub = evaluate_similarity(target, sub)
        assert b_sub.is_compatible is False
        assert b_sub.exclusion_reason == "incompatible_seniority"

        b_sec = evaluate_similarity(target, secured)
        assert b_sec.is_compatible is True
        assert b_sec.feature_similarities["seniority"] == pytest.approx(0.5)

        # Configurable override permits cross-tier scoring when explicitly enabled.
        relaxed_cfg = SimilarityConfig(allow_cross_tier_seniority=True)
        b_sub_relaxed = evaluate_similarity(target, sub, config=relaxed_cfg)
        assert b_sub_relaxed.is_compatible is True
        assert b_sub_relaxed.feature_similarities["seniority"] < 0.7

    def test_incompatible_instrument_types_excluded(self) -> None:
        target = _make_obs("TARGET", instrument_type="fixed_rate_bullet", observed_credit_spread_bps=None)
        for bad_type in ("convertible_bond", "floating_rate_note", "callable_bond"):
            b = evaluate_similarity(target, _make_obs(f"C_{bad_type}", instrument_type=bad_type))
            assert b.is_compatible is False
            assert b.exclusion_reason == "incompatible_instrument_type"

        zero_bond = _make_obs("C_ZERO", instrument_type="zero_coupon_bond", coupon_rate=0.0)
        b_zero = evaluate_similarity(target, zero_bond)
        assert b_zero.is_compatible is True
        assert b_zero.feature_similarities["instrument_type"] == pytest.approx(0.7)

    def test_missing_features_not_imputed_as_zero(self) -> None:
        target = _make_obs("TARGET", coupon_rate=0.10, observed_credit_spread_bps=None)
        missing_coupon = _make_obs("C_MISSING_C", coupon_rate=None)
        zero_coupon = _make_obs("C_ZERO_C", coupon_rate=0.0)

        b_missing = evaluate_similarity(target, missing_coupon)
        b_zero = evaluate_similarity(target, zero_coupon)

        assert b_missing.is_compatible is True
        assert b_missing.feature_similarities["coupon_rate"] is None
        assert b_missing.feature_contributions["coupon_rate"] is None
        assert b_missing.missing_features == ("coupon_rate",)
        assert b_missing.feature_coverage == pytest.approx(0.95)
        # Must NOT impute missing coupon as 0.0 (which would match zero_coupon).
        assert b_missing.similarity_score > b_zero.similarity_score
        assert b_missing.similarity_score < 1.0

        # Missing too many features (< min_feature_coverage=0.50) triggers exclusion.
        mostly_missing = _make_obs(
            "C_SPARSE",
            credit_rating=None,
            remaining_maturity_years=None,
            seniority=None,
        )
        b_sparse = evaluate_similarity(target, mostly_missing)
        assert b_sparse.is_compatible is False
        assert b_sparse.exclusion_reason == "insufficient_feature_coverage"


class TestComparableRetrieval:
    def test_self_exclusion_duplicates_thresholds_and_top_k(self) -> None:
        target = _make_obs("TARGET", observed_credit_spread_bps=None)
        pool = [
            # Self-observation with identical ID must be excluded.
            _make_obs("TARGET", observed_credit_spread_bps=999.0),
            # Duplicate instrument_id: older and newer dates -> keep newer (125.0).
            _make_obs("COMP_DUP", observation_date=date(2026, 6, 1), observed_credit_spread_bps=200.0),
            _make_obs("COMP_DUP", observation_date=date(2026, 6, 14), observed_credit_spread_bps=125.0),
            # Missing observed spread -> excluded.
            _make_obs("COMP_NO_SPREAD", observed_credit_spread_bps=None),
            # Incompatible seniority -> excluded.
            _make_obs("COMP_SUB", seniority="subordinated", observed_credit_spread_bps=180.0),
            # Far credit rating + different sector -> below threshold (0.75).
            _make_obs("COMP_FAR", credit_rating="BB", sector="energy", remaining_maturity_years=12.0, observed_credit_spread_bps=350.0),
            # Two high-quality comparables.
            _make_obs("COMP_A", credit_rating="A-", observed_credit_spread_bps=130.0),
            _make_obs("COMP_B", credit_rating="A", remaining_maturity_years=5.5, observed_credit_spread_bps=122.0),
        ]

        res = retrieve_comparables(target, pool, top_k=2, min_similarity=0.75)
        selected_ids = [m.observation.instrument_id for m in res.matches]
        assert len(selected_ids) == 2
        assert "TARGET" not in selected_ids
        assert "COMP_DUP" in selected_ids
        # Verify deduplication kept the newer 125.0 spread.
        dup_match = next(m for m in res.matches if m.observation.instrument_id == "COMP_DUP")
        assert dup_match.observation.observed_credit_spread_bps == pytest.approx(125.0)
        assert dup_match.selection_reason

        reasons_by_id = {(e.instrument_id, e.reason) for e in res.excluded}
        assert ("TARGET", "self_exclusion") in reasons_by_id
        assert ("COMP_DUP", "duplicate_instrument_id") in reasons_by_id
        assert ("COMP_NO_SPREAD", "missing_observed_spread") in reasons_by_id
        assert ("COMP_SUB", "incompatible_seniority") in reasons_by_id
        assert ("COMP_FAR", "below_similarity_threshold") in reasons_by_id


class TestWeightedMedianAndSpreadEstimator:
    def test_weighted_median_hand_calculated_examples(self) -> None:
        # Odd count, equal weights -> middle value.
        assert weighted_median([140.0, 100.0, 120.0], [1.0, 1.0, 1.0]) == pytest.approx(120.0)
        # Even count, equal weights -> exact 0.5 cumulative weight midpoint.
        assert weighted_median([100.0, 120.0, 140.0, 500.0], [1.0, 1.0, 1.0, 1.0]) == pytest.approx(130.0)
        # Unequal weights crossing 0.5 at first element.
        assert weighted_median([100.0, 200.0, 1000.0], [0.6, 0.2, 0.2]) == pytest.approx(100.0)
        # Unequal weights hitting exact 0.5 at 150.0 -> midpoint(150.0, 200.0) = 175.0.
        assert weighted_median([100.0, 150.0, 200.0], [0.25, 0.25, 0.50]) == pytest.approx(175.0)
        # Zero-weight outlier ignored.
        assert weighted_median([100.0, 120.0, 9999.0], [0.5, 0.5, 0.0]) == pytest.approx(110.0)

    def test_weighted_median_rejects_invalid_weights(self) -> None:
        with pytest.raises(ValueError, match="Total positive weight"):
            weighted_median([100.0, 120.0], [0.0, 0.0])
        with pytest.raises(ValueError, match=">= 0"):
            weighted_median([100.0, 120.0], [0.8, -0.2])
        with pytest.raises(ValueError, match="finite"):
            weighted_median([100.0, 120.0], [0.8, math.nan])

    def test_outlier_resistance_and_explainable_weights(self) -> None:
        target = _make_obs("TARGET", observed_credit_spread_bps=None)
        pool = [
            _make_obs("C1", observed_credit_spread_bps=118.0),
            _make_obs("C2", remaining_maturity_years=5.2, observed_credit_spread_bps=122.0),
            _make_obs("C3", credit_rating="A-", observed_credit_spread_bps=126.0),
            # Extreme outlier with identical features (weight <= 0.25-0.30).
            _make_obs("C_OUTLIER", observed_credit_spread_bps=1800.0),
        ]
        result = estimate_comparable_spread(target, pool, config=EstimatorConfig(top_k=4))

        assert result.is_sufficient is True
        assert result.status == "sufficient"
        assert result.sample_size == 4
        assert result.estimated_spread_bps is not None
        # Outlier must not pull the weighted median toward 1800 bps.
        assert 118.0 <= result.estimated_spread_bps <= 126.0
        assert result.weighted_dispersion_bps is not None
        assert result.weighted_dispersion_bps < 10.0

        weights = [m.weight for m in result.comparables]
        assert math.fsum(weights) == pytest.approx(1.0)
        assert all(w > 0.0 for w in weights)
        assert all(m.selection_reason for m in result.comparables)

    def test_insufficient_comparable_data(self) -> None:
        target = _make_obs("TARGET", observed_credit_spread_bps=None)
        # Only 1 valid comparable when min_comparables=2.
        pool = [
            _make_obs("C1", observed_credit_spread_bps=120.0),
            _make_obs("C_BAD_SEN", seniority="subordinated", observed_credit_spread_bps=220.0),
        ]
        res = estimate_comparable_spread(
            target, pool, config=EstimatorConfig(min_comparables=2)
        )
        assert res.is_sufficient is False
        assert res.status == "insufficient_data"
        assert res.estimated_spread_bps is None
        assert res.weighted_dispersion_bps is None
        assert res.sample_size == 1
        assert res.insufficiency_reason == "insufficient_comparables:found_1_required_2"

    def test_integration_from_phase1_bond_spec(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.075,
            issue_date=date(2024, 6, 15),
            settlement_date=date(2026, 6, 15),
            maturity_date=date(2031, 6, 15),
            coupon_frequency=2,
            annual_discount_rate=0.07,
        )
        remaining_yrs = (bond.maturity_date - bond.settlement_date).days / 365.0
        target = InstrumentObservation(
            instrument_id="TARGET_FROM_BONDSPEC",
            issuer_id="SYNTH_ISSUER_TARGET",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            coupon_rate=bond.annual_coupon_rate,
            remaining_maturity_years=remaining_yrs,
            observed_credit_spread_bps=None,
            observation_date=bond.settlement_date,
            is_synthetic=True,
        )
        pool = [
            _make_obs("P1", issuer_id="ISSUER_1", sector="industrials", credit_rating="BBB+", remaining_maturity_years=4.8, observed_credit_spread_bps=185.0),
            _make_obs("P2", issuer_id="ISSUER_2", sector="industrials", credit_rating="BBB", remaining_maturity_years=5.1, observed_credit_spread_bps=205.0),
            _make_obs("P3", issuer_id="ISSUER_3", sector="industrials", credit_rating="A-", remaining_maturity_years=5.0, observed_credit_spread_bps=165.0),
        ]
        estimate = estimate_comparable_spread(target, pool)
        assert estimate.is_sufficient is True
        assert estimate.estimated_spread_bps == pytest.approx(185.0)


class TestIssuerConcentrationAndEffectiveSampleSize:
    def test_multiple_observations_from_one_issuer_capped_proportionally(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        # 4 identical bonds from ISSUER_DOM (raw weight 0.80) at 250 bps,
        # plus 2 bonds from ISSUER_B & ISSUER_C (raw weight 0.10 each) at 120 & 130 bps.
        pool = [
            _make_obs("DOM_1", issuer_id="ISSUER_DOM", observed_credit_spread_bps=250.0),
            _make_obs("DOM_2", issuer_id="ISSUER_DOM", observed_credit_spread_bps=250.0),
            _make_obs("DOM_3", issuer_id="ISSUER_DOM", observed_credit_spread_bps=250.0),
            _make_obs("DOM_4", issuer_id="ISSUER_DOM", observed_credit_spread_bps=250.0),
            _make_obs("B_1", issuer_id="ISSUER_B", observed_credit_spread_bps=120.0),
            _make_obs("C_1", issuer_id="ISSUER_C", observed_credit_spread_bps=130.0),
        ]
        uncapped = estimate_comparable_spread(
            target,
            pool,
            config=EstimatorConfig(top_k=6, max_issuer_weight=None),
        )
        assert uncapped.estimated_spread_bps == pytest.approx(250.0)
        assert uncapped.concentration is not None
        assert uncapped.concentration.largest_issuer_weight == pytest.approx(4.0 / 6.0)
        assert uncapped.concentration.is_concentrated is True
        assert any(w.startswith("high_issuer_concentration:") for w in uncapped.warnings)

        capped = estimate_comparable_spread(
            target,
            pool,
            config=EstimatorConfig(top_k=6, max_issuer_weight=0.40),
        )
        assert capped.concentration is not None
        assert capped.concentration.distinct_issuers == 3
        assert capped.concentration.largest_issuer_weight == pytest.approx(0.40)
        assert capped.concentration.issuer_weights["ISSUER_DOM"] == pytest.approx(0.40)
        assert capped.concentration.issuer_weights["ISSUER_B"] == pytest.approx(0.30)
        assert capped.concentration.issuer_weights["ISSUER_C"] == pytest.approx(0.30)
        # Pre-cap and post-cap weights are both preserved for transparency.
        dom_match = next(m for m in capped.comparables if m.observation.instrument_id == "DOM_1")
        assert dom_match.pre_cap_weight == pytest.approx(1.0 / 6.0)
        assert dom_match.weight == pytest.approx(0.10)
        # With ISSUER_DOM capped to 0.40, 0.30 + 0.30 = 0.60 sits on (120, 130) -> median = 130.0.
        assert capped.estimated_spread_bps == pytest.approx(130.0)
        assert "issuer_weight_capped_at:0.400" in capped.warnings

    def test_issuer_cap_relaxed_and_warned_when_too_few_issuers(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        pool = [
            _make_obs("A1", issuer_id="ISSUER_A", observed_credit_spread_bps=120.0),
            _make_obs("A2", issuer_id="ISSUER_A", observed_credit_spread_bps=125.0),
            _make_obs("A3", issuer_id="ISSUER_A", observed_credit_spread_bps=130.0),
            _make_obs("B1", issuer_id="ISSUER_B", observed_credit_spread_bps=140.0),
        ]
        # 2 distinct issuers cannot both satisfy <= 0.40; effective cap relaxes to 0.50.
        res = estimate_comparable_spread(
            target,
            pool,
            config=EstimatorConfig(top_k=4, max_issuer_weight=0.40),
        )
        assert res.concentration is not None
        assert res.concentration.distinct_issuers == 2
        assert res.concentration.largest_issuer_weight == pytest.approx(0.50)
        assert res.concentration.is_concentrated is True
        assert any(w.startswith("issuer_cap_relaxed_due_to_few_issuers:") for w in res.warnings)
        assert any(w.startswith("high_issuer_concentration:") for w in res.warnings)

    def test_effective_sample_size_calculation_and_low_ess_warning(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        equal_pool = [
            _make_obs(f"C{i}", issuer_id=f"ISS_{i}", observed_credit_spread_bps=120.0 + i)
            for i in range(4)
        ]
        res_eq = estimate_comparable_spread(
            target,
            equal_pool,
            config=EstimatorConfig(top_k=4, max_issuer_weight=0.40),
        )
        assert res_eq.concentration is not None
        assert res_eq.concentration.largest_observation_weight == pytest.approx(0.25)
        assert res_eq.concentration.effective_sample_size == pytest.approx(4.0)

        # Single issuer concentration forces low ESS if min_effective_sample_size=2.0 and K=2.
        two_obs_one_issuer = [
            _make_obs("X1", issuer_id="ISS_SAME", observed_credit_spread_bps=120.0),
            _make_obs("X2", issuer_id="ISS_SAME", credit_rating="A-", observed_credit_spread_bps=140.0),
        ]
        res_low_ess = estimate_comparable_spread(
            target,
            two_obs_one_issuer,
            config=EstimatorConfig(top_k=2, min_effective_sample_size=2.5),
        )
        assert res_low_ess.concentration is not None
        expected_ess = 1.0 / math.fsum(m.weight ** 2 for m in res_low_ess.comparables)
        assert res_low_ess.concentration.effective_sample_size == pytest.approx(expected_ess)
        assert any(w.startswith("low_effective_sample_size:") for w in res_low_ess.warnings)
        assert "single_issuer_concentration" in res_low_ess.warnings


class TestOutlierDiagnosticsAndDistressedRetention:
    def test_distressed_outlier_is_flagged_but_retained(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        pool = [
            _make_obs("C1", issuer_id="ISS_1", observed_credit_spread_bps=118.0),
            _make_obs("C2", issuer_id="ISS_2", observed_credit_spread_bps=120.0),
            _make_obs("C3", issuer_id="ISS_3", observed_credit_spread_bps=122.0),
            _make_obs("C4", issuer_id="ISS_4", observed_credit_spread_bps=125.0),
            _make_obs("C_DISTRESSED", issuer_id="ISS_5", observed_credit_spread_bps=1450.0),
        ]
        res = estimate_comparable_spread(target, pool, config=EstimatorConfig(top_k=5))
        assert res.sample_size == 5
        assert any(m.observation.instrument_id == "C_DISTRESSED" for m in res.comparables)
        assert "outliers_detected:1" in res.warnings
        assert "potential_majority_outlier_or_bimodal_regime" not in res.warnings

        diag_map = {d.instrument_id: d for d in res.outlier_diagnostics}
        assert diag_map["C_DISTRESSED"].is_outlier is True
        assert diag_map["C_DISTRESSED"].direction == "high"
        assert diag_map["C2"].is_outlier is False
        assert diag_map["C2"].direction == "normal"

    def test_uniformly_distressed_market_retained_without_false_outlier_flags(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        pool = [
            _make_obs(f"D{i}", issuer_id=f"ISS_{i}", observed_credit_spread_bps=s)
            for i, s in enumerate((600.0, 615.0, 620.0, 630.0, 645.0))
        ]
        res = estimate_comparable_spread(target, pool, config=EstimatorConfig(top_k=5))
        assert res.estimated_spread_bps == pytest.approx(620.0)
        assert all(not d.is_outlier for d in res.outlier_diagnostics)
        assert "potential_majority_outlier_or_bimodal_regime" not in res.warnings

    def test_majority_outlier_and_bimodal_warnings(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        # 3 distressed outliers (60% weight) vs 2 normal spreads (40% weight).
        bimodal_pool = [
            _make_obs("N1", issuer_id="ISS_1", observed_credit_spread_bps=170.0),
            _make_obs("N2", issuer_id="ISS_2", observed_credit_spread_bps=180.0),
            _make_obs("D1", issuer_id="ISS_3", observed_credit_spread_bps=610.0),
            _make_obs("D2", issuer_id="ISS_4", observed_credit_spread_bps=620.0),
            _make_obs("D3", issuer_id="ISS_5", observed_credit_spread_bps=630.0),
        ]
        res_bimodal = estimate_comparable_spread(
            target, bimodal_pool, config=EstimatorConfig(top_k=5)
        )
        assert "potential_majority_outlier_or_bimodal_regime" in res_bimodal.warnings
        assert res_bimodal.outlier_weight_fraction >= 0.35

        # Scattered high-dispersion distressed cluster (resembling N=5000 benchmark spike).
        high_disp_pool = [
            _make_obs("N1", issuer_id="ISS_1", observed_credit_spread_bps=168.13),
            _make_obs("N2", issuer_id="ISS_2", observed_credit_spread_bps=202.96),
            _make_obs("D1", issuer_id="ISS_3", observed_credit_spread_bps=610.71),
            _make_obs("D2", issuer_id="ISS_4", observed_credit_spread_bps=676.03),
            _make_obs("D3", issuer_id="ISS_5", observed_credit_spread_bps=971.06),
        ]
        res_disp = estimate_comparable_spread(
            target, high_disp_pool, config=EstimatorConfig(top_k=5)
        )
        assert "potential_majority_outlier_or_bimodal_regime" in res_disp.warnings


class TestTopKSensitivityAndBenchmarkDeterminism:
    def test_top_k_sensitivity_full_and_partial_pools(self) -> None:
        target = _make_obs("TARGET", issuer_id="ISSUER_TARGET", observed_credit_spread_bps=None)
        # 22 eligible observations with gradually increasing maturity difference & spread.
        full_pool = [
            _make_obs(
                f"C_{i:02d}",
                issuer_id=f"ISS_{i:02d}",
                remaining_maturity_years=5.0 + 0.1 * i,
                observed_credit_spread_bps=120.0 + 3.0 * i,
            )
            for i in range(22)
        ]
        sens_full = analyze_top_k_sensitivity(
            target,
            full_pool,
            k_values=(3, 5, 10, 20),
            config=EstimatorConfig(min_similarity=0.50),
        )
        assert sens_full.eligible_pool_size == 20
        assert sens_full.evaluated_ks == (3, 5, 10, 20)
        assert all(p.is_evaluated and p.is_sufficient for p in sens_full.points)
        assert sens_full.spread_range_bps is not None and sens_full.spread_range_bps > 0.0
        assert sens_full.max_step_change_bps is not None
        assert set(sens_full.step_changes_bps.keys()) == {(3, 5), (5, 10), (10, 20)}
        assert "does not establish valuation accuracy" in sens_full.reliability_disclaimer

        # Only 7 eligible observations -> K=3 and K=5 evaluated, K=10 and K=20 skipped cleanly.
        sens_partial = analyze_top_k_sensitivity(
            target,
            full_pool[:7],
            k_values=(3, 5, 10, 20),
            config=EstimatorConfig(min_similarity=0.50),
        )
        assert sens_partial.evaluated_ks == (3, 5)
        by_k = {p.k: p for p in sens_partial.points}
        assert by_k[10].is_evaluated is False
        assert by_k[10].status == "insufficient_comparables_for_k"
        assert by_k[20].is_evaluated is False

    def test_benchmark_target_and_results_are_deterministic(self) -> None:
        bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_comparables.py"
        spec = importlib.util.spec_from_file_location("benchmark_comparables", bench_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        t1 = module.get_benchmark_target()
        t2 = module.get_benchmark_target()
        assert t1 == t2
        assert t1 == module.BENCHMARK_TARGET

        run_a = module.run_benchmark(sizes=(1_000, 5_000))
        run_b = module.run_benchmark(sizes=(1_000, 5_000))
        for row_a, row_b in zip(run_a, run_b):
            assert row_a["target_id"] == row_b["target_id"] == t1.instrument_id
            assert row_a["n_observations"] == row_b["n_observations"]
            assert row_a["matched"] == row_b["matched"]
            assert row_a["estimated_spread_bps"] == pytest.approx(row_b["estimated_spread_bps"])
            assert row_a["effective_sample_size"] == pytest.approx(row_b["effective_sample_size"])
            assert row_a["largest_issuer_weight"] == pytest.approx(row_b["largest_issuer_weight"])
            assert row_a["warnings"] == row_b["warnings"]
