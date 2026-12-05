"""Unit and integration tests for Phase 3 split conformal uncertainty calibration."""

from datetime import date
import math

import pytest

from credence.comparables import EstimatorConfig
from credence.conformal import (
    ConformalConfig,
    calibrate_conformal_predictor,
    compute_finite_sample_conformal_quantile,
    evaluate_conformal_coverage,
    predict_conformal_interval,
    split_observations,
)
from credence.schemas import InstrumentObservation
from credence.synthetic_data import generate_synthetic_observations


def _obs(
    instrument_id: str,
    *,
    issuer_id: str = "ISS_1",
    sector: str | None = "industrials",
    instrument_type: str | None = "fixed_rate_bullet",
    credit_rating: str | None = "BBB+",
    seniority: str | None = "senior_unsecured",
    coupon_rate: float | None = 0.075,
    remaining_maturity_years: float | None = 5.0,
    observed_credit_spread_bps: float | None = 180.0,
    observation_date: date = date(2026, 6, 15),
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
        is_synthetic=True,
    )


class TestFiniteSampleConformalQuantiles:
    def test_hand_calculated_quantiles(self) -> None:
        # n = 9 at 90%: ceil((9 + 1) * 0.90) = 9 -> 9th order statistic (max).
        scores_9 = [90.0, 10.0, 50.0, 30.0, 70.0, 20.0, 80.0, 40.0, 60.0]
        k9, q9 = compute_finite_sample_conformal_quantile(scores_9, 0.90)
        assert k9 == 9
        assert q9 == pytest.approx(90.0)

        # n = 10 at 90%: ceil(11 * 0.90) = ceil(9.9) = 10 -> 10th order statistic.
        scores_10 = [10.0 * i for i in range(10, 0, -1)]
        k10, q10 = compute_finite_sample_conformal_quantile(scores_10, 0.90)
        assert k10 == 10
        assert q10 == pytest.approx(100.0)

        # n = 19 at 90% and 95%:
        #   90%: ceil(20 * 0.90) = 18 -> 18.0
        #   95%: ceil(20 * 0.95) = 19 -> 19.0
        scores_19 = [float(i) for i in range(19, 0, -1)]
        k90, q90 = compute_finite_sample_conformal_quantile(scores_19, 0.90)
        k95, q95 = compute_finite_sample_conformal_quantile(scores_19, 0.95)
        assert (k90, q90) == (18, pytest.approx(18.0))
        assert (k95, q95) == (19, pytest.approx(19.0))

    def test_finite_sample_minimum_enforced_strictly(self) -> None:
        # n = 18 at 95%: ceil(19 * 0.95) = ceil(18.05) = 19 > 18 -> undefined.
        scores_18 = [float(i) for i in range(1, 19)]
        with pytest.raises(ValueError, match="Insufficient calibration samples"):
            compute_finite_sample_conformal_quantile(scores_18, 0.95)

        # n = 8 at 90%: ceil(9 * 0.90) = ceil(8.1) = 9 > 8 -> undefined.
        scores_8 = [float(i) for i in range(1, 9)]
        with pytest.raises(ValueError, match="Insufficient calibration samples"):
            compute_finite_sample_conformal_quantile(scores_8, 0.90)


class TestConformalIntervalsAndSeparation:
    def _build_reference_pool(self) -> tuple[InstrumentObservation, ...]:
        return tuple(
            _obs(f"REF_{i}", issuer_id=f"REF_ISS_{i}", observed_credit_spread_bps=100.0)
            for i in range(5)
        )

    def test_90_and_95_intervals_and_distinction_from_weighted_mad(self) -> None:
        ref = self._build_reference_pool()
        # All ref spreads are 100.0 (so Weighted MAD == 0.0 and estimate == 100.0).
        # Calibration spreads yield residuals 1, 2, ..., 20 bps.
        cal = tuple(
            _obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", observed_credit_spread_bps=100.0 + i)
            for i in range(1, 21)
        )
        cfg = ConformalConfig(
            coverage_levels=(0.90, 0.95),
            min_calibration_size=20,
            estimator_config=EstimatorConfig(top_k=5),
        )
        calibrator = calibrate_conformal_predictor(ref, cal, config=cfg)
        assert calibrator.is_calibrated is True
        assert calibrator.calibration_sample_size == 20
        # n = 20: 90% -> ceil(21 * 0.9) = 19 -> 19.0; 95% -> ceil(21 * 0.95) = 20 -> 20.0
        assert calibrator.level_summaries[0.90].conformal_quantile_bps == pytest.approx(19.0)
        assert calibrator.level_summaries[0.95].conformal_quantile_bps == pytest.approx(20.0)

        target = _obs("TARGET_1", issuer_id="T_ISS", observed_credit_spread_bps=None)
        pred = predict_conformal_interval(target, ref, calibrator, config=cfg)
        assert pred.is_predicted is True
        assert pred.point_estimate_bps == pytest.approx(100.0)
        # Weighted MAD is 0.0, strictly distinct from conformal intervals.
        assert pred.weighted_dispersion_bps == pytest.approx(0.0)

        iv90 = pred.intervals[0.90]
        iv95 = pred.intervals[0.95]
        assert iv90.lower_bps == pytest.approx(81.0)
        assert iv90.upper_bps == pytest.approx(119.0)
        assert iv90.width_bps == pytest.approx(38.0)

        assert iv95.lower_bps == pytest.approx(80.0)
        assert iv95.upper_bps == pytest.approx(120.0)
        assert iv95.width_bps == pytest.approx(40.0)
        assert iv95.width_bps >= iv90.width_bps

    def test_lower_bound_clamped_at_zero_preserves_raw_lower(self) -> None:
        ref = tuple(
            _obs(f"REF_{i}", issuer_id=f"REF_ISS_{i}", observed_credit_spread_bps=10.0)
            for i in range(4)
        )
        cal = tuple(
            _obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", observed_credit_spread_bps=10.0 + 2.0 * i)
            for i in range(1, 21)
        )
        cfg = ConformalConfig(coverage_levels=(0.90,), min_calibration_size=20)
        calibrator = calibrate_conformal_predictor(ref, cal, config=cfg)
        target = _obs("TARGET_LOW", issuer_id="T_ISS", observed_credit_spread_bps=None)
        pred = predict_conformal_interval(target, ref, calibrator, config=cfg)

        iv = pred.intervals[0.90]
        assert iv.raw_lower_bps < 0.0
        assert iv.lower_bps == 0.0
        assert iv.width_bps == pytest.approx(iv.upper_bps)

    def test_calibration_and_test_leakage_strictly_rejected(self) -> None:
        ref = self._build_reference_pool()
        cal = tuple(
            _obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", observed_credit_spread_bps=105.0)
            for i in range(20)
        )
        # 1. Overlap between reference_pool and calibration_observations.
        leaky_cal = cal + (ref[0],)
        with pytest.raises(ValueError, match="strictly disjoint"):
            calibrate_conformal_predictor(ref, leaky_cal)

        calibrator = calibrate_conformal_predictor(ref, cal)

        # 2. Reusing a calibration observation in predict_conformal_interval.
        with pytest.raises(ValueError, match="belongs to the calibration set"):
            predict_conformal_interval(cal[0], ref, calibrator)

        # 3. Reusing a calibration observation in evaluate_conformal_coverage.
        test_with_cal = (
            _obs("TEST_1", issuer_id="TE_ISS_1", observed_credit_spread_bps=105.0),
            cal[3],
        )
        with pytest.raises(ValueError, match="must not be reused as independent test"):
            evaluate_conformal_coverage(test_with_cal, ref, calibrator)

        # 4. Reusing a reference observation in test_observations.
        test_with_ref = (
            _obs("TEST_1", issuer_id="TE_ISS_1", observed_credit_spread_bps=105.0),
            ref[1],
        )
        with pytest.raises(ValueError, match="Reference-pool observations must not be reused"):
            evaluate_conformal_coverage(test_with_ref, ref, calibrator)

        # 5. Passing a different reference_pool to predict_conformal_interval.
        altered_ref = ref[:-1]
        target = _obs("TEST_UNSEEN", issuer_id="TE_ISS_2", observed_credit_spread_bps=None)
        with pytest.raises(ValueError, match="do not match the fixed reference pool"):
            predict_conformal_interval(target, altered_ref, calibrator)

    def test_insufficient_calibration_sample_size_handled_gracefully(self) -> None:
        ref = self._build_reference_pool()
        # Only 12 usable calibration observations (plus 1 missing spread skipped).
        cal = tuple(
            _obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", observed_credit_spread_bps=110.0)
            for i in range(12)
        ) + (_obs("CAL_MISSING", issuer_id="CAL_ISS_M", observed_credit_spread_bps=None),)

        # Default min_calibration_size=20 -> neither 90% nor 95% calibrated.
        calibrator = calibrate_conformal_predictor(ref, cal)
        assert calibrator.calibration_sample_size == 12
        assert calibrator.is_calibrated is False
        assert len(calibrator.skipped_calibration) == 1
        assert "skipped_calibration_observations:1" in calibrator.warnings
        assert any(w.startswith("insufficient_calibration_data:") for w in calibrator.warnings)

        target = _obs("TARGET_1", issuer_id="T_ISS", observed_credit_spread_bps=None)
        pred = predict_conformal_interval(target, ref, calibrator)
        assert pred.is_predicted is False
        assert pred.status == "insufficient_calibration_data"
        assert pred.intervals == {}
        # Point estimate from Phase 2 is still transparently available.
        assert pred.point_estimate_bps == pytest.approx(100.0)

        # With min_calibration_size=10, 90% succeeds (n=12 >= 9), 95% still lacks finite-sample n >= 19.
        partial_cfg = ConformalConfig(coverage_levels=(0.90, 0.95), min_calibration_size=10)
        partial_cal = calibrate_conformal_predictor(ref, cal, config=partial_cfg)
        assert partial_cal.is_calibrated is True
        assert partial_cal.level_summaries[0.90].is_sufficient is True
        assert partial_cal.level_summaries[0.95].is_sufficient is False

    def test_outliers_and_insufficient_comparables_during_calibration_and_test(self) -> None:
        ref = self._build_reference_pool()
        # 19 normal calibration points + 1 extreme calibration outlier (600 bps -> residual 500).
        cal = tuple(
            _obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", observed_credit_spread_bps=105.0)
            for i in range(19)
        ) + (
            _obs("CAL_OUTLIER", issuer_id="CAL_ISS_OUT", observed_credit_spread_bps=600.0),
        )
        cfg = ConformalConfig(coverage_levels=(0.90, 0.95), min_calibration_size=20)
        calibrator = calibrate_conformal_predictor(ref, cal, config=cfg)

        # At n=20: 90% uses rank 19 (5.0 bps); 95% uses rank 20 (the retained 500.0 bps outlier residual).
        assert calibrator.level_summaries[0.90].conformal_quantile_bps == pytest.approx(5.0)
        assert calibrator.level_summaries[0.95].conformal_quantile_bps == pytest.approx(500.0)

        # Test observation with incompatible seniority abstains rather than fabricating an interval.
        incompatible_test = _obs(
            "TEST_SUB",
            issuer_id="TE_ISS_SUB",
            seniority="subordinated",
            observed_credit_spread_bps=250.0,
        )
        valid_covered_test = _obs(
            "TEST_OK",
            issuer_id="TE_ISS_OK",
            observed_credit_spread_bps=104.0,
        )
        valid_missed_90_test = _obs(
            "TEST_MISS90",
            issuer_id="TE_ISS_MISS",
            observed_credit_spread_bps=120.0,
        )
        missing_spread_test = _obs(
            "TEST_NONE",
            issuer_id="TE_ISS_NONE",
            observed_credit_spread_bps=None,
        )

        report = evaluate_conformal_coverage(
            (incompatible_test, valid_covered_test, valid_missed_90_test, missing_spread_test),
            ref,
            calibrator,
            config=cfg,
        )
        assert report.total_test_observations == 4
        assert report.evaluated_test_count == 2
        assert report.abstained_test_count == 2
        assert report.abstention_rate == pytest.approx(0.5)

        eval90 = report.level_evaluations[0.90]
        assert eval90.covered_count == 1
        assert eval90.empirical_coverage == pytest.approx(0.5)
        assert eval90.average_interval_width_bps == pytest.approx(10.0)

        eval95 = report.level_evaluations[0.95]
        assert eval95.covered_count == 2
        assert eval95.empirical_coverage == pytest.approx(1.0)


class TestSplitReproducibilityAndValidation:
    def test_split_and_calibration_reproducibility(self) -> None:
        pool = generate_synthetic_observations(n_observations=200, seed=99, n_issuers=30)
        r1, c1, t1 = split_observations(pool, reference_fraction=0.5, calibration_fraction=0.25, seed=7)
        r2, c2, t2 = split_observations(pool, reference_fraction=0.5, calibration_fraction=0.25, seed=7)
        assert r1 == r2
        assert c1 == c2
        assert t1 == t2

        r_ids = {o.instrument_id for o in r1}
        c_ids = {o.instrument_id for o in c1}
        t_ids = {o.instrument_id for o in t1}
        assert len(r1) + len(c1) + len(t1) == 200
        assert r_ids.isdisjoint(c_ids)
        assert r_ids.isdisjoint(t_ids)
        assert c_ids.isdisjoint(t_ids)

        cal1 = calibrate_conformal_predictor(r1, c1)
        cal2 = calibrate_conformal_predictor(r2, c2)
        assert cal1 == cal2

    def test_synthetic_empirical_coverage_experiment(self) -> None:
        # End-to-end exchangeable synthetic split verifying empirical coverage near nominal levels.
        data = generate_synthetic_observations(
            n_observations=500,
            seed=42,
            n_issuers=60,
            noise_std_bps=12.0,
            outlier_fraction=0.05,
        )
        ref, cal, test = split_observations(
            data,
            reference_fraction=0.50,
            calibration_fraction=0.25,
            seed=123,
        )
        cfg = ConformalConfig(
            coverage_levels=(0.90, 0.95),
            min_calibration_size=30,
            estimator_config=EstimatorConfig(top_k=5, min_similarity=0.50),
        )
        calibrator = calibrate_conformal_predictor(ref, cal, config=cfg)
        report = evaluate_conformal_coverage(test, ref, calibrator, config=cfg)

        assert calibrator.calibration_sample_size >= 80
        assert report.evaluated_test_count >= 80
        cov90 = report.level_evaluations[0.90].empirical_coverage
        cov95 = report.level_evaluations[0.95].empirical_coverage
        w90 = report.level_evaluations[0.90].average_interval_width_bps
        w95 = report.level_evaluations[0.95].average_interval_width_bps

        assert cov90 is not None and 0.80 <= cov90 <= 1.0
        assert cov95 is not None and 0.85 <= cov95 <= 1.0
        assert w90 is not None and w95 is not None and w95 >= w90

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="coverage_levels"):
            ConformalConfig(coverage_levels=())
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            ConformalConfig(coverage_levels=(1.0,))
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            ConformalConfig(coverage_levels=(0.0,))
        with pytest.raises(ValueError, match="duplicate"):
            ConformalConfig(coverage_levels=(0.90, 0.90))
        with pytest.raises(TypeError, match="real number"):
            ConformalConfig(coverage_levels=(True,))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="min_calibration_size"):
            ConformalConfig(min_calibration_size=0)

        with pytest.raises(ValueError, match="non-empty"):
            compute_finite_sample_conformal_quantile([], 0.90)
        with pytest.raises(ValueError, match=">= 0"):
            compute_finite_sample_conformal_quantile([-1.0, 2.0], 0.90)
        with pytest.raises(ValueError, match="finite"):
            compute_finite_sample_conformal_quantile([math.nan, 2.0], 0.90)
        with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
            compute_finite_sample_conformal_quantile([1.0, 2.0], 1.2)

        with pytest.raises(ValueError, match="strictly < 1.0"):
            split_observations(
                [_obs("A"), _obs("B"), _obs("C")],
                reference_fraction=0.6,
                calibration_fraction=0.4,
            )
        with pytest.raises(ValueError, match="At least 3"):
            split_observations([_obs("A"), _obs("B")])
