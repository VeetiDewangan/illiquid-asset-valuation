"""Unit tests for Phase 4 spread-to-valuation bridge (Step 1)."""

from datetime import date
import math
from types import MappingProxyType
from unittest.mock import patch

import pytest

from credence.bridge import (
    BridgedAnalysisResult,
    CreditMetadata,
    bond_to_observation,
    run_staged_bond_analysis,
    spread_to_annual_effective_rate,
)
from credence.cashflows import year_fraction
from credence.comparables import EstimatorConfig, SimilarityConfig, analyze_top_k_sensitivity
from credence.conformal import (
    ConformalConfig,
    calibrate_conformal_predictor,
    predict_conformal_interval,
    split_observations,
)
from credence.schemas import BondSpec, InstrumentObservation
from credence.synthetic_data import generate_synthetic_observations


def _sample_bond(
    *,
    issue_date: date = date(2024, 6, 15),
    settlement_date: date = date(2026, 6, 15),
    maturity_date: date = date(2031, 6, 15),
    coupon_rate: float = 0.0725,
    coupon_frequency: int = 2,
) -> BondSpec:
    return BondSpec(
        face_value=1000.0,
        annual_coupon_rate=coupon_rate,
        issue_date=issue_date,
        settlement_date=settlement_date,
        maturity_date=maturity_date,
        coupon_frequency=coupon_frequency,
        annual_discount_rate=0.06,
    )


def _sample_obs(
    instrument_id: str,
    *,
    issuer_id: str = "SYNTH_ISS_1",
    spread_bps: float = 150.0,
    is_synthetic: bool = True,
) -> InstrumentObservation:
    return InstrumentObservation(
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        sector="industrials",
        instrument_type="fixed_rate_bullet",
        credit_rating="BBB+",
        seniority="senior_unsecured",
        coupon_rate=0.0725,
        remaining_maturity_years=5.0,
        observed_credit_spread_bps=spread_bps,
        observation_date=date(2026, 6, 15),
        is_synthetic=is_synthetic,
    )


class TestBondToObservationAndProvenance:
    def test_reuses_year_fraction_and_preserves_explicit_provenance(self) -> None:
        # Leap-year span 2024-02-29 -> 2025-02-28 = 365 days; 2024-01-01 -> 2025-01-01 = 366 days.
        leap_bond = _sample_bond(
            issue_date=date(2024, 1, 1),
            settlement_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_frequency=1,
        )
        user_meta = CreditMetadata(
            instrument_id="USER_BOND_001",
            issuer_id="USER_CORP_A",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )
        with patch(
            "credence.bridge.year_fraction",
            wraps=year_fraction,
        ) as mock_yf:
            obs = bond_to_observation(leap_bond, user_meta)
            assert mock_yf.call_count == 1
            mock_yf.assert_called_once_with(
                date(2024, 1, 1),
                date(2025, 1, 1),
                convention="ACT/365F",
            )

        assert obs.remaining_maturity_years == pytest.approx(366.0 / 365.0)
        assert obs.coupon_rate == pytest.approx(leap_bond.annual_coupon_rate)
        assert obs.observed_credit_spread_bps is None
        assert obs.observation_date == leap_bond.settlement_date
        assert obs.is_synthetic is False

        # Explicit synthetic target preserves is_synthetic=True.
        synth_meta = CreditMetadata(
            instrument_id="SYNTH_TARGET_001",
            issuer_id="SYNTH_ISSUER_X",
            is_synthetic=True,
        )
        synth_obs = bond_to_observation(leap_bond, synth_meta)
        assert synth_obs.is_synthetic is True
        assert synth_obs.sector is None

    def test_credit_metadata_validation_and_required_bond_coupon_not_coerced(self) -> None:
        with pytest.raises(ValueError, match="sector must be a non-empty string or None"):
            CreditMetadata(
                instrument_id="USER_1",
                issuer_id="ISS_1",
                sector="",
                is_synthetic=False,
            )
        with pytest.raises(TypeError, match="is_synthetic must be a bool"):
            CreditMetadata(
                instrument_id="USER_1",
                issuer_id="ISS_1",
                is_synthetic="no",  # type: ignore[arg-type]
            )

        # Missing or negative required contractual coupon_rate must fail explicitly, never default to 0.
        with pytest.raises(TypeError, match="annual_coupon_rate must be a real number"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=None,  # type: ignore[arg-type]
                issue_date=date(2024, 6, 15),
                settlement_date=date(2026, 6, 15),
                maturity_date=date(2031, 6, 15),
                coupon_frequency=2,
                annual_discount_rate=0.06,
            )
        with pytest.raises(ValueError, match="annual_coupon_rate must be non-negative"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=-0.01,
                issue_date=date(2024, 6, 15),
                settlement_date=date(2026, 6, 15),
                maturity_date=date(2031, 6, 15),
                coupon_frequency=2,
                annual_discount_rate=0.06,
            )


class TestSpreadToAnnualEffectiveRate:
    def test_annual_effective_and_nominal_periodic_conversions(self) -> None:
        # Annual effective: 0.06 + 150 / 10000 = 0.075
        assert spread_to_annual_effective_rate(
            0.06,
            150.0,
            coupon_frequency=2,
            compounding_convention="annual_effective",
        ) == pytest.approx(0.075)

        # Nominal periodic (semiannual): (1 + 0.075 / 2)^2 - 1 = 0.07640625
        assert spread_to_annual_effective_rate(
            0.06,
            150.0,
            coupon_frequency=2,
            compounding_convention="nominal_periodic",
        ) == pytest.approx((1.0 + 0.075 / 2.0) ** 2 - 1.0)

        # Nominal periodic risk-free baseline (spread = 0): (1 + 0.06 / 4)^4 - 1
        assert spread_to_annual_effective_rate(
            0.06,
            0.0,
            coupon_frequency=4,
            compounding_convention="nominal_periodic",
        ) == pytest.approx((1.0 + 0.06 / 4.0) ** 4 - 1.0)

    def test_rejects_invalid_rates_and_conventions(self) -> None:
        with pytest.raises(ValueError, match="Unsupported compounding_convention"):
            spread_to_annual_effective_rate(
                0.05, 100.0, coupon_frequency=2, compounding_convention="continuous"
            )
        with pytest.raises(TypeError, match="real number"):
            spread_to_annual_effective_rate(True, 100.0, coupon_frequency=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            spread_to_annual_effective_rate(0.05, math.nan, coupon_frequency=2)
        with pytest.raises(ValueError, match="strictly positive"):
            spread_to_annual_effective_rate(
                -2.5, 0.0, coupon_frequency=2, compounding_convention="nominal_periodic"
            )
        with pytest.raises(ValueError, match="> -1.0"):
            spread_to_annual_effective_rate(
                -1.0, 0.0, coupon_frequency=2, compounding_convention="annual_effective"
            )


class TestStagedBondAnalysis:
    def _build_calibrated_setup(
        self,
        *,
        n_cal: int = 20,
        conformal_config: ConformalConfig | None = None,
    ) -> tuple[
        tuple[InstrumentObservation, ...],
        object,
        ConformalConfig,
    ]:
        ref_pool = tuple(
            _sample_obs(f"REF_{i}", issuer_id=f"REF_ISS_{i}", spread_bps=150.0)
            for i in range(5)
        )
        cal_set = tuple(
            _sample_obs(
                f"CAL_{i}",
                issuer_id=f"CAL_ISS_{i}",
                spread_bps=150.0 + float(i),
            )
            for i in range(1, n_cal + 1)
        )
        cfg = (
            conformal_config
            if conformal_config is not None
            else ConformalConfig(
                coverage_levels=(0.90, 0.95),
                min_calibration_size=20,
                estimator_config=EstimatorConfig(top_k=5, min_similarity=0.50),
            )
        )
        calibrator = calibrate_conformal_predictor(ref_pool, cal_set, config=cfg)
        return ref_pool, calibrator, cfg

    def test_nominal_periodic_baseline_consistency_and_stage_separation(self) -> None:
        # All reference spreads = 0.0 bps? Test both 0-spread equivalence and positive spread intervals.
        ref_zero = tuple(
            _sample_obs(f"REFZ_{i}", issuer_id=f"REFZ_ISS_{i}", spread_bps=0.0)
            for i in range(5)
        )
        cal_zero = tuple(
            _sample_obs(f"CALZ_{i}", issuer_id=f"CALZ_ISS_{i}", spread_bps=float(i))
            for i in range(1, 21)
        )
        cfg = ConformalConfig(coverage_levels=(0.90, 0.95), min_calibration_size=20)
        calibrator_zero = calibrate_conformal_predictor(ref_zero, cal_zero, config=cfg)

        bond = _sample_bond(coupon_frequency=2)
        meta = CreditMetadata(
            instrument_id="USER_TARGET_NOM",
            issuer_id="USER_ISSUER_1",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )

        res = run_staged_bond_analysis(
            bond,
            meta,
            annual_risk_free_rate=0.06,
            reference_pool=ref_zero,
            calibrator=calibrator_zero,
            conformal_config=cfg,
            compounding_convention="nominal_periodic",
        )
        assert isinstance(res, BridgedAnalysisResult)
        expected_rf_eff = ((1.0 + 0.06 / 2.0) ** 2) - 1.0
        assert res.risk_free_baseline.bond.annual_discount_rate == pytest.approx(
            expected_rf_eff
        )
        assert res.implied_pricing is not None
        # Since point spread == 0.0 bps, point_valuation must match nominal-periodic risk_free_baseline identically.
        assert res.implied_pricing.point_spread_bps == pytest.approx(0.0)
        assert res.implied_pricing.point_discount_rate == pytest.approx(expected_rf_eff)
        assert res.implied_pricing.point_valuation.dirty_price == pytest.approx(
            res.risk_free_baseline.dirty_price
        )
        assert res.implied_pricing.point_valuation.clean_price == pytest.approx(
            res.risk_free_baseline.clean_price
        )

        # User provenance is preserved even though reference pool is 100% synthetic.
        assert res.target_is_synthetic is False
        assert res.reference_pool_all_synthetic is True
        assert "user-submitted (non-synthetic)" in res.provenance_note

        # Implied price intervals are immutable MappingProxyType and monotonically inverted.
        assert isinstance(res.implied_pricing.interval_valuations, MappingProxyType)
        with pytest.raises(TypeError):
            res.implied_pricing.interval_valuations[0.99] = None  # type: ignore[index]

        iv90 = res.implied_pricing.interval_valuations[0.90]
        iv95 = res.implied_pricing.interval_valuations[0.95]
        assert iv90.dirty_price_lower < iv90.dirty_price_point <= iv90.dirty_price_upper
        assert iv95.dirty_price_lower <= iv90.dirty_price_lower
        assert iv95.dirty_price_upper >= iv90.dirty_price_upper
        assert iv90.clean_price_point - iv90.clean_price_lower == pytest.approx(
            iv90.dirty_price_point - iv90.dirty_price_lower
        )

    def test_calibration_and_prediction_use_exact_same_frozen_estimator_config(self) -> None:
        custom_sim = SimilarityConfig(rating_notch_scale=4.0, missing_feature_penalty=0.15)
        custom_est = EstimatorConfig(
            top_k=4,
            min_similarity=0.60,
            max_issuer_weight=0.35,
            similarity_config=custom_sim,
        )
        frozen_cfg = ConformalConfig(
            coverage_levels=(0.90, 0.95),
            min_calibration_size=20,
            estimator_config=custom_est,
        )

        raw = generate_synthetic_observations(n_observations=240, seed=42, n_issuers=40)
        ref_pool, cal_set, _ = split_observations(raw, seed=123)
        calibrator = calibrate_conformal_predictor(ref_pool, cal_set, config=frozen_cfg)

        bond = _sample_bond()
        meta = CreditMetadata(
            instrument_id="USER_FROZEN_CHECK",
            issuer_id="USER_ISS_Z",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )

        with (
            patch(
                "credence.bridge.predict_conformal_interval",
                wraps=predict_conformal_interval,
            ) as mock_pred,
            patch(
                "credence.bridge.analyze_top_k_sensitivity",
                wraps=analyze_top_k_sensitivity,
            ) as mock_topk,
        ):
            res = run_staged_bond_analysis(
                bond,
                meta,
                annual_risk_free_rate=0.055,
                reference_pool=ref_pool,
                calibrator=calibrator,
                conformal_config=frozen_cfg,
                compounding_convention="annual_effective",
            )
            assert mock_pred.call_count == 1
            assert mock_pred.call_args.kwargs["config"] is frozen_cfg
            assert mock_topk.call_count == 1
            assert mock_topk.call_args.kwargs["config"] is frozen_cfg.estimator_config

        assert res.frozen_conformal_config is frozen_cfg
        assert res.frozen_conformal_config.estimator_config.similarity_config is custom_sim

    def test_abstention_keeps_implied_pricing_none_and_preserves_baseline(self) -> None:
        ref_pool, calibrator, cfg = self._build_calibrated_setup()
        bond = _sample_bond()
        # Incompatible instrument_type -> Phase 2/3 abstain.
        meta = CreditMetadata(
            instrument_id="USER_CONV_001",
            issuer_id="USER_ISS_CONV",
            sector="industrials",
            instrument_type="convertible_bond",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )

        res = run_staged_bond_analysis(
            bond,
            meta,
            annual_risk_free_rate=0.06,
            reference_pool=ref_pool,
            calibrator=calibrator,  # type: ignore[arg-type]
            conformal_config=cfg,
            compounding_convention="nominal_periodic",
        )
        assert res.conformal_prediction.is_predicted is False
        assert res.conformal_prediction.status == "insufficient_comparables"
        assert res.implied_pricing is None
        assert res.target_is_synthetic is False
        # Risk-free baseline contractual valuation remains intact.
        assert res.risk_free_baseline.dirty_price > 0.0
        assert len(res.risk_free_baseline.cash_flows) == 10

    def test_positive_spread_strict_two_sided_price_interval_inversion(self) -> None:
        # Reference pool at 150 bps; calibration residuals 1..20 bps -> q90=19, q95=20.
        # Spread intervals [131, 169] (90%) and [130, 170] (95%) are strictly positive.
        ref_pool, calibrator, cfg = self._build_calibrated_setup(n_cal=20)
        bond = _sample_bond(coupon_frequency=2)
        meta = CreditMetadata(
            instrument_id="USER_POS_SPREAD",
            issuer_id="USER_ISS_POS",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )

        for convention in ("annual_effective", "nominal_periodic"):
            res = run_staged_bond_analysis(
                bond,
                meta,
                annual_risk_free_rate=0.055,
                reference_pool=ref_pool,
                calibrator=calibrator,  # type: ignore[arg-type]
                conformal_config=cfg,
                compounding_convention=convention,
            )
            assert res.implied_pricing is not None
            assert res.implied_pricing.point_spread_bps == pytest.approx(150.0)

            iv90 = res.implied_pricing.interval_valuations[0.90]
            iv95 = res.implied_pricing.interval_valuations[0.95]

            assert iv90.spread_lower_bps == pytest.approx(131.0)
            assert iv90.spread_upper_bps == pytest.approx(169.0)
            assert iv95.spread_lower_bps == pytest.approx(130.0)
            assert iv95.spread_upper_bps == pytest.approx(170.0)

            # Strictly two-sided price inversion: higher spread -> lower price.
            assert iv90.dirty_price_lower < iv90.dirty_price_point < iv90.dirty_price_upper
            assert iv90.clean_price_lower < iv90.clean_price_point < iv90.clean_price_upper
            assert iv95.dirty_price_lower < iv90.dirty_price_lower
            assert iv95.dirty_price_upper > iv90.dirty_price_upper
            assert (
                iv90.valuation_at_upper_spread.dirty_price
                == pytest.approx(iv90.dirty_price_lower)
            )
            assert (
                iv90.valuation_at_lower_spread.dirty_price
                == pytest.approx(iv90.dirty_price_upper)
            )

    def test_insufficient_calibration_data_abstains_without_implied_pricing(self) -> None:
        # Only 10 calibration observations when min_calibration_size=20 -> Phase 2
        # produces a spread estimate, while Phase 3 abstains (is_calibrated=False).
        ref_pool, calibrator, cfg = self._build_calibrated_setup(n_cal=10)
        bond = _sample_bond()
        meta = CreditMetadata(
            instrument_id="USER_UNBAL_CAL",
            issuer_id="USER_ISS_CAL",
            sector="industrials",
            instrument_type="fixed_rate_bullet",
            credit_rating="BBB+",
            seniority="senior_unsecured",
            is_synthetic=False,
        )

        res = run_staged_bond_analysis(
            bond,
            meta,
            annual_risk_free_rate=0.06,
            reference_pool=ref_pool,
            calibrator=calibrator,  # type: ignore[arg-type]
            conformal_config=cfg,
            compounding_convention="annual_effective",
        )
        assert res.spread_estimate.is_sufficient is True
        assert res.spread_estimate.estimated_spread_bps == pytest.approx(150.0)
        assert res.conformal_prediction.is_predicted is False
        assert res.conformal_prediction.status == "insufficient_calibration_data"
        assert res.implied_pricing is None
        assert res.risk_free_baseline.dirty_price > 0.0
        assert len(res.risk_free_baseline.cash_flows) == 10
