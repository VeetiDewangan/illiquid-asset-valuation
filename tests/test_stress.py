"""Unit tests for Phase 5 Step 1 standalone deterministic stress-testing engine."""

from dataclasses import FrozenInstanceError, replace
from datetime import date
import math
from types import MappingProxyType
from unittest.mock import patch

import pytest

from credence.bridge import (
    BridgedAnalysisResult,
    CreditMetadata,
    run_staged_bond_analysis,
    spread_to_annual_effective_rate,
)
from credence.comparables import EstimatorConfig
from credence.conformal import ConformalConfig, calibrate_conformal_predictor
from credence.schemas import BondSpec, InstrumentObservation
from credence.stress import (
    MAX_RATE_SHOCK_BPS,
    MAX_SPREAD_SHOCK_BPS,
    RISK_FREE_BASELINE_TOLERANCE,
    ScenarioSpec,
    StressTestReport,
    default_preset_scenarios,
    evaluate_scenario,
    run_stress_suite,
)
from credence.valuation import value_bond


def _make_bond(
    *,
    coupon_rate: float = 0.0725,
    coupon_frequency: int = 2,
    maturity_date: date = date(2031, 6, 15),
) -> BondSpec:
    return BondSpec(
        face_value=1000.0,
        annual_coupon_rate=coupon_rate,
        issue_date=date(2024, 6, 15),
        settlement_date=date(2026, 6, 15),
        maturity_date=maturity_date,
        coupon_frequency=coupon_frequency,
        annual_discount_rate=0.06,
    )


def _make_obs(
    instrument_id: str,
    *,
    issuer_id: str = "SYNTH_ISS_1",
    spread_bps: float = 150.0,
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
        is_synthetic=True,
    )


def _build_analysis(
    *,
    annual_risk_free_rate: float = 0.055,
    compounding_convention: str = "annual_effective",
    ref_spread_bps: float = 150.0,
    instrument_type: str = "fixed_rate_bullet",
    coupon_frequency: int = 2,
    maturity_date: date = date(2031, 6, 15),
) -> BridgedAnalysisResult:
    ref_pool = tuple(
        _make_obs(f"REF_{i}", issuer_id=f"REF_ISS_{i}", spread_bps=ref_spread_bps)
        for i in range(5)
    )
    cal_set = tuple(
        _make_obs(f"CAL_{i}", issuer_id=f"CAL_ISS_{i}", spread_bps=ref_spread_bps + float(i))
        for i in range(1, 21)
    )
    cfg = ConformalConfig(
        coverage_levels=(0.90, 0.95),
        min_calibration_size=20,
        estimator_config=EstimatorConfig(top_k=5, min_similarity=0.50),
    )
    calibrator = calibrate_conformal_predictor(ref_pool, cal_set, config=cfg)
    bond = _make_bond(coupon_frequency=coupon_frequency, maturity_date=maturity_date)
    meta = CreditMetadata(
        instrument_id="USER_STRESS_TARGET",
        issuer_id="USER_STRESS_ISS",
        sector="industrials",
        instrument_type=instrument_type,
        credit_rating="BBB+",
        seniority="senior_unsecured",
        is_synthetic=False,
    )
    return run_staged_bond_analysis(
        bond,
        meta,
        annual_risk_free_rate=annual_risk_free_rate,
        reference_pool=ref_pool,
        calibrator=calibrator,
        conformal_config=cfg,
        compounding_convention=compounding_convention,
    )


class TestScenarioValidationAndImmutability:
    def test_scenario_spec_validation_and_immutability(self) -> None:
        spec = ScenarioSpec(name="Rate +100", rate_shock_bps=100.0, spread_shock_bps=0.0)
        assert spec.is_illustrative is True
        with pytest.raises(FrozenInstanceError):
            spec.rate_shock_bps = 200.0  # type: ignore[misc]

        with pytest.raises(ValueError, match="non-empty"):
            ScenarioSpec(name="   ")
        with pytest.raises(ValueError, match="is_illustrative must be True"):
            ScenarioSpec(name="Bad", is_illustrative=False)
        with pytest.raises(TypeError, match="real number"):
            ScenarioSpec(name="Bad", rate_shock_bps=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            ScenarioSpec(name="Bad", spread_shock_bps=math.nan)
        with pytest.raises(ValueError, match="MAX_RATE_SHOCK_BPS"):
            ScenarioSpec(name="Huge Rate", rate_shock_bps=MAX_RATE_SHOCK_BPS + 1.0)
        with pytest.raises(ValueError, match="MAX_RATE_SHOCK_BPS"):
            ScenarioSpec(name="Huge Neg Rate", rate_shock_bps=-(MAX_RATE_SHOCK_BPS + 1.0))
        with pytest.raises(ValueError, match="MAX_SPREAD_SHOCK_BPS"):
            ScenarioSpec(name="Huge Spread", spread_shock_bps=MAX_SPREAD_SHOCK_BPS + 1.0)
        with pytest.raises(ValueError, match="MAX_SPREAD_SHOCK_BPS"):
            ScenarioSpec(name="Huge Neg Spread", spread_shock_bps=-(MAX_SPREAD_SHOCK_BPS + 1.0))

        # Exact boundary values within the tightened limits are accepted.
        bound_ok = ScenarioSpec(
            name="Boundary",
            rate_shock_bps=-MAX_RATE_SHOCK_BPS,
            spread_shock_bps=MAX_SPREAD_SHOCK_BPS,
        )
        assert bound_ok.rate_shock_bps == -2_500.0
        assert bound_ok.spread_shock_bps == 5_000.0

    def test_outputs_are_immutable_and_marked_uncalibrated(self) -> None:
        analysis = _build_analysis()
        report = run_stress_suite(analysis)
        assert isinstance(report, StressTestReport)
        assert report.is_illustrative is True
        assert report.is_calibrated_under_shock is False
        assert len(report.outcomes) == len(default_preset_scenarios())
        assert report.valid_scenario_count == len(default_preset_scenarios())
        assert report.invalid_scenario_count == 0

        with pytest.raises(FrozenInstanceError):
            report.valid_scenario_count = 0  # type: ignore[misc]

        outcome = report.outcomes[0]
        assert outcome.is_illustrative is True
        assert outcome.is_calibrated_under_shock is False
        assert isinstance(outcome.shifted_spread_bands, MappingProxyType)
        assert isinstance(outcome.stressed_price_bands, MappingProxyType)
        with pytest.raises(TypeError):
            outcome.shifted_spread_bands[0.99] = None  # type: ignore[index]
        with pytest.raises(TypeError):
            outcome.stressed_price_bands[0.99] = None  # type: ignore[index]
        for band in outcome.shifted_spread_bands.values():
            assert band.band_label == "uncalibrated_deterministic_sensitivity_band"
            assert band.is_calibrated_under_shock is False
        for pband in outcome.stressed_price_bands.values():
            assert pband.band_label == "uncalibrated_deterministic_sensitivity_band"
            assert pband.is_calibrated_under_shock is False


class TestScenarioCalculationsAndConventions:
    @pytest.mark.parametrize("convention", ["annual_effective", "nominal_periodic"])
    def test_zero_shock_reproduces_unstressed_baseline_and_credit_prices(
        self, convention: str
    ) -> None:
        analysis = _build_analysis(compounding_convention=convention)
        assert analysis.implied_pricing is not None

        zero = ScenarioSpec(name="Zero", rate_shock_bps=0.0, spread_shock_bps=0.0)
        out = evaluate_scenario(analysis, zero)

        assert out.is_valid is True
        assert out.status == "evaluated"
        assert out.compounding_convention == convention
        assert out.shocked_risk_free_baseline == analysis.risk_free_baseline
        assert out.risk_free_dirty_price_change == pytest.approx(0.0)
        assert out.risk_free_clean_price_change == pytest.approx(0.0)

        assert out.shocked_point_spread_bps == pytest.approx(
            analysis.implied_pricing.point_spread_bps
        )
        assert out.shocked_credit_valuation == analysis.implied_pricing.point_valuation
        assert out.credit_dirty_price_change == pytest.approx(0.0)
        assert out.credit_clean_price_change == pytest.approx(0.0)

        for lvl, base_piv in analysis.implied_pricing.interval_valuations.items():
            s_piv = out.stressed_price_bands[lvl]
            assert s_piv.dirty_price_lower == pytest.approx(base_piv.dirty_price_lower)
            assert s_piv.dirty_price_point == pytest.approx(base_piv.dirty_price_point)
            assert s_piv.dirty_price_upper == pytest.approx(base_piv.dirty_price_upper)

    def test_risk_free_only_shocks_leave_credit_spread_unchanged(self) -> None:
        analysis = _build_analysis()
        assert analysis.implied_pricing is not None

        up = evaluate_scenario(
            analysis, ScenarioSpec(name="RF +100", rate_shock_bps=100.0, spread_shock_bps=0.0)
        )
        down = evaluate_scenario(
            analysis, ScenarioSpec(name="RF -100", rate_shock_bps=-100.0, spread_shock_bps=0.0)
        )

        # Positive RF shock reduces both RF baseline and credit-adjusted prices.
        assert up.risk_free_dirty_price_change is not None and up.risk_free_dirty_price_change < 0.0
        assert up.credit_dirty_price_change is not None and up.credit_dirty_price_change < 0.0
        assert up.shocked_point_spread_bps == pytest.approx(
            analysis.implied_pricing.point_spread_bps
        )
        for lvl, base_iv in analysis.conformal_prediction.intervals.items():
            assert up.shifted_spread_bands[lvl].shocked_lower_bps == pytest.approx(base_iv.lower_bps)
            assert up.shifted_spread_bands[lvl].shocked_upper_bps == pytest.approx(base_iv.upper_bps)

        # Negative RF shock increases both RF baseline and credit-adjusted prices.
        assert down.risk_free_dirty_price_change is not None and down.risk_free_dirty_price_change > 0.0
        assert down.credit_dirty_price_change is not None and down.credit_dirty_price_change > 0.0
        assert down.shocked_point_spread_bps == pytest.approx(
            analysis.implied_pricing.point_spread_bps
        )

    def test_credit_spread_only_shocks_leave_risk_free_baseline_unchanged(self) -> None:
        analysis = _build_analysis()
        wide = evaluate_scenario(
            analysis, ScenarioSpec(name="Spread +150", rate_shock_bps=0.0, spread_shock_bps=150.0)
        )
        assert wide.shocked_risk_free_baseline == analysis.risk_free_baseline
        assert wide.risk_free_dirty_price_change == pytest.approx(0.0)
        assert wide.risk_free_clean_price_change == pytest.approx(0.0)
        assert wide.credit_dirty_price_change is not None and wide.credit_dirty_price_change < 0.0
        assert wide.credit_clean_price_change is not None and wide.credit_clean_price_change < 0.0

    @pytest.mark.parametrize("convention", ["annual_effective", "nominal_periodic"])
    def test_combined_shocks_match_direct_engine_and_invert_endpoints(
        self, convention: str
    ) -> None:
        analysis = _build_analysis(
            annual_risk_free_rate=0.055,
            compounding_convention=convention,
        )
        assert analysis.implied_pricing is not None
        scenario = ScenarioSpec(
            name="Combined +75 / +125",
            rate_shock_bps=75.0,
            spread_shock_bps=125.0,
        )

        with (
            patch("credence.stress.value_bond", wraps=value_bond) as mock_vb,
            patch(
                "credence.stress.spread_to_annual_effective_rate",
                wraps=spread_to_annual_effective_rate,
            ) as mock_rate,
        ):
            out = evaluate_scenario(analysis, scenario)
            # Delegated directly to existing engine functions (RF + point + 2*(2 levels) = 6 calls).
            assert mock_vb.call_count == 6
            assert mock_rate.call_count == 6

        expected_rf = 0.055 + 75.0 / 10_000.0
        expected_pt_spread = 150.0 + 125.0
        expected_all_in = spread_to_annual_effective_rate(
            expected_rf,
            expected_pt_spread,
            coupon_frequency=analysis.bond.coupon_frequency,
            compounding_convention=convention,
        )
        direct_pt_val = value_bond(
            replace(analysis.bond, annual_discount_rate=expected_all_in)
        )
        assert out.shocked_credit_valuation == direct_pt_val

        # Verify actual repriced endpoints and monotonic inversion (without asserting universal width rules).
        for lvl, pband in out.stressed_price_bands.items():
            sband = out.shifted_spread_bands[lvl]
            r_low = spread_to_annual_effective_rate(
                expected_rf,
                sband.shocked_lower_bps,
                coupon_frequency=analysis.bond.coupon_frequency,
                compounding_convention=convention,
            )
            r_high = spread_to_annual_effective_rate(
                expected_rf,
                sband.shocked_upper_bps,
                coupon_frequency=analysis.bond.coupon_frequency,
                compounding_convention=convention,
            )
            val_at_lower_spread = value_bond(replace(analysis.bond, annual_discount_rate=r_low))
            val_at_upper_spread = value_bond(replace(analysis.bond, annual_discount_rate=r_high))

            assert pband.dirty_price_lower == pytest.approx(val_at_upper_spread.dirty_price)
            assert pband.dirty_price_upper == pytest.approx(val_at_lower_spread.dirty_price)
            assert pband.dirty_price_lower < pband.dirty_price_point < pband.dirty_price_upper
            assert pband.clean_price_lower < pband.clean_price_point < pband.clean_price_upper


class TestEdgeCasesAndAbstention:
    def test_negative_shocked_spreads_preserved_and_warned_not_floored(self) -> None:
        # Base spread 150 bps; 90% interval [131, 169]; shock -200 bps -> point = -50 bps, band = [-69, -31].
        analysis = _build_analysis(annual_risk_free_rate=0.055, ref_spread_bps=150.0)
        tight = ScenarioSpec(
            name="Extreme Tightening (-200 bps)",
            rate_shock_bps=0.0,
            spread_shock_bps=-200.0,
        )
        out = evaluate_scenario(analysis, tight)
        assert out.is_valid is True
        assert out.shocked_point_spread_bps == pytest.approx(-50.0)
        assert any(w.startswith("negative_shocked_point_spread:-50.00bps") for w in out.warnings)

        band90 = out.shifted_spread_bands[0.90]
        assert band90.shocked_lower_bps == pytest.approx(-69.0)
        assert band90.shocked_upper_bps == pytest.approx(-31.0)
        assert band90.has_negative_spread is True
        assert any("negative_shocked_band_lower:90%" in w for w in out.warnings)

        # Effective rate 0.055 - 0.005 = 0.050 > -1.0, so prices remain well-defined and inverted.
        pband90 = out.stressed_price_bands[0.90]
        assert pband90.dirty_price_lower < pband90.dirty_price_point < pband90.dirty_price_upper

    def test_mild_negative_risk_free_rate_works(self) -> None:
        analysis = _build_analysis(annual_risk_free_rate=0.005, ref_spread_bps=20.0)
        out = evaluate_scenario(
            analysis,
            ScenarioSpec(name="Negative RF (-100 bps)", rate_shock_bps=-100.0, spread_shock_bps=0.0),
        )
        assert out.is_valid is True
        assert out.shocked_risk_free_rate == pytest.approx(-0.005)
        assert out.shocked_risk_free_discount_rate == pytest.approx(-0.005)
        assert out.risk_free_dirty_price_change is not None and out.risk_free_dirty_price_change > 0.0

    def test_invalid_domain_rate_scenarios_isolated_from_valid_scenarios(self) -> None:
        # Start near -1.0 (-0.85) so shocks strictly within MAX_RATE_SHOCK_BPS / MAX_SPREAD_SHOCK_BPS
        # cross the <= -1.0 threshold at either the RF stage or the credit stage.
        analysis = _build_analysis(
            annual_risk_free_rate=-0.85,
            ref_spread_bps=50.0,
        )
        scenarios = (
            ScenarioSpec(name="Valid +100", rate_shock_bps=100.0, spread_shock_bps=50.0),
            ScenarioSpec(name="Invalid RF <= -100%", rate_shock_bps=-2_000.0, spread_shock_bps=0.0),
            ScenarioSpec(name="Invalid Credit <= -100%", rate_shock_bps=0.0, spread_shock_bps=-2_500.0),
        )
        report = run_stress_suite(analysis, scenarios)
        assert report.valid_scenario_count == 1
        assert report.invalid_scenario_count == 2

        valid_out, invalid_rf, invalid_credit = report.outcomes
        assert valid_out.is_valid is True
        assert valid_out.status == "evaluated"

        assert invalid_rf.is_valid is False
        assert invalid_rf.status == "invalid_domain"
        assert invalid_rf.shocked_risk_free_baseline is None
        assert invalid_rf.error_reason is not None and "> -1.0" in invalid_rf.error_reason

        assert invalid_credit.is_valid is False
        assert invalid_credit.status == "invalid_domain"
        assert invalid_credit.shocked_risk_free_baseline is not None
        assert invalid_credit.shocked_credit_valuation is None
        assert invalid_credit.error_reason is not None and "> -1.0" in invalid_credit.error_reason

    def test_overflow_scenario_isolated_from_valid_scenarios(self) -> None:
        # 1474-year bond so +2,500 RF / +5,000 Spread triggers genuine OverflowError in (1 + r)^t
        # while staying within MAX_RATE_SHOCK_BPS / MAX_SPREAD_SHOCK_BPS.
        analysis = _build_analysis(
            annual_risk_free_rate=0.05,
            maturity_date=date(3500, 6, 15),
        )
        scenarios = (
            ScenarioSpec(name="Valid +100", rate_shock_bps=100.0, spread_shock_bps=50.0),
            ScenarioSpec(
                name="Extreme Overflow",
                rate_shock_bps=MAX_RATE_SHOCK_BPS,
                spread_shock_bps=MAX_SPREAD_SHOCK_BPS,
            ),
        )
        report = run_stress_suite(analysis, scenarios)
        assert report.valid_scenario_count == 1
        assert report.invalid_scenario_count == 1

        valid_out, invalid_ovf = report.outcomes
        assert valid_out.is_valid is True
        assert valid_out.status == "evaluated"

        assert invalid_ovf.is_valid is False
        assert invalid_ovf.status == "invalid_domain"
        assert invalid_ovf.error_reason is not None

    def test_abstained_analysis_rejects_omitted_compounding_convention(self) -> None:
        analysis = _build_analysis(
            annual_risk_free_rate=0.06,
            compounding_convention="nominal_periodic",
            instrument_type="convertible_bond",
        )
        assert analysis.implied_pricing is None
        zero = ScenarioSpec(name="Base", rate_shock_bps=0.0, spread_shock_bps=0.0)

        with pytest.raises(ValueError, match="compounding_convention must be explicitly provided"):
            evaluate_scenario(analysis, zero)

        with pytest.raises(ValueError, match="compounding_convention must be explicitly provided"):
            run_stress_suite(analysis, (zero,))

    @pytest.mark.parametrize("convention", ["annual_effective", "nominal_periodic"])
    def test_abstained_analysis_rejects_mismatched_risk_free_rate(
        self, convention: str
    ) -> None:
        analysis = _build_analysis(
            annual_risk_free_rate=0.06,
            compounding_convention=convention,
            instrument_type="convertible_bond",
        )
        assert analysis.implied_pricing is None
        zero = ScenarioSpec(name="Base", rate_shock_bps=0.0, spread_shock_bps=0.0)

        # Pick a mismatched rate exceeding RISK_FREE_BASELINE_TOLERANCE (including effective vs nominal).
        wrong_rate = (
            0.06 + max(1e-6, RISK_FREE_BASELINE_TOLERANCE * 1000.0)
            if convention == "annual_effective"
            else 0.0609  # effective rate mistakenly passed as nominal_periodic
        )
        with pytest.raises(ValueError, match="does not match"):
            evaluate_scenario(
                analysis,
                zero,
                annual_risk_free_rate=wrong_rate,
                compounding_convention=convention,
            )
        with pytest.raises(ValueError, match="does not match"):
            run_stress_suite(
                analysis,
                (zero,),
                annual_risk_free_rate=wrong_rate,
                compounding_convention=convention,
            )

    def test_abstained_analysis_accepts_matching_annual_effective_and_nominal_periodic_rates(
        self,
    ) -> None:
        # Case 1: annual_effective baseline at 0.06
        eff_analysis = _build_analysis(
            annual_risk_free_rate=0.06,
            compounding_convention="annual_effective",
            instrument_type="convertible_bond",
        )
        zero = ScenarioSpec(name="Base", rate_shock_bps=0.0, spread_shock_bps=0.0)
        eff_out = evaluate_scenario(
            eff_analysis,
            zero,
            annual_risk_free_rate=0.06,
            compounding_convention="annual_effective",
        )
        assert eff_out.status == "abstained_baseline"
        assert eff_out.shocked_risk_free_baseline == eff_analysis.risk_free_baseline

        # Nominal equivalent of 0.06 effective semi-annual rate: 2 * (sqrt(1.06) - 1)
        nominal_equiv = 2.0 * (math.sqrt(1.06) - 1.0)
        eff_via_nom = evaluate_scenario(
            eff_analysis,
            zero,
            annual_risk_free_rate=nominal_equiv,
            compounding_convention="nominal_periodic",
        )
        assert eff_via_nom.status == "abstained_baseline"
        assert eff_via_nom.shocked_risk_free_baseline is not None
        assert eff_via_nom.shocked_risk_free_baseline.dirty_price == pytest.approx(
            eff_analysis.risk_free_baseline.dirty_price
        )

        # Case 2: nominal_periodic baseline at 0.06 -> effective 0.0609
        nom_analysis = _build_analysis(
            annual_risk_free_rate=0.06,
            compounding_convention="nominal_periodic",
            instrument_type="convertible_bond",
        )
        nom_out = evaluate_scenario(
            nom_analysis,
            zero,
            annual_risk_free_rate=0.06,
            compounding_convention="nominal_periodic",
        )
        assert nom_out.status == "abstained_baseline"
        assert nom_out.shocked_risk_free_baseline == nom_analysis.risk_free_baseline

        # Explicit convention with omitted annual_risk_free_rate infers baseline rate accurately.
        nom_inferred = evaluate_scenario(
            nom_analysis,
            zero,
            compounding_convention="nominal_periodic",
        )
        assert nom_inferred.status == "abstained_baseline"
        assert nom_inferred.shocked_risk_free_baseline is not None
        assert nom_inferred.shocked_risk_free_baseline.dirty_price == pytest.approx(
            nom_analysis.risk_free_baseline.dirty_price
        )

    @pytest.mark.parametrize("convention", ["annual_effective", "nominal_periodic"])
    def test_abstention_preserves_risk_free_baseline_and_withholds_credit_outputs(
        self, convention: str
    ) -> None:
        analysis = _build_analysis(
            annual_risk_free_rate=0.06,
            compounding_convention=convention,
            instrument_type="convertible_bond",
        )
        assert analysis.implied_pricing is None
        assert analysis.conformal_prediction.is_predicted is False

        scenarios = (
            ScenarioSpec(name="Base", rate_shock_bps=0.0, spread_shock_bps=0.0),
            ScenarioSpec(name="Combined +100/+200", rate_shock_bps=100.0, spread_shock_bps=200.0),
        )
        report = run_stress_suite(
            analysis,
            scenarios,
            annual_risk_free_rate=0.06,
            compounding_convention=convention,
        )
        assert report.base_abstained is True
        assert report.base_abstention_reason == analysis.conformal_prediction.abstention_reason
        assert (
            report.base_abstention_reason is not None
            and report.base_abstention_reason.startswith("insufficient_comparables")
        )
        assert report.base_point_spread_bps is None
        assert report.base_credit_dirty_price is None
        assert report.valid_scenario_count == 2

        base_out, shock_out = report.outcomes
        assert base_out.status == "abstained_baseline"
        assert base_out.shocked_risk_free_baseline == analysis.risk_free_baseline
        assert base_out.shocked_credit_valuation is None
        assert len(base_out.shifted_spread_bands) == 0
        assert len(base_out.stressed_price_bands) == 0

        assert shock_out.is_valid is True
        assert shock_out.status == "abstained_baseline"
        assert shock_out.abstention_reason == report.base_abstention_reason
        assert shock_out.risk_free_dirty_price_change is not None and shock_out.risk_free_dirty_price_change < 0.0
        assert shock_out.shocked_point_spread_bps is None
        assert shock_out.shocked_credit_valuation is None
        assert len(shock_out.shifted_spread_bands) == 0
        assert len(shock_out.stressed_price_bands) == 0
