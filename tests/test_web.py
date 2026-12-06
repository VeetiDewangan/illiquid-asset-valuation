"""Tests for the Phase 4 local Flask web application."""

from dataclasses import FrozenInstanceError, replace
import re
from unittest.mock import patch

import pytest

from credence.bridge import CreditMetadata, run_staged_bond_analysis
from credence.comparables import EstimatorConfig
from credence.conformal import ConformalConfig
from credence.schemas import BondSpec
from credence.stress import (
    ScenarioOutcome,
    ScenarioSpec,
    StressTestReport,
    default_preset_scenarios,
    run_stress_suite,
)
from credence.web import create_app
from credence.web.forms import default_form_values, parse_analysis_form
from credence.web.state import CredenceAppState, build_default_app_state


@pytest.fixture(scope="module")
def app_and_state():
    state = build_default_app_state()
    app = create_app(state=state)
    app.config["TESTING"] = True
    return app, state


class TestAppCreationAndState:
    def test_default_state_initialization_and_immutability(self) -> None:
        with patch(
            "credence.web.build_default_app_state",
            wraps=build_default_app_state,
        ) as mock_build:
            app = create_app()
            assert mock_build.call_count == 1

            state = app.config["CREDENCE_STATE"]
            assert isinstance(state, CredenceAppState)
            assert state.n_observations == 800
            assert state.n_issuers == 80
            assert state.data_seed == 42
            assert state.split_seed == 2026
            assert len(state.reference_pool) == 400
            assert len(state.calibration_set) == 200
            assert len(state.test_set) == 200
            assert state.calibrator.is_calibrated is True

            with pytest.raises(FrozenInstanceError):
                state.data_seed = 99  # type: ignore[misc]

            client = app.test_client()
            assert client.get("/").status_code == 200
            assert client.get("/calibration").status_code == 200
            assert client.get("/health").status_code == 200
            assert client.post("/", data=default_form_values()).status_code == 200
            # Startup state must never be rebuilt on requests.
            assert mock_build.call_count == 1

    def test_create_app_rejects_invalid_state_type(self) -> None:
        with pytest.raises(TypeError, match="CredenceAppState"):
            create_app(state="invalid")  # type: ignore[arg-type]


class TestRoutesAndValidation:
    def test_get_index_calibration_and_health(self, app_and_state) -> None:
        app, state = app_and_state
        client = app.test_client()

        resp_home = client.get("/")
        assert resp_home.status_code == 200
        html_home = resp_home.get_data(as_text=True)
        assert "Experimental Synthetic-Data Demonstration" in html_home
        assert "Risk-Free Dirty Price" in html_home
        assert "Stage 1" in html_home
        assert "Stage 2" in html_home
        assert "Stage 3" in html_home

        resp_cal = client.get("/calibration")
        assert resp_cal.status_code == 200
        html_cal = resp_cal.get_data(as_text=True)
        assert "Synthetic Validation Notice" in html_cal
        assert "Frozen Calibration &amp; Estimator Configuration" in html_cal
        assert "not</strong> constitute real-market validation" in html_cal

        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        payload = resp_health.get_json()
        assert payload == {
            "status": "ok",
            "is_calibrated": True,
            "reference_pool_size": len(state.reference_pool),
            "calibration_sample_size": state.calibrator.calibration_sample_size,
            "test_sample_size": state.evaluation_report.total_test_observations,
            "synthetic_data_only": True,
        }

    def test_valid_post_valuation_flows(self, app_and_state) -> None:
        app, _ = app_and_state
        client = app.test_client()

        payload = default_form_values()
        payload["compounding_convention"] = "nominal_periodic"
        payload["annual_coupon_rate"] = "0.0"  # explicit zero-coupon bond is valid
        resp = client.post("/", data=payload)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "Implied Point Dirty Price" in html
        assert "Top-K Sensitivity Diagnostic" in html
        assert "Selected Synthetic Comparables" in html
        assert "Target synthetic=False" in html

    def test_missing_required_coupon_rejected_without_coercion(self, app_and_state) -> None:
        app, _ = app_and_state
        client = app.test_client()

        for blank_val in ("", "   "):
            payload = default_form_values()
            payload["annual_coupon_rate"] = blank_val
            resp = client.post("/", data=payload)
            assert resp.status_code == 400
            html = resp.get_data(as_text=True)
            assert "Annual coupon rate is required" in html
            assert "Implied Point Dirty Price" not in html

    def test_invalid_dates_and_numeric_inputs_return_400(self, app_and_state) -> None:
        app, _ = app_and_state
        client = app.test_client()

        # Settlement on maturity
        bad_dates = default_form_values()
        bad_dates["settlement_date"] = bad_dates["maturity_date"]
        resp_dates = client.post("/", data=bad_dates)
        assert resp_dates.status_code == 400
        assert "strictly before maturity_date" in resp_dates.get_data(as_text=True)

        # Malformed calendar date
        bad_iso = default_form_values()
        bad_iso["issue_date"] = "2026-02-30"
        resp_iso = client.post("/", data=bad_iso)
        assert resp_iso.status_code == 400
        assert "YYYY-MM-DD" in resp_iso.get_data(as_text=True)

        # Negative face value, bad frequency, undefined risk-free rate, zero redemption
        bad_nums = default_form_values()
        bad_nums["face_value"] = "-100"
        bad_nums["coupon_frequency"] = "3"
        bad_nums["annual_risk_free_rate"] = "-1.5"
        bad_nums["redemption_value"] = "0"
        resp_nums = client.post("/", data=bad_nums)
        assert resp_nums.status_code == 400
        html_nums = resp_nums.get_data(as_text=True)
        assert "Validation Errors" in html_nums

    def test_optional_credit_metadata_mapped_to_none_explicitly(self, app_and_state) -> None:
        app, _ = app_and_state
        client = app.test_client()

        payload = default_form_values()
        payload["sector"] = ""
        payload["credit_rating"] = "A"
        payload["seniority"] = "senior_unsecured"
        payload["instrument_type"] = "fixed_rate_bullet"

        parsed, field_errors, form_errors = parse_analysis_form(payload)
        assert parsed is not None
        assert not field_errors
        assert not form_errors
        assert parsed.metadata.sector is None
        assert parsed.metadata.is_synthetic is False

        resp = client.post("/", data=payload)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "some_comparables_have_missing_features" in html
        assert "missing=sector" in html

    def test_abstention_renders_without_fabricated_credit_price(self, app_and_state) -> None:
        app, state = app_and_state
        client = app.test_client()

        payload = default_form_values()
        payload["instrument_type"] = "convertible_bond"
        resp = client.post("/", data=payload)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "Manual Review / Abstention (insufficient_comparables)" in html
        assert "Risk-Free Dirty Price" in html
        assert "Implied Credit Valuation Unavailable" in html
        assert "Implied Point Dirty Price" not in html

        # Calibration ID collision must return 400 cleanly under field_errors["instrument_id"].
        cal_id = next(iter(state.calibrator.calibration_instrument_ids))
        leak_payload = default_form_values()
        leak_payload["instrument_id"] = cal_id
        resp_leak = client.post("/", data=leak_payload)
        assert resp_leak.status_code == 400
        leak_html = resp_leak.get_data(as_text=True)
        assert "calibration set" in leak_html
        assert "<code>instrument_id</code>:" in leak_html

    def test_shared_state_not_mutated_and_ignores_tampered_config_fields(self, app_and_state) -> None:
        app, state = app_and_state
        client = app.test_client()

        before_ref_len = len(state.reference_pool)
        before_cal_size = state.calibrator.calibration_sample_size
        before_cfg = state.conformal_config

        baseline_resp = client.post("/", data=default_form_values())
        tampered = default_form_values()
        tampered["top_k"] = "20"
        tampered["min_similarity"] = "0.05"
        tampered["max_issuer_weight"] = "1.0"
        tampered_resp = client.post("/", data=tampered)

        assert baseline_resp.status_code == 200
        assert tampered_resp.status_code == 200
        # Tampered estimator fields must have zero effect on output.
        assert baseline_resp.get_data(as_text=True) == tampered_resp.get_data(as_text=True)

        after_state = app.config["CREDENCE_STATE"]
        assert after_state is state
        assert len(after_state.reference_pool) == before_ref_len
        assert after_state.calibrator.calibration_sample_size == before_cal_size
        assert after_state.conformal_config is before_cfg


class TestAuditHardeningAndIsolation:
    def test_max_issuer_weight_none_renders_cleanly_on_index_and_calibration(self) -> None:
        cfg = ConformalConfig(
            coverage_levels=(0.90, 0.95),
            min_calibration_size=30,
            estimator_config=EstimatorConfig(
                top_k=7,
                min_similarity=0.50,
                max_issuer_weight=None,
            ),
        )
        state = build_default_app_state(conformal_config=cfg)
        app = create_app(state=state)
        client = app.test_client()

        resp_home = client.get("/")
        assert resp_home.status_code == 200
        assert "No issuer cap" in resp_home.get_data(as_text=True)

        resp_cal = client.get("/calibration")
        assert resp_cal.status_code == 200
        assert "No issuer cap" in resp_cal.get_data(as_text=True)

        resp_post = client.post("/", data=default_form_values())
        assert resp_post.status_code == 200
        assert "No issuer cap" in resp_post.get_data(as_text=True)

    def test_positive_spread_rendered_price_ordering_and_conventions(self, app_and_state) -> None:
        app, state = app_and_state
        client = app.test_client()

        for convention in ("annual_effective", "nominal_periodic"):
            payload = default_form_values()
            payload["compounding_convention"] = convention
            resp = client.post("/", data=payload)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)

            rf_match = re.search(
                r"Risk-Free Dirty Price</div>\s*<div class=\"kpi-value\">([\d.]+)</div>",
                html,
            )
            pt_match = re.search(
                r"Implied Point Dirty Price</div>\s*<div class=\"kpi-value\">([\d.]+)</div>",
                html,
            )
            assert rf_match is not None and pt_match is not None
            rf_dirty = float(rf_match.group(1))
            pt_dirty = float(pt_match.group(1))
            # Positive comparable spread implies credit-adjusted price < risk-free baseline.
            assert pt_dirty < rf_dirty

            row_90 = re.search(
                r"<strong>90%</strong></td>\s*"
                r"<td>\[([\d.]+),\s*([\d.]+)\]</td>\s*"
                r"<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*"
                r"<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>",
                html,
            )
            row_95 = re.search(
                r"<strong>95%</strong></td>\s*"
                r"<td>\[([\d.]+),\s*([\d.]+)\]</td>\s*"
                r"<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*"
                r"<td>([\d.]+)</td>\s*<td>([\d.]+)</td>\s*<td>([\d.]+)</td>",
                html,
            )
            assert row_90 is not None and row_95 is not None

            d_low_90, d_pt_90, d_high_90 = float(row_90.group(3)), float(row_90.group(4)), float(row_90.group(5))
            c_low_90, c_pt_90, c_high_90 = float(row_90.group(6)), float(row_90.group(7)), float(row_90.group(8))
            d_low_95, d_high_95 = float(row_95.group(3)), float(row_95.group(5))

            assert d_low_90 < d_pt_90 < d_high_90
            assert c_low_90 < c_pt_90 < c_high_90
            assert d_pt_90 == pytest.approx(pt_dirty, abs=1e-4)
            assert d_low_95 <= d_low_90
            assert d_high_95 >= d_high_90

            # Confirm rendered values match direct bridge output identically.
            parsed, _, _ = parse_analysis_form(payload)
            assert parsed is not None
            direct = run_staged_bond_analysis(
                parsed.bond,
                parsed.metadata,
                annual_risk_free_rate=parsed.annual_risk_free_rate,
                reference_pool=state.reference_pool,
                calibrator=state.calibrator,
                conformal_config=state.conformal_config,
                compounding_convention=convention,
            )
            assert direct.implied_pricing is not None
            assert pt_dirty == pytest.approx(direct.implied_pricing.point_valuation.dirty_price, abs=1e-4)

    def test_invalid_compounding_and_extreme_finite_rates_return_400(self, app_and_state) -> None:
        app, _ = app_and_state
        client = app.test_client()

        bad_conv = default_form_values()
        bad_conv["compounding_convention"] = "continuous"
        resp_conv = client.post("/", data=bad_conv)
        assert resp_conv.status_code == 400
        assert "Compounding convention" in resp_conv.get_data(as_text=True)

        for convention in ("annual_effective", "nominal_periodic"):
            extreme_rf = default_form_values()
            extreme_rf["compounding_convention"] = convention
            extreme_rf["annual_risk_free_rate"] = "1e100"
            resp_rf = client.post("/", data=extreme_rf)
            assert resp_rf.status_code == 400
            assert "discount-factor overflow" in resp_rf.get_data(as_text=True)

        extreme_cpn = default_form_values()
        extreme_cpn["annual_coupon_rate"] = "1e100"
        assert client.post("/", data=extreme_cpn).status_code == 400

        extreme_face = default_form_values()
        extreme_face["face_value"] = "1e100"
        assert client.post("/", data=extreme_face).status_code == 400

        # Also verify route boundary handles OverflowError raised inside engine calls.
        with patch(
            "credence.web.routes.run_staged_bond_analysis",
            side_effect=OverflowError("Result too large"),
        ):
            resp_ovf = client.post("/", data=default_form_values())
            assert resp_ovf.status_code == 400
            assert "Result too large" in resp_ovf.get_data(as_text=True)

    def test_two_app_instances_are_isolated(self) -> None:
        state_a = build_default_app_state(
            n_observations=240,
            n_issuers=30,
            data_seed=42,
            split_seed=2026,
        )
        state_b = build_default_app_state(
            n_observations=320,
            n_issuers=40,
            data_seed=99,
            split_seed=777,
            conformal_config=ConformalConfig(
                coverage_levels=(0.90, 0.95),
                min_calibration_size=30,
                estimator_config=EstimatorConfig(top_k=5, min_similarity=0.50, max_issuer_weight=None),
            ),
        )
        app_a = create_app(state=state_a)
        app_b = create_app(state=state_b)
        client_a = app_a.test_client()
        client_b = app_b.test_client()

        health_a = client_a.get("/health").get_json()
        health_b = client_b.get("/health").get_json()
        assert health_a["reference_pool_size"] == 120
        assert health_b["reference_pool_size"] == 160
        assert health_a["calibration_sample_size"] != health_b["calibration_sample_size"]

        cal_a = client_a.get("/calibration").get_data(as_text=True)
        cal_b = client_b.get("/calibration").get_data(as_text=True)
        assert "data_seed=42" in cal_a and "data_seed=99" not in cal_a
        assert "data_seed=99" in cal_b and "data_seed=42" not in cal_b
        assert "No issuer cap" in cal_b and "No issuer cap" not in cal_a

    def test_get_index_handles_custom_state_collision_without_500(self, app_and_state) -> None:
        _, base_state = app_and_state
        colliding_calibrator = replace(
            base_state.calibrator,
            calibration_instrument_ids=base_state.calibrator.calibration_instrument_ids
            | frozenset({"USER_TARGET_001"}),
        )
        colliding_state = replace(base_state, calibrator=colliding_calibrator)
        app = create_app(state=colliding_state)
        client = app.test_client()

        resp = client.get("/")
        assert resp.status_code == 400
        html = resp.get_data(as_text=True)
        assert "calibration set" in html
        assert "<code>instrument_id</code>:" in html


class TestPhase5StressWebIntegration:
    def test_get_and_post_render_stress_results_and_keep_state_immutable(
        self, app_and_state
    ) -> None:
        app, state = app_and_state
        client = app.test_client()

        before_ref_len = len(state.reference_pool)
        before_cal_size = state.calibrator.calibration_sample_size
        before_cfg = state.conformal_config
        before_report = state.evaluation_report

        for method in ("get", "post"):
            resp = (
                client.get("/")
                if method == "get"
                else client.post("/", data=default_form_values())
            )
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            assert "Phase 5: Stress Testing &amp; Scenario Analysis" in html
            assert "uncalibrated deterministic sensitivity bands" in html
            assert "do not provide new conformal coverage guarantees" in html
            assert "Severe Combined Stress (+200 RF / +300 Spread)" in html
            assert "Flight to Quality (-50 RF / +150 Spread)" in html
            assert "10 / 10 valid" in html
            assert "Shifted Spread &amp; Stressed Price Bands" in html

        assert app.config["CREDENCE_STATE"] is state
        assert len(state.reference_pool) == before_ref_len
        assert state.calibrator.calibration_sample_size == before_cal_size
        assert state.conformal_config is before_cfg
        assert state.evaluation_report is before_report

    def test_both_compounding_conventions_match_direct_stress_suite_and_format_percentages(
        self, app_and_state
    ) -> None:
        app, state = app_and_state
        client = app.test_client()

        for convention in ("annual_effective", "nominal_periodic"):
            payload = default_form_values()
            payload["compounding_convention"] = convention
            resp = client.post("/", data=payload)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)

            assert f"· {convention}" in html

            parsed, _, _ = parse_analysis_form(payload)
            assert parsed is not None
            direct_analysis = run_staged_bond_analysis(
                parsed.bond,
                parsed.metadata,
                annual_risk_free_rate=parsed.annual_risk_free_rate,
                reference_pool=state.reference_pool,
                calibrator=state.calibrator,
                conformal_config=state.conformal_config,
                compounding_convention=convention,
            )
            direct_stress = run_stress_suite(
                direct_analysis,
                scenarios=default_preset_scenarios(),
                annual_risk_free_rate=parsed.annual_risk_free_rate,
                compounding_convention=convention,
            )
            # Pick Severe Combined Stress outcome and verify exact rendered prices and pct formatting.
            severe = direct_stress.outcomes[-1]
            assert severe.shocked_risk_free_baseline is not None
            assert severe.shocked_credit_valuation is not None
            assert severe.risk_free_dirty_price_pct_change is not None
            assert severe.credit_dirty_price_pct_change is not None

            assert f"{severe.shocked_risk_free_baseline.dirty_price:.4f}" in html
            assert f"{severe.shocked_credit_valuation.dirty_price:.4f}" in html
            rf_pct_str = f"{severe.risk_free_dirty_price_pct_change * 100:+.2f}%"
            cr_pct_str = f"{severe.credit_dirty_price_pct_change * 100:+.2f}%"
            assert rf_pct_str in html
            assert cr_pct_str in html

    def test_exact_pct_change_ratio_formatting(self, app_and_state) -> None:
        app, state = app_and_state
        client = app.test_client()

        parsed, _, _ = parse_analysis_form(default_form_values())
        assert parsed is not None
        direct_analysis = run_staged_bond_analysis(
            parsed.bond,
            parsed.metadata,
            annual_risk_free_rate=parsed.annual_risk_free_rate,
            reference_pool=state.reference_pool,
            calibrator=state.calibrator,
            conformal_config=state.conformal_config,
            compounding_convention=parsed.compounding_convention,
        )
        synthetic_report = StressTestReport(
            target_instrument_id="USER_TARGET_001",
            compounding_convention="annual_effective",
            base_risk_free_rate=0.055,
            base_risk_free_dirty_price=100.0,
            base_risk_free_clean_price=100.0,
            base_point_spread_bps=100.0,
            base_credit_dirty_price=95.0,
            base_credit_clean_price=95.0,
            base_abstained=False,
            base_abstention_reason=None,
            outcomes=(
                ScenarioOutcome(
                    scenario=ScenarioSpec(
                        name="Synthetic Pct Formatting Check",
                        rate_shock_bps=-100.0,
                        spread_shock_bps=0.0,
                        description="Checks 0.05 -> +5.00% formatting.",
                    ),
                    is_valid=True,
                    status="evaluated",
                    compounding_convention="annual_effective",
                    base_risk_free_rate=0.055,
                    shocked_risk_free_rate=0.045,
                    shocked_risk_free_discount_rate=0.045,
                    shocked_risk_free_baseline=direct_analysis.risk_free_baseline,
                    risk_free_dirty_price_change=5.0,
                    risk_free_dirty_price_pct_change=0.05,
                    risk_free_clean_price_change=-2.5,
                    risk_free_clean_price_pct_change=-0.025,
                    base_point_spread_bps=100.0,
                    shocked_point_spread_bps=100.0,
                    shocked_all_in_discount_rate=0.055,
                    shocked_credit_valuation=direct_analysis.risk_free_baseline,
                    credit_dirty_price_change=0.0,
                    credit_dirty_price_pct_change=0.0,
                    credit_clean_price_change=1.25,
                    credit_clean_price_pct_change=0.0125,
                    shifted_spread_bands={},
                    stressed_price_bands={},
                ),
            ),
            valid_scenario_count=1,
            invalid_scenario_count=0,
        )

        with patch("credence.web.routes.run_stress_suite", return_value=synthetic_report):
            resp = client.get("/")
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            assert "+5.00%" in html
            assert "-2.50%" in html
            assert "0.00%" in html
            assert "+1.25%" in html

    def test_abstained_analysis_renders_risk_free_stress_only_without_credit_prices(
        self, app_and_state
    ) -> None:
        app, _ = app_and_state
        client = app.test_client()

        payload = default_form_values()
        payload["instrument_type"] = "convertible_bond"
        resp = client.post("/", data=payload)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)

        assert "Phase 5: Stress Testing &amp; Scenario Analysis" in html
        assert "Base Analysis Abstained (Risk-Free Stress Results Only)" in html
        assert "Valid (Abstained)" in html
        assert "base_analysis_abstained_credit_outputs_omitted" in html
        assert "Implied Point Dirty Price" not in html
        assert "Shocked Credit Price (Dirty / Clean)" not in html
        assert "Shifted Spread &amp; Stressed Price Bands" not in html

    def test_invalid_stress_scenario_isolated_from_valid_scenarios(
        self, app_and_state
    ) -> None:
        app, _ = app_and_state
        client = app.test_client()

        # -0.99 benchmark rate: Rate Rally (-100 bps -> -1.00) violates > -1.0 domain,
        # while Baseline (0 bps) and Rate Hike (+100 bps) remain valid.
        payload = default_form_values()
        payload["annual_risk_free_rate"] = "-0.99"
        resp = client.post("/", data=payload)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)

        assert "Phase 5: Stress Testing &amp; Scenario Analysis" in html
        assert "9 / 10 valid" in html
        assert "1 domain errors isolated" in html
        assert "Invalid (invalid_domain)" in html
        assert "Valid (evaluated)" in html
        assert "Risk-free baseline domain error" in html

    def test_stress_suite_failure_does_not_fail_valuation_with_500(
        self, app_and_state
    ) -> None:
        app, _ = app_and_state
        client = app.test_client()

        with patch(
            "credence.web.routes.run_stress_suite",
            side_effect=RuntimeError("synthetic stress failure"),
        ):
            for method in ("get", "post"):
                resp = (
                    client.get("/")
                    if method == "get"
                    else client.post("/", data=default_form_values())
                )
                assert resp.status_code == 200
                html = resp.get_data(as_text=True)
                assert "Risk-Free Dirty Price" in html
                assert "Implied Point Dirty Price" in html
                assert "Phase 5: Stress Testing &amp; Scenario Analysis" in html
                assert "Stress Suite Unavailable" in html
                assert "synthetic stress failure" in html
