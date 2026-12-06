"""Flask routes for Credence local valuation and conformal uncertainty UI."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from credence.bridge import SUPPORTED_COMPOUNDING_CONVENTIONS, run_staged_bond_analysis
from credence.schemas import (
    CREDIT_RATING_RANKS,
    SUPPORTED_COUPON_FREQUENCIES,
    SUPPORTED_INSTRUMENT_TYPES,
    SUPPORTED_SENIORITIES,
)
from credence.stress import (
    StressTestReport,
    default_preset_scenarios,
    run_stress_suite,
)
from credence.synthetic_data import SYNTHETIC_SECTORS
from credence.web.forms import ParsedAnalysisRequest, default_form_values, parse_analysis_form
from credence.web.state import CredenceAppState

web_bp = Blueprint("credence_web", __name__)


def _get_state() -> CredenceAppState:
    return current_app.config["CREDENCE_STATE"]


def _form_options() -> dict[str, object]:
    return {
        "coupon_frequencies": SUPPORTED_COUPON_FREQUENCIES,
        "compounding_conventions": SUPPORTED_COMPOUNDING_CONVENTIONS,
        "sectors": SYNTHETIC_SECTORS,
        "credit_ratings": tuple(CREDIT_RATING_RANKS.keys()),
        "seniorities": SUPPORTED_SENIORITIES,
        "instrument_types": SUPPORTED_INSTRUMENT_TYPES,
    }


def _evaluate_stress_suite_safely(
    analysis,
    parsed: ParsedAnalysisRequest,
) -> tuple[StressTestReport | None, str | None]:
    """Run deterministic Phase 5 stress scenarios without masking Stage 0-3 valuation."""
    try:
        report = run_stress_suite(
            analysis,
            scenarios=default_preset_scenarios(),
            annual_risk_free_rate=parsed.annual_risk_free_rate,
            compounding_convention=parsed.compounding_convention,
        )
    except Exception as exc:  # noqa: BLE001 - secondary stress failure must not fail valid valuation
        return None, str(exc)
    return report, None


def _render_index_with_submission(
    state: CredenceAppState,
    options: dict[str, object],
    form_values: dict[str, str],
    raw_form_data,
):
    parsed, field_errors, form_errors = parse_analysis_form(raw_form_data)
    if parsed is None:
        return (
            render_template(
                "index.html",
                state=state,
                options=options,
                form_values=form_values,
                field_errors=field_errors,
                form_errors=form_errors,
                analysis=None,
                stress_report=None,
                stress_error=None,
            ),
            400,
        )

    try:
        analysis = run_staged_bond_analysis(
            parsed.bond,
            parsed.metadata,
            annual_risk_free_rate=parsed.annual_risk_free_rate,
            reference_pool=state.reference_pool,
            calibrator=state.calibrator,
            conformal_config=state.conformal_config,
            compounding_convention=parsed.compounding_convention,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        msg = str(exc)
        if "calibration set" in msg or "instrument_id" in msg:
            field_errors["instrument_id"] = msg
        else:
            form_errors.append(msg)
        return (
            render_template(
                "index.html",
                state=state,
                options=options,
                form_values=form_values,
                field_errors=field_errors,
                form_errors=form_errors,
                analysis=None,
                stress_report=None,
                stress_error=None,
            ),
            400,
        )

    stress_report, stress_error = _evaluate_stress_suite_safely(analysis, parsed)
    return render_template(
        "index.html",
        state=state,
        options=options,
        form_values=form_values,
        field_errors={},
        form_errors=[],
        analysis=analysis,
        stress_report=stress_report,
        stress_error=stress_error,
    )


@web_bp.route("/", methods=["GET", "POST"])
def index():
    """Render the bond valuation & comparable uncertainty workbench."""
    state = _get_state()
    options = _form_options()

    if request.method == "GET":
        form_values = default_form_values()
        return _render_index_with_submission(state, options, form_values, form_values)

    form_values = {key: request.form.get(key, "") for key in default_form_values()}
    return _render_index_with_submission(state, options, form_values, request.form)


@web_bp.route("/calibration", methods=["GET"])
def calibration():
    """Display the startup-initialized synthetic conformal calibration diagnostics."""
    state = _get_state()
    return render_template("calibration.html", state=state)


@web_bp.route("/health", methods=["GET"])
def health():
    """Return lightweight JSON status for local health checks."""
    state = _get_state()
    return jsonify(
        {
            "status": "ok",
            "is_calibrated": state.calibrator.is_calibrated,
            "reference_pool_size": len(state.reference_pool),
            "calibration_sample_size": state.calibrator.calibration_sample_size,
            "test_sample_size": state.evaluation_report.total_test_observations,
            "synthetic_data_only": True,
        }
    )
