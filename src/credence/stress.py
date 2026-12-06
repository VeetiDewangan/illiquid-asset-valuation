"""Standalone deterministic stress-testing and scenario analysis for Credence.

Statistical & Financial Integrity
---------------------------------
- **Deterministic Sensitivity Only**: Scenarios apply user-defined or preset
  parallel shifts to the illustrative benchmark risk-free rate and/or credit
  spread. This module does **not** rerun conformal calibration and does **not**
  claim statistical coverage under hypothetical market shocks (`is_illustrative=True`,
  `is_calibrated_under_shock=False`).
- **Reuse of Phase 1 & Phase 4 Formulas**: Every rate conversion and bond
  repricing delegates directly to `spread_to_annual_effective_rate()` and
  `value_bond()` without duplicating discounting, accrued-interest, or
  compounding logic.
- **No Silent Spread Flooring**: Negative post-shock spreads are preserved and
  flagged with explicit warnings rather than silently clamped to zero.
- **Scenario Isolation**: Domain errors (`ValueError`, `TypeError`,
  `OverflowError`) are captured per scenario so one invalid shock never prevents
  other valid scenarios from running.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import MappingProxyType
from typing import Mapping, Sequence

from credence.bridge import (
    SUPPORTED_COMPOUNDING_CONVENTIONS,
    BridgedAnalysisResult,
    spread_to_annual_effective_rate,
)
from credence.valuation import value_bond
from credence.schemas import ValuationResult

MAX_RATE_SHOCK_BPS: float = 2_500.0
MAX_SPREAD_SHOCK_BPS: float = 5_000.0
# Allows IEEE-754 round-trip precision when converting nominal-periodic rates to
# annual-effective rates while rejecting genuine baseline rate mismatches.
RISK_FREE_BASELINE_TOLERANCE: float = 1e-12


def _validate_finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


def _pct_change(delta: float, base_value: float) -> float | None:
    if abs(base_value) <= 1e-12:
        return None
    return delta / base_value


@dataclass(frozen=True)
class ScenarioSpec:
    """Immutable specification of a deterministic rate and/or credit-spread shock."""

    name: str
    rate_shock_bps: float = 0.0
    spread_shock_bps: float = 0.0
    description: str = ""
    is_illustrative: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ScenarioSpec.name must be a non-empty string.")
        if not isinstance(self.description, str):
            raise TypeError(
                f"ScenarioSpec.description must be a str, got {type(self.description).__name__}."
            )
        if not isinstance(self.is_illustrative, bool):
            raise TypeError(
                f"ScenarioSpec.is_illustrative must be a bool, got {type(self.is_illustrative).__name__}."
            )
        if not self.is_illustrative:
            raise ValueError(
                "Stress scenarios are illustrative sensitivity runs; is_illustrative must be True."
            )

        r_shock = _validate_finite_real(self.rate_shock_bps, "rate_shock_bps")
        s_shock = _validate_finite_real(self.spread_shock_bps, "spread_shock_bps")

        if abs(r_shock) > MAX_RATE_SHOCK_BPS:
            raise ValueError(
                f"rate_shock_bps magnitude must be <= {MAX_RATE_SHOCK_BPS:,.0f} bps "
                f"(MAX_RATE_SHOCK_BPS), got {r_shock}."
            )
        if abs(s_shock) > MAX_SPREAD_SHOCK_BPS:
            raise ValueError(
                f"spread_shock_bps magnitude must be <= {MAX_SPREAD_SHOCK_BPS:,.0f} bps "
                f"(MAX_SPREAD_SHOCK_BPS), got {s_shock}."
            )

        object.__setattr__(self, "rate_shock_bps", r_shock)
        object.__setattr__(self, "spread_shock_bps", s_shock)


def default_preset_scenarios() -> tuple[ScenarioSpec, ...]:
    """Return a deterministic set of baseline, rate-only, spread-only, and combined shocks."""
    return (
        ScenarioSpec(
            name="Baseline (0 / 0 bps)",
            rate_shock_bps=0.0,
            spread_shock_bps=0.0,
            description="Unstressed baseline verification (zero rate and spread shocks).",
        ),
        ScenarioSpec(
            name="Rate Rally (-100 bps)",
            rate_shock_bps=-100.0,
            spread_shock_bps=0.0,
            description="Parallel -100 bps risk-free rate rally with unchanged credit spread.",
        ),
        ScenarioSpec(
            name="Rate Hike (+100 bps)",
            rate_shock_bps=100.0,
            spread_shock_bps=0.0,
            description="Parallel +100 bps risk-free rate hike with unchanged credit spread.",
        ),
        ScenarioSpec(
            name="Rate Shock (+200 bps)",
            rate_shock_bps=200.0,
            spread_shock_bps=0.0,
            description="Severe +200 bps risk-free rate shock with unchanged credit spread.",
        ),
        ScenarioSpec(
            name="Spread Tightening (-50 bps)",
            rate_shock_bps=0.0,
            spread_shock_bps=-50.0,
            description="Credit spread compression of -50 bps with unchanged risk-free rate.",
        ),
        ScenarioSpec(
            name="Spread Widening (+100 bps)",
            rate_shock_bps=0.0,
            spread_shock_bps=100.0,
            description="Credit spread widening of +100 bps with unchanged risk-free rate.",
        ),
        ScenarioSpec(
            name="Spread Stress (+250 bps)",
            rate_shock_bps=0.0,
            spread_shock_bps=250.0,
            description="Severe +250 bps credit spread widening with unchanged risk-free rate.",
        ),
        ScenarioSpec(
            name="Flight to Quality (-50 RF / +150 Spread)",
            rate_shock_bps=-50.0,
            spread_shock_bps=150.0,
            description="Risk-off flight to quality combining lower risk-free rates and wider spreads.",
        ),
        ScenarioSpec(
            name="Stagflation (+100 RF / +200 Spread)",
            rate_shock_bps=100.0,
            spread_shock_bps=200.0,
            description="Combined +100 bps rate rise and +200 bps credit spread widening.",
        ),
        ScenarioSpec(
            name="Severe Combined Stress (+200 RF / +300 Spread)",
            rate_shock_bps=200.0,
            spread_shock_bps=300.0,
            description="Severe combined +200 bps rate shock and +300 bps credit spread shock.",
        ),
    )


@dataclass(frozen=True)
class ShiftedSpreadBand:
    """Uncalibrated deterministic spread band shifted by a hypothetical spread shock."""

    coverage_level: float
    base_lower_bps: float
    base_upper_bps: float
    shocked_lower_bps: float
    shocked_upper_bps: float
    has_negative_spread: bool
    band_label: str = "uncalibrated_deterministic_sensitivity_band"
    is_calibrated_under_shock: bool = False


@dataclass(frozen=True)
class StressedPriceBand:
    """Implied bond price bounds under an uncalibrated deterministic shifted spread band."""

    coverage_level: float
    shocked_spread_lower_bps: float
    shocked_spread_upper_bps: float
    discount_rate_at_lower_spread: float
    discount_rate_at_upper_spread: float
    dirty_price_lower: float
    dirty_price_point: float
    dirty_price_upper: float
    clean_price_lower: float
    clean_price_point: float
    clean_price_upper: float
    valuation_at_lower_spread: ValuationResult
    valuation_at_upper_spread: ValuationResult
    band_label: str = "uncalibrated_deterministic_sensitivity_band"
    is_calibrated_under_shock: bool = False


@dataclass(frozen=True)
class ScenarioOutcome:
    """Immutable result of evaluating one deterministic stress scenario."""

    scenario: ScenarioSpec
    is_valid: bool
    status: str
    compounding_convention: str
    base_risk_free_rate: float
    shocked_risk_free_rate: float
    shocked_risk_free_discount_rate: float | None
    shocked_risk_free_baseline: ValuationResult | None
    risk_free_dirty_price_change: float | None
    risk_free_dirty_price_pct_change: float | None
    risk_free_clean_price_change: float | None
    risk_free_clean_price_pct_change: float | None
    base_point_spread_bps: float | None
    shocked_point_spread_bps: float | None
    shocked_all_in_discount_rate: float | None
    shocked_credit_valuation: ValuationResult | None
    credit_dirty_price_change: float | None
    credit_dirty_price_pct_change: float | None
    credit_clean_price_change: float | None
    credit_clean_price_pct_change: float | None
    shifted_spread_bands: Mapping[float, ShiftedSpreadBand]
    stressed_price_bands: Mapping[float, StressedPriceBand]
    is_illustrative: bool = True
    is_calibrated_under_shock: bool = False
    abstention_reason: str | None = None
    error_reason: str | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.shifted_spread_bands, MappingProxyType):
            object.__setattr__(
                self,
                "shifted_spread_bands",
                MappingProxyType(dict(sorted(self.shifted_spread_bands.items()))),
            )
        if not isinstance(self.stressed_price_bands, MappingProxyType):
            object.__setattr__(
                self,
                "stressed_price_bands",
                MappingProxyType(dict(sorted(self.stressed_price_bands.items()))),
            )


@dataclass(frozen=True)
class StressTestReport:
    """Complete deterministic stress-test report across a suite of scenarios."""

    target_instrument_id: str
    compounding_convention: str
    base_risk_free_rate: float
    base_risk_free_dirty_price: float
    base_risk_free_clean_price: float
    base_point_spread_bps: float | None
    base_credit_dirty_price: float | None
    base_credit_clean_price: float | None
    base_abstained: bool
    base_abstention_reason: str | None
    outcomes: tuple[ScenarioOutcome, ...]
    valid_scenario_count: int
    invalid_scenario_count: int
    is_illustrative: bool = True
    is_calibrated_under_shock: bool = False
    methodology_disclaimer: str = (
        "Deterministic sensitivity analysis under hypothetical parallel rate and "
        "spread shocks. Shifted bands are uncalibrated sensitivity bounds without "
        "conformal coverage guarantees, and results are illustrative rather than "
        "forecasts or live market quotes."
    )


def _resolve_risk_free_assumptions(
    analysis: BridgedAnalysisResult,
    annual_risk_free_rate: float | None,
    compounding_convention: str | None,
) -> tuple[float, str]:
    if analysis.implied_pricing is not None:
        ip = analysis.implied_pricing
        resolved_conv = (
            compounding_convention
            if compounding_convention is not None
            else ip.compounding_convention
        )
        resolved_rf = (
            _validate_finite_real(annual_risk_free_rate, "annual_risk_free_rate")
            if annual_risk_free_rate is not None
            else ip.annual_risk_free_rate
        )
        if resolved_conv != ip.compounding_convention:
            raise ValueError(
                f"compounding_convention ({resolved_conv!r}) does not match "
                f"analysis.implied_pricing.compounding_convention ({ip.compounding_convention!r})."
            )
        if not math.isclose(
            resolved_rf,
            ip.annual_risk_free_rate,
            rel_tol=0.0,
            abs_tol=RISK_FREE_BASELINE_TOLERANCE,
        ):
            raise ValueError(
                f"annual_risk_free_rate ({resolved_rf}) does not match "
                f"analysis.implied_pricing.annual_risk_free_rate ({ip.annual_risk_free_rate})."
            )
        return resolved_rf, resolved_conv

    # Base analysis abstained (implied_pricing is None): compounding_convention
    # cannot be inferred from the analysis and must be supplied explicitly.
    if compounding_convention is None:
        raise ValueError(
            "compounding_convention must be explicitly provided when "
            "analysis.implied_pricing is None (base analysis abstained)."
        )
    if (
        not isinstance(compounding_convention, str)
        or compounding_convention not in SUPPORTED_COMPOUNDING_CONVENTIONS
    ):
        raise ValueError(
            f"Unsupported compounding_convention {compounding_convention!r}. "
            f"Supported: {SUPPORTED_COMPOUNDING_CONVENTIONS}."
        )
    resolved_conv = compounding_convention
    baseline_eff = analysis.risk_free_baseline.bond.annual_discount_rate

    if annual_risk_free_rate is not None:
        resolved_rf = _validate_finite_real(annual_risk_free_rate, "annual_risk_free_rate")
        if resolved_conv == "annual_effective":
            implied_eff = resolved_rf
        else:
            implied_eff = spread_to_annual_effective_rate(
                resolved_rf,
                0.0,
                coupon_frequency=analysis.bond.coupon_frequency,
                compounding_convention="nominal_periodic",
            )
        if not math.isclose(
            implied_eff,
            baseline_eff,
            rel_tol=0.0,
            abs_tol=RISK_FREE_BASELINE_TOLERANCE,
        ):
            raise ValueError(
                f"Supplied annual_risk_free_rate ({resolved_rf}) under "
                f"compounding_convention={resolved_conv!r} corresponds to annual-effective "
                f"rate {implied_eff}, which does not match "
                f"analysis.risk_free_baseline.bond.annual_discount_rate ({baseline_eff}) "
                f"within tolerance {RISK_FREE_BASELINE_TOLERANCE}."
            )
        return resolved_rf, resolved_conv

    if resolved_conv == "annual_effective":
        return baseline_eff, resolved_conv
    freq = analysis.bond.coupon_frequency
    return freq * ((1.0 + baseline_eff) ** (1.0 / freq) - 1.0), resolved_conv


def _invalid_outcome(
    scenario: ScenarioSpec,
    *,
    compounding_convention: str,
    base_risk_free_rate: float,
    shocked_risk_free_rate: float,
    base_point_spread_bps: float | None,
    abstention_reason: str | None,
    error_reason: str,
    shocked_rf_rate: float | None = None,
    shocked_rf_val: ValuationResult | None = None,
    rf_dirty_delta: float | None = None,
    rf_dirty_pct: float | None = None,
    rf_clean_delta: float | None = None,
    rf_clean_pct: float | None = None,
    warnings: tuple[str, ...] = (),
) -> ScenarioOutcome:
    return ScenarioOutcome(
        scenario=scenario,
        is_valid=False,
        status="invalid_domain",
        compounding_convention=compounding_convention,
        base_risk_free_rate=base_risk_free_rate,
        shocked_risk_free_rate=shocked_risk_free_rate,
        shocked_risk_free_discount_rate=shocked_rf_rate,
        shocked_risk_free_baseline=shocked_rf_val,
        risk_free_dirty_price_change=rf_dirty_delta,
        risk_free_dirty_price_pct_change=rf_dirty_pct,
        risk_free_clean_price_change=rf_clean_delta,
        risk_free_clean_price_pct_change=rf_clean_pct,
        base_point_spread_bps=base_point_spread_bps,
        shocked_point_spread_bps=None,
        shocked_all_in_discount_rate=None,
        shocked_credit_valuation=None,
        credit_dirty_price_change=None,
        credit_dirty_price_pct_change=None,
        credit_clean_price_change=None,
        credit_clean_price_pct_change=None,
        shifted_spread_bands=MappingProxyType({}),
        stressed_price_bands=MappingProxyType({}),
        is_illustrative=True,
        is_calibrated_under_shock=False,
        abstention_reason=abstention_reason,
        error_reason=error_reason,
        warnings=warnings,
    )


def evaluate_scenario(
    analysis: BridgedAnalysisResult,
    scenario: ScenarioSpec,
    *,
    annual_risk_free_rate: float | None = None,
    compounding_convention: str | None = None,
) -> ScenarioOutcome:
    """Evaluate a single deterministic stress scenario against `analysis`."""
    if not isinstance(analysis, BridgedAnalysisResult):
        raise TypeError(
            f"analysis must be a BridgedAnalysisResult, got {type(analysis).__name__}."
        )
    if not isinstance(scenario, ScenarioSpec):
        raise TypeError(
            f"scenario must be a ScenarioSpec, got {type(scenario).__name__}."
        )

    base_rf, conv = _resolve_risk_free_assumptions(
        analysis, annual_risk_free_rate, compounding_convention
    )
    shocked_rf = base_rf + scenario.rate_shock_bps / 10_000.0

    base_rf_dirty = analysis.risk_free_baseline.dirty_price
    base_rf_clean = analysis.risk_free_baseline.clean_price
    base_abstained = (
        not analysis.conformal_prediction.is_predicted
        or analysis.implied_pricing is None
    )
    base_abstention_reason = analysis.conformal_prediction.abstention_reason
    base_point_spread = (
        analysis.implied_pricing.point_spread_bps
        if analysis.implied_pricing is not None
        else None
    )

    warnings: list[str] = []

    # 1. Reprice the shocked risk-free baseline (distinct from credit valuation).
    try:
        shocked_rf_discount = spread_to_annual_effective_rate(
            shocked_rf,
            0.0,
            coupon_frequency=analysis.bond.coupon_frequency,
            compounding_convention=conv,
        )
        shocked_rf_val = value_bond(
            replace(analysis.bond, annual_discount_rate=shocked_rf_discount)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid_outcome(
            scenario,
            compounding_convention=conv,
            base_risk_free_rate=base_rf,
            shocked_risk_free_rate=shocked_rf,
            base_point_spread_bps=base_point_spread,
            abstention_reason=base_abstention_reason,
            error_reason=f"Risk-free baseline domain error: {exc}",
        )

    rf_dirty_delta = shocked_rf_val.dirty_price - base_rf_dirty
    rf_dirty_pct = _pct_change(rf_dirty_delta, base_rf_dirty)
    rf_clean_delta = shocked_rf_val.clean_price - base_rf_clean
    rf_clean_pct = _pct_change(rf_clean_delta, base_rf_clean)

    # 2. If the base analysis abstained, preserve abstention without fabricating credit prices.
    if base_abstained:
        return ScenarioOutcome(
            scenario=scenario,
            is_valid=True,
            status="abstained_baseline",
            compounding_convention=conv,
            base_risk_free_rate=base_rf,
            shocked_risk_free_rate=shocked_rf,
            shocked_risk_free_discount_rate=shocked_rf_discount,
            shocked_risk_free_baseline=shocked_rf_val,
            risk_free_dirty_price_change=rf_dirty_delta,
            risk_free_dirty_price_pct_change=rf_dirty_pct,
            risk_free_clean_price_change=rf_clean_delta,
            risk_free_clean_price_pct_change=rf_clean_pct,
            base_point_spread_bps=None,
            shocked_point_spread_bps=None,
            shocked_all_in_discount_rate=None,
            shocked_credit_valuation=None,
            credit_dirty_price_change=None,
            credit_dirty_price_pct_change=None,
            credit_clean_price_change=None,
            credit_clean_price_pct_change=None,
            shifted_spread_bands=MappingProxyType({}),
            stressed_price_bands=MappingProxyType({}),
            is_illustrative=True,
            is_calibrated_under_shock=False,
            abstention_reason=base_abstention_reason or analysis.conformal_prediction.status,
            error_reason=None,
            warnings=("base_analysis_abstained_credit_outputs_omitted",),
        )

    ip = analysis.implied_pricing
    if ip is None or base_point_spread is None:
        # Defensive guard matching base_abstained above.
        return _invalid_outcome(
            scenario,
            compounding_convention=conv,
            base_risk_free_rate=base_rf,
            shocked_risk_free_rate=shocked_rf,
            base_point_spread_bps=None,
            abstention_reason=base_abstention_reason,
            error_reason="Missing base implied pricing.",
        )

    # 3. Apply credit spread shock without silent zero-flooring.
    shocked_point_spread = base_point_spread + scenario.spread_shock_bps
    if shocked_point_spread < 0.0:
        warnings.append(
            f"negative_shocked_point_spread:{shocked_point_spread:.2f}bps"
        )

    try:
        shocked_all_in_rate = spread_to_annual_effective_rate(
            shocked_rf,
            shocked_point_spread,
            coupon_frequency=analysis.bond.coupon_frequency,
            compounding_convention=conv,
        )
        shocked_credit_val = value_bond(
            replace(analysis.bond, annual_discount_rate=shocked_all_in_rate)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid_outcome(
            scenario,
            compounding_convention=conv,
            base_risk_free_rate=base_rf,
            shocked_risk_free_rate=shocked_rf,
            base_point_spread_bps=base_point_spread,
            abstention_reason=None,
            error_reason=f"Credit valuation domain error: {exc}",
            shocked_rf_rate=shocked_rf_discount,
            shocked_rf_val=shocked_rf_val,
            rf_dirty_delta=rf_dirty_delta,
            rf_dirty_pct=rf_dirty_pct,
            rf_clean_delta=rf_clean_delta,
            rf_clean_pct=rf_clean_pct,
            warnings=tuple(warnings),
        )

    base_credit_dirty = ip.point_valuation.dirty_price
    base_credit_clean = ip.point_valuation.clean_price
    credit_dirty_delta = shocked_credit_val.dirty_price - base_credit_dirty
    credit_dirty_pct = _pct_change(credit_dirty_delta, base_credit_dirty)
    credit_clean_delta = shocked_credit_val.clean_price - base_credit_clean
    credit_clean_pct = _pct_change(credit_clean_delta, base_credit_clean)

    # 4. Shift conformal spread intervals as uncalibrated sensitivity bands & invert to prices.
    shifted_bands: dict[float, ShiftedSpreadBand] = {}
    stressed_price_bands: dict[float, StressedPriceBand] = {}

    for lvl, base_iv in sorted(analysis.conformal_prediction.intervals.items()):
        s_low = base_iv.lower_bps + scenario.spread_shock_bps
        s_high = base_iv.upper_bps + scenario.spread_shock_bps
        has_neg = s_low < 0.0 or s_high < 0.0
        if s_low < 0.0:
            warnings.append(
                f"negative_shocked_band_lower:{lvl:.0%}:{s_low:.2f}bps"
            )
        if s_high < 0.0:
            warnings.append(
                f"negative_shocked_band_upper:{lvl:.0%}:{s_high:.2f}bps"
            )

        try:
            r_low_s = spread_to_annual_effective_rate(
                shocked_rf,
                s_low,
                coupon_frequency=analysis.bond.coupon_frequency,
                compounding_convention=conv,
            )
            r_high_s = spread_to_annual_effective_rate(
                shocked_rf,
                s_high,
                coupon_frequency=analysis.bond.coupon_frequency,
                compounding_convention=conv,
            )
            val_low_s = value_bond(
                replace(analysis.bond, annual_discount_rate=r_low_s)
            )
            val_high_s = value_bond(
                replace(analysis.bond, annual_discount_rate=r_high_s)
            )
        except (TypeError, ValueError, OverflowError) as exc:
            return _invalid_outcome(
                scenario,
                compounding_convention=conv,
                base_risk_free_rate=base_rf,
                shocked_risk_free_rate=shocked_rf,
                base_point_spread_bps=base_point_spread,
                abstention_reason=None,
                error_reason=f"Interval endpoint domain error ({lvl:.0%}): {exc}",
                shocked_rf_rate=shocked_rf_discount,
                shocked_rf_val=shocked_rf_val,
                rf_dirty_delta=rf_dirty_delta,
                rf_dirty_pct=rf_dirty_pct,
                rf_clean_delta=rf_clean_delta,
                rf_clean_pct=rf_clean_pct,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        shifted_bands[lvl] = ShiftedSpreadBand(
            coverage_level=lvl,
            base_lower_bps=base_iv.lower_bps,
            base_upper_bps=base_iv.upper_bps,
            shocked_lower_bps=s_low,
            shocked_upper_bps=s_high,
            has_negative_spread=has_neg,
        )
        # Preserve monotonic spread-to-price endpoint inversion.
        stressed_price_bands[lvl] = StressedPriceBand(
            coverage_level=lvl,
            shocked_spread_lower_bps=s_low,
            shocked_spread_upper_bps=s_high,
            discount_rate_at_lower_spread=r_low_s,
            discount_rate_at_upper_spread=r_high_s,
            dirty_price_lower=val_high_s.dirty_price,
            dirty_price_point=shocked_credit_val.dirty_price,
            dirty_price_upper=val_low_s.dirty_price,
            clean_price_lower=val_high_s.clean_price,
            clean_price_point=shocked_credit_val.clean_price,
            clean_price_upper=val_low_s.clean_price,
            valuation_at_lower_spread=val_low_s,
            valuation_at_upper_spread=val_high_s,
        )

    return ScenarioOutcome(
        scenario=scenario,
        is_valid=True,
        status="evaluated",
        compounding_convention=conv,
        base_risk_free_rate=base_rf,
        shocked_risk_free_rate=shocked_rf,
        shocked_risk_free_discount_rate=shocked_rf_discount,
        shocked_risk_free_baseline=shocked_rf_val,
        risk_free_dirty_price_change=rf_dirty_delta,
        risk_free_dirty_price_pct_change=rf_dirty_pct,
        risk_free_clean_price_change=rf_clean_delta,
        risk_free_clean_price_pct_change=rf_clean_pct,
        base_point_spread_bps=base_point_spread,
        shocked_point_spread_bps=shocked_point_spread,
        shocked_all_in_discount_rate=shocked_all_in_rate,
        shocked_credit_valuation=shocked_credit_val,
        credit_dirty_price_change=credit_dirty_delta,
        credit_dirty_price_pct_change=credit_dirty_pct,
        credit_clean_price_change=credit_clean_delta,
        credit_clean_price_pct_change=credit_clean_pct,
        shifted_spread_bands=MappingProxyType(shifted_bands),
        stressed_price_bands=MappingProxyType(stressed_price_bands),
        is_illustrative=True,
        is_calibrated_under_shock=False,
        abstention_reason=None,
        error_reason=None,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def run_stress_suite(
    analysis: BridgedAnalysisResult,
    scenarios: Sequence[ScenarioSpec] | None = None,
    *,
    annual_risk_free_rate: float | None = None,
    compounding_convention: str | None = None,
) -> StressTestReport:
    """Evaluate a sequence of deterministic stress scenarios safely on `analysis`."""
    if not isinstance(analysis, BridgedAnalysisResult):
        raise TypeError(
            f"analysis must be a BridgedAnalysisResult, got {type(analysis).__name__}."
        )

    base_rf, conv = _resolve_risk_free_assumptions(
        analysis, annual_risk_free_rate, compounding_convention
    )
    scenario_list = (
        tuple(scenarios) if scenarios is not None else default_preset_scenarios()
    )
    if not scenario_list:
        raise ValueError("scenarios must be non-empty.")

    outcomes: list[ScenarioOutcome] = []
    for item in scenario_list:
        if not isinstance(item, ScenarioSpec):
            raise TypeError(
                f"All items in scenarios must be ScenarioSpec instances, got {type(item).__name__}."
            )
        outcomes.append(
            evaluate_scenario(
                analysis,
                item,
                annual_risk_free_rate=base_rf,
                compounding_convention=conv,
            )
        )

    valid_count = sum(1 for o in outcomes if o.is_valid)
    invalid_count = len(outcomes) - valid_count
    base_abstained = (
        not analysis.conformal_prediction.is_predicted
        or analysis.implied_pricing is None
    )

    return StressTestReport(
        target_instrument_id=analysis.target_observation.instrument_id,
        compounding_convention=conv,
        base_risk_free_rate=base_rf,
        base_risk_free_dirty_price=analysis.risk_free_baseline.dirty_price,
        base_risk_free_clean_price=analysis.risk_free_baseline.clean_price,
        base_point_spread_bps=(
            analysis.implied_pricing.point_spread_bps
            if analysis.implied_pricing is not None
            else None
        ),
        base_credit_dirty_price=(
            analysis.implied_pricing.point_valuation.dirty_price
            if analysis.implied_pricing is not None
            else None
        ),
        base_credit_clean_price=(
            analysis.implied_pricing.point_valuation.clean_price
            if analysis.implied_pricing is not None
            else None
        ),
        base_abstained=base_abstained,
        base_abstention_reason=analysis.conformal_prediction.abstention_reason,
        outcomes=tuple(outcomes),
        valid_scenario_count=valid_count,
        invalid_scenario_count=invalid_count,
    )
