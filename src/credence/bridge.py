"""Bridge connecting Phase 1 bond valuation, Phase 2 comparable spreads, and Phase 3 conformal intervals.

Keeps spread estimation, conformal uncertainty intervals, and implied bond
pricing as separate, inspectable stages without altering Phase 1–3 modules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import MappingProxyType
from typing import Mapping, Sequence

from credence.cashflows import year_fraction
from credence.comparables import analyze_top_k_sensitivity
from credence.conformal import ConformalConfig, predict_conformal_interval
from credence.schemas import (
    SUPPORTED_COUPON_FREQUENCIES,
    BondSpec,
    ConformalCalibrator,
    ConformalPredictionResult,
    InstrumentObservation,
    SpreadEstimateResult,
    TopKSensitivityResult,
    ValuationResult,
)
from credence.valuation import value_bond

SUPPORTED_COMPOUNDING_CONVENTIONS: tuple[str, ...] = (
    "annual_effective",
    "nominal_periodic",
)


def _validate_real_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


@dataclass(frozen=True)
class CreditMetadata:
    """Credit and market classification metadata paired with a contractual BondSpec.

    Missing optional similarity attributes (`sector`, `instrument_type`,
    `credit_rating`, `seniority`) must be `None` rather than empty strings.
    `is_synthetic` is explicit and must not be inferred from the reference pool.
    """

    instrument_id: str
    issuer_id: str
    sector: str | None = None
    instrument_type: str | None = None
    credit_rating: str | None = None
    seniority: str | None = None
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.instrument_id, str) or not self.instrument_id.strip():
            raise ValueError("instrument_id must be a non-empty string.")
        if not isinstance(self.issuer_id, str) or not self.issuer_id.strip():
            raise ValueError("issuer_id must be a non-empty string.")
        if not isinstance(self.is_synthetic, bool):
            raise TypeError(
                f"is_synthetic must be a bool, got {type(self.is_synthetic).__name__}."
            )
        for field_name in ("sector", "instrument_type", "credit_rating", "seniority"):
            val = getattr(self, field_name)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(
                    f"{field_name} must be a non-empty string or None, got {val!r}."
                )


@dataclass(frozen=True)
class ImpliedPriceInterval:
    """Implied bond price bounds corresponding to one conformal spread interval."""

    coverage_level: float
    spread_lower_bps: float
    spread_upper_bps: float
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


@dataclass(frozen=True)
class ImpliedPriceStage:
    """Stage 3 implied Phase 1 valuations derived from illustrative rate + spread."""

    compounding_convention: str
    annual_risk_free_rate: float
    point_spread_bps: float
    point_discount_rate: float
    point_valuation: ValuationResult
    interval_valuations: Mapping[float, ImpliedPriceInterval]
    is_illustrative: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.interval_valuations, MappingProxyType):
            ordered = dict(sorted(self.interval_valuations.items()))
            object.__setattr__(self, "interval_valuations", MappingProxyType(ordered))


@dataclass(frozen=True)
class BridgedAnalysisResult:
    """Complete staged output linking Phase 1 valuation, Phase 2 spreads, and Phase 3 intervals."""

    bond: BondSpec
    target_observation: InstrumentObservation
    spread_estimate: SpreadEstimateResult
    conformal_prediction: ConformalPredictionResult
    top_k_sensitivity: TopKSensitivityResult
    risk_free_baseline: ValuationResult
    implied_pricing: ImpliedPriceStage | None
    frozen_conformal_config: ConformalConfig
    target_is_synthetic: bool
    reference_pool_all_synthetic: bool
    provenance_note: str


def bond_to_observation(
    bond: BondSpec,
    metadata: CreditMetadata,
) -> InstrumentObservation:
    """Translate `BondSpec` and `CreditMetadata` into a target `InstrumentObservation`.

    Reuses Phase 1 `year_fraction()` under the bond's day-count convention for
    `remaining_maturity_years`, and preserves `metadata.is_synthetic` explicitly.
    """
    if not isinstance(bond, BondSpec):
        raise TypeError(f"bond must be a BondSpec instance, got {type(bond).__name__}.")
    if not isinstance(metadata, CreditMetadata):
        raise TypeError(
            f"metadata must be a CreditMetadata instance, got {type(metadata).__name__}."
        )

    remaining_maturity_years = year_fraction(
        bond.settlement_date,
        bond.maturity_date,
        convention=bond.day_count_convention,
    )

    return InstrumentObservation(
        instrument_id=metadata.instrument_id,
        issuer_id=metadata.issuer_id,
        sector=metadata.sector,
        instrument_type=metadata.instrument_type,
        credit_rating=metadata.credit_rating,
        seniority=metadata.seniority,
        coupon_rate=bond.annual_coupon_rate,
        remaining_maturity_years=remaining_maturity_years,
        observed_credit_spread_bps=None,
        observation_date=bond.settlement_date,
        is_synthetic=metadata.is_synthetic,
    )


def spread_to_annual_effective_rate(
    annual_risk_free_rate: float,
    spread_bps: float,
    *,
    coupon_frequency: int,
    compounding_convention: str = "annual_effective",
) -> float:
    """Convert `(annual_risk_free_rate, spread_bps)` to a Phase 1 annual-effective rate.

    Conventions
    -----------
    - `"annual_effective"`: `r_eff = annual_risk_free_rate + spread_bps / 10_000`.
    - `"nominal_periodic"`: `r_eff = ((1 + (annual_risk_free_rate + spread_bps / 10_000) / f) ** f) - 1`
      where `f = coupon_frequency`. Setting `spread_bps = 0.0` produces the
      exact converted risk-free baseline annual-effective rate.
    """
    r_rf = _validate_real_finite(annual_risk_free_rate, "annual_risk_free_rate")
    s_bps = _validate_real_finite(spread_bps, "spread_bps")

    if (
        isinstance(coupon_frequency, bool)
        or not isinstance(coupon_frequency, int)
        or coupon_frequency not in SUPPORTED_COUPON_FREQUENCIES
    ):
        raise ValueError(
            f"coupon_frequency must be one of {SUPPORTED_COUPON_FREQUENCIES}, "
            f"got {coupon_frequency!r}."
        )
    if not isinstance(compounding_convention, str):
        raise TypeError(
            f"compounding_convention must be a str, got {type(compounding_convention).__name__}."
        )
    if compounding_convention not in SUPPORTED_COMPOUNDING_CONVENTIONS:
        raise ValueError(
            f"Unsupported compounding_convention {compounding_convention!r}. "
            f"Supported: {SUPPORTED_COMPOUNDING_CONVENTIONS}."
        )

    all_in_rate = r_rf + s_bps / 10_000.0
    if compounding_convention == "annual_effective":
        r_eff = all_in_rate
    else:
        periodic_factor = 1.0 + all_in_rate / coupon_frequency
        if periodic_factor <= 0.0:
            raise ValueError(
                "1 + (annual_risk_free_rate + spread_bps / 10000) / coupon_frequency "
                f"must be strictly positive, got {periodic_factor}."
            )
        r_eff = (periodic_factor ** coupon_frequency) - 1.0

    if not math.isfinite(r_eff) or r_eff <= -1.0:
        raise ValueError(
            f"Derived annual-effective discount rate must be > -1.0 and finite, got {r_eff}."
        )
    return r_eff


def run_staged_bond_analysis(
    bond: BondSpec,
    metadata: CreditMetadata,
    *,
    annual_risk_free_rate: float,
    reference_pool: Sequence[InstrumentObservation],
    calibrator: ConformalCalibrator,
    conformal_config: ConformalConfig,
    compounding_convention: str = "annual_effective",
    top_k_values: Sequence[int] = (3, 5, 10, 20),
) -> BridgedAnalysisResult:
    """Run Stage 1 (Comparable Spread), Stage 2 (Conformal), and Stage 3 (Implied Price).

    Enforces using the exact frozen `conformal_config` (and its embedded
    `EstimatorConfig` / `SimilarityConfig`) from calibration, and computes
    `risk_free_baseline`, `point_valuation`, and `interval_valuations` under
    the same `compounding_convention`.
    """
    if not isinstance(calibrator, ConformalCalibrator):
        raise TypeError(
            f"calibrator must be a ConformalCalibrator, got {type(calibrator).__name__}."
        )
    if not isinstance(conformal_config, ConformalConfig):
        raise TypeError(
            f"conformal_config must be a ConformalConfig, got {type(conformal_config).__name__}."
        )

    target_obs = bond_to_observation(bond, metadata)

    # Compute the risk-free baseline using the exact same compounding convention (spread = 0 bps).
    baseline_discount_rate = spread_to_annual_effective_rate(
        annual_risk_free_rate,
        0.0,
        coupon_frequency=bond.coupon_frequency,
        compounding_convention=compounding_convention,
    )
    risk_free_baseline = value_bond(
        replace(bond, annual_discount_rate=baseline_discount_rate)
    )

    # Stage 1 & 2: Comparable inference + split conformal intervals using frozen config.
    conformal_pred = predict_conformal_interval(
        target_obs,
        reference_pool,
        calibrator,
        config=conformal_config,
    )
    top_k_sens = analyze_top_k_sensitivity(
        target_obs,
        reference_pool,
        k_values=top_k_values,
        config=conformal_config.estimator_config,
    )

    implied_pricing: ImpliedPriceStage | None = None
    if conformal_pred.is_predicted and conformal_pred.point_estimate_bps is not None:
        point_spread = conformal_pred.point_estimate_bps
        point_rate = spread_to_annual_effective_rate(
            annual_risk_free_rate,
            point_spread,
            coupon_frequency=bond.coupon_frequency,
            compounding_convention=compounding_convention,
        )
        point_val = value_bond(replace(bond, annual_discount_rate=point_rate))

        interval_vals: dict[float, ImpliedPriceInterval] = {}
        for level, iv in sorted(conformal_pred.intervals.items()):
            rate_at_lower_spread = spread_to_annual_effective_rate(
                annual_risk_free_rate,
                iv.lower_bps,
                coupon_frequency=bond.coupon_frequency,
                compounding_convention=compounding_convention,
            )
            rate_at_upper_spread = spread_to_annual_effective_rate(
                annual_risk_free_rate,
                iv.upper_bps,
                coupon_frequency=bond.coupon_frequency,
                compounding_convention=compounding_convention,
            )
            val_at_lower_spread = value_bond(
                replace(bond, annual_discount_rate=rate_at_lower_spread)
            )
            val_at_upper_spread = value_bond(
                replace(bond, annual_discount_rate=rate_at_upper_spread)
            )

            interval_vals[level] = ImpliedPriceInterval(
                coverage_level=level,
                spread_lower_bps=iv.lower_bps,
                spread_upper_bps=iv.upper_bps,
                discount_rate_at_lower_spread=rate_at_lower_spread,
                discount_rate_at_upper_spread=rate_at_upper_spread,
                dirty_price_lower=val_at_upper_spread.dirty_price,
                dirty_price_point=point_val.dirty_price,
                dirty_price_upper=val_at_lower_spread.dirty_price,
                clean_price_lower=val_at_upper_spread.clean_price,
                clean_price_point=point_val.clean_price,
                clean_price_upper=val_at_lower_spread.clean_price,
                valuation_at_lower_spread=val_at_lower_spread,
                valuation_at_upper_spread=val_at_upper_spread,
            )

        implied_pricing = ImpliedPriceStage(
            compounding_convention=compounding_convention,
            annual_risk_free_rate=float(annual_risk_free_rate),
            point_spread_bps=point_spread,
            point_discount_rate=point_rate,
            point_valuation=point_val,
            interval_valuations=MappingProxyType(interval_vals),
            is_illustrative=True,
        )

    ref_all_synthetic = bool(reference_pool) and all(
        obs.is_synthetic for obs in reference_pool
    )
    target_label = "synthetic" if metadata.is_synthetic else "user-submitted (non-synthetic)"
    pool_label = (
        "100% synthetic"
        if ref_all_synthetic
        else "mixed/non-synthetic"
    )
    provenance_note = (
        f"Target instrument is {target_label}; comparable reference universe is "
        f"{pool_label}; benchmark risk-free rate is illustrative. Outputs are not "
        "live market quotes."
    )

    return BridgedAnalysisResult(
        bond=bond,
        target_observation=target_obs,
        spread_estimate=conformal_pred.point_result,
        conformal_prediction=conformal_pred,
        top_k_sensitivity=top_k_sens,
        risk_free_baseline=risk_free_baseline,
        implied_pricing=implied_pricing,
        frozen_conformal_config=conformal_config,
        target_is_synthetic=metadata.is_synthetic,
        reference_pool_all_synthetic=ref_all_synthetic,
        provenance_note=provenance_note,
    )
