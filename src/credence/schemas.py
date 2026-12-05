"""Core data structures and input validation for fixed-income valuation.

Conventions
-----------
- All interest rates (`annual_coupon_rate`, `annual_discount_rate`) are expressed
  as **decimals**, not percentages (e.g., `0.075` represents 7.5% per annum).
- `annual_discount_rate` is an **annual effective** discount rate `r`, so cash
  flows at year fraction `t` are discounted via `1 / (1 + r) ** t` rather than
  nominal periodic compounding `(1 + y / f) ** (-f * t)`. Nominal bond-equivalent
  yields must be converted via `r_eff = (1 + y / f) ** f - 1` if exact
  frequency-matched discounting is desired.
- Dates must be `datetime.date` instances (not `datetime.datetime`).
- Supported coupon frequencies are annual (`1`), semiannual (`2`), and
  quarterly (`4`).
- Currently supported day-count convention is `"ACT/365F"` (Actual/365 Fixed).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math

SUPPORTED_COUPON_FREQUENCIES: tuple[int, ...] = (1, 2, 4)
SUPPORTED_DAY_COUNT_CONVENTIONS: tuple[str, ...] = ("ACT/365F",)

CREDIT_RATING_RANKS: dict[str, int] = {
    "AAA": 1,
    "AA+": 2,
    "AA": 3,
    "AA-": 4,
    "A+": 5,
    "A": 6,
    "A-": 7,
    "BBB+": 8,
    "BBB": 9,
    "BBB-": 10,
    "BB+": 11,
    "BB": 12,
    "BB-": 13,
    "B+": 14,
    "B": 15,
    "B-": 16,
    "CCC+": 17,
    "CCC": 18,
    "CCC-": 19,
    "CC": 20,
    "C": 21,
    "D": 22,
}

SENIORITY_RANKS: dict[str, int] = {
    "secured": 0,
    "senior_unsecured": 1,
    "subordinated": 2,
    "junior_subordinated": 3,
}

SENIORITY_TIERS: dict[str, str] = {
    "secured": "senior",
    "senior_unsecured": "senior",
    "subordinated": "subordinated",
    "junior_subordinated": "subordinated",
}

INSTRUMENT_TYPE_GROUPS: dict[str, str] = {
    "fixed_rate_bullet": "plain_vanilla_fixed",
    "zero_coupon_bond": "plain_vanilla_fixed",
    "callable_bond": "callable_fixed",
    "putable_bond": "putable_fixed",
    "floating_rate_note": "floating",
    "convertible_bond": "convertible",
}

SUPPORTED_SENIORITIES: tuple[str, ...] = tuple(SENIORITY_RANKS.keys())
SUPPORTED_INSTRUMENT_TYPES: tuple[str, ...] = tuple(INSTRUMENT_TYPE_GROUPS.keys())


def _validate_date(value: object, field_name: str) -> date:
    """Ensure a field is a calendar `datetime.date` (and not `datetime`)."""
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(
            f"{field_name} must be a datetime.date instance, got {type(value).__name__}."
        )
    return value


def _validate_finite_number(value: object, field_name: str) -> float:
    """Ensure a numeric field is a finite real number (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a real number, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return numeric


def _validate_non_empty_str(value: object, field_name: str) -> str:
    """Ensure a required string field is a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a str, got {type(value).__name__}."
        )
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


@dataclass(frozen=True)
class BondSpec:
    """Immutable specification of a fixed-rate bond for deterministic valuation.

    Attributes
    ----------
    face_value:
        Notional principal of the bond. Must be strictly positive.
    annual_coupon_rate:
        Annual coupon rate as a decimal (e.g., `0.08` for 8% p.a.). Must be
        non-negative (`0.0` represents a zero-coupon bond).
    issue_date:
        Bond issue / dated start date (`datetime.date`).
    settlement_date:
        Valuation settlement date (`datetime.date`), satisfying
        `issue_date <= settlement_date < maturity_date`.
    maturity_date:
        Final redemption date (`datetime.date`), strictly after `settlement_date`.
    coupon_frequency:
        Number of coupon payments per year: `1` (annual), `2` (semiannual), or
        `4` (quarterly).
    annual_discount_rate:
        Annual effective discount rate as a decimal (e.g., `0.07` for 7% p.a.).
        Cash flows are discounted by `1 / (1 + r) ** year_fraction`, not by a
        nominal yield compounded `coupon_frequency` times per year. Must
        satisfy `annual_discount_rate > -1.0` so `(1 + r) ** t` is real and
        strictly positive.
    day_count_convention:
        Day-count convention used for discounting and accrued interest.
        Currently only `"ACT/365F"` is supported.
    redemption_value:
        Principal repaid at maturity. Defaults to `face_value` when omitted.
    """

    face_value: float
    annual_coupon_rate: float
    issue_date: date
    settlement_date: date
    maturity_date: date
    coupon_frequency: int
    annual_discount_rate: float
    day_count_convention: str = "ACT/365F"
    redemption_value: float | None = None

    def __post_init__(self) -> None:
        face = _validate_finite_number(self.face_value, "face_value")
        if face <= 0.0:
            raise ValueError(f"face_value must be strictly positive, got {face}.")

        coupon_rate = _validate_finite_number(
            self.annual_coupon_rate, "annual_coupon_rate"
        )
        if coupon_rate < 0.0:
            raise ValueError(
                f"annual_coupon_rate must be non-negative, got {coupon_rate}."
            )

        discount_rate = _validate_finite_number(
            self.annual_discount_rate, "annual_discount_rate"
        )
        if discount_rate <= -1.0:
            raise ValueError(
                "annual_discount_rate must be strictly greater than -1.0 so "
                f"(1 + r)^t remains well-defined and positive, got {discount_rate}."
            )

        if isinstance(self.coupon_frequency, bool) or not isinstance(
            self.coupon_frequency, int
        ):
            raise TypeError(
                "coupon_frequency must be an int in {1, 2, 4}, "
                f"got {type(self.coupon_frequency).__name__}."
            )
        if self.coupon_frequency not in SUPPORTED_COUPON_FREQUENCIES:
            raise ValueError(
                f"coupon_frequency must be one of {SUPPORTED_COUPON_FREQUENCIES}, "
                f"got {self.coupon_frequency}."
            )

        if not isinstance(self.day_count_convention, str):
            raise TypeError(
                "day_count_convention must be a str, "
                f"got {type(self.day_count_convention).__name__}."
            )
        if self.day_count_convention not in SUPPORTED_DAY_COUNT_CONVENTIONS:
            raise ValueError(
                f"Unsupported day_count_convention {self.day_count_convention!r}. "
                f"Supported conventions: {SUPPORTED_DAY_COUNT_CONVENTIONS}."
            )

        issue = _validate_date(self.issue_date, "issue_date")
        settlement = _validate_date(self.settlement_date, "settlement_date")
        maturity = _validate_date(self.maturity_date, "maturity_date")

        if issue >= maturity:
            raise ValueError(
                f"issue_date ({issue}) must be strictly before maturity_date ({maturity})."
            )
        if settlement < issue:
            raise ValueError(
                f"settlement_date ({settlement}) cannot precede issue_date ({issue})."
            )
        if settlement >= maturity:
            raise ValueError(
                f"settlement_date ({settlement}) must be strictly before "
                f"maturity_date ({maturity})."
            )

        if self.redemption_value is None:
            redemption = face
        else:
            redemption = _validate_finite_number(
                self.redemption_value, "redemption_value"
            )
            if redemption <= 0.0:
                raise ValueError(
                    f"redemption_value must be strictly positive, got {redemption}."
                )

        object.__setattr__(self, "face_value", face)
        object.__setattr__(self, "annual_coupon_rate", coupon_rate)
        object.__setattr__(self, "annual_discount_rate", discount_rate)
        object.__setattr__(self, "redemption_value", redemption)


@dataclass(frozen=True)
class CashFlow:
    """Scheduled future bond cash flow prior to discounting."""

    payment_date: date
    coupon_amount: float
    principal_amount: float
    total_amount: float


@dataclass(frozen=True)
class ValuedCashFlow:
    """Discounted future cash flow relative to the bond's settlement date."""

    payment_date: date
    year_fraction: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    discount_factor: float
    present_value: float


@dataclass(frozen=True)
class ValuationResult:
    """Complete deterministic fixed-income valuation output.

    Conventions
    -----------
    - `dirty_price`: Present value sum of all future cash flows (`total_amount`)
      discounted from each payment date back to `settlement_date`.
    - `accrued_interest`: Interest accrued from the most recent coupon date (or
      `issue_date` if before the first coupon) to `settlement_date` under the
      bond's day-count convention. Zero on coupon dates and for zero-coupon bonds.
    - `clean_price`: `dirty_price - accrued_interest`.
    """

    bond: BondSpec
    cash_flows: tuple[ValuedCashFlow, ...]
    dirty_price: float
    accrued_interest: float
    clean_price: float

    @property
    def cash_flow_dates(self) -> tuple[date, ...]:
        """Payment dates of all valued future cash flows."""
        return tuple(cf.payment_date for cf in self.cash_flows)

    @property
    def cash_flow_amounts(self) -> tuple[float, ...]:
        """Total cash-flow amounts (coupon + principal) at each payment date."""
        return tuple(cf.total_amount for cf in self.cash_flows)

    @property
    def discount_factors(self) -> tuple[float, ...]:
        """Present-value discount factors corresponding to each cash-flow date."""
        return tuple(cf.discount_factor for cf in self.cash_flows)

    @property
    def present_values(self) -> tuple[float, ...]:
        """Present value of each individual future cash flow."""
        return tuple(cf.present_value for cf in self.cash_flows)


@dataclass(frozen=True)
class InstrumentObservation:
    """Validated fixed-income instrument observation for comparable inference.

    Conventions
    -----------
    - `coupon_rate` is expressed as a **decimal** (e.g., `0.075` for 7.5% p.a.).
    - `observed_credit_spread_bps` is expressed in **basis points** (bps, where
      `100.0` bps = 1.00% = `0.01`), or `None` for an unpriced target instrument.
    - `remaining_maturity_years` is in years and must be strictly positive when
      present.
    - Missing similarity attributes (`sector`, `instrument_type`, `credit_rating`,
      `seniority`, `coupon_rate`, `remaining_maturity_years`) must be passed
      explicitly as `None` rather than silently replaced with `0.0`.
    """

    instrument_id: str
    issuer_id: str
    sector: str | None
    instrument_type: str | None
    credit_rating: str | None
    seniority: str | None
    coupon_rate: float | None
    remaining_maturity_years: float | None
    observed_credit_spread_bps: float | None
    observation_date: date
    is_synthetic: bool

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.instrument_id, "instrument_id")
        _validate_non_empty_str(self.issuer_id, "issuer_id")

        if self.sector is not None:
            _validate_non_empty_str(self.sector, "sector")

        if self.instrument_type is not None:
            if not isinstance(self.instrument_type, str):
                raise TypeError(
                    "instrument_type must be a str or None, "
                    f"got {type(self.instrument_type).__name__}."
                )
            if self.instrument_type not in INSTRUMENT_TYPE_GROUPS:
                raise ValueError(
                    f"Unsupported instrument_type {self.instrument_type!r}. "
                    f"Supported: {SUPPORTED_INSTRUMENT_TYPES}."
                )

        if self.credit_rating is not None:
            if not isinstance(self.credit_rating, str):
                raise TypeError(
                    "credit_rating must be a str or None, "
                    f"got {type(self.credit_rating).__name__}."
                )
            if self.credit_rating not in CREDIT_RATING_RANKS:
                raise ValueError(
                    f"Unsupported credit_rating {self.credit_rating!r}. "
                    f"Supported: {tuple(CREDIT_RATING_RANKS.keys())}."
                )

        if self.seniority is not None:
            if not isinstance(self.seniority, str):
                raise TypeError(
                    "seniority must be a str or None, "
                    f"got {type(self.seniority).__name__}."
                )
            if self.seniority not in SENIORITY_RANKS:
                raise ValueError(
                    f"Unsupported seniority {self.seniority!r}. "
                    f"Supported: {SUPPORTED_SENIORITIES}."
                )

        if self.coupon_rate is not None:
            coupon = _validate_finite_number(self.coupon_rate, "coupon_rate")
            if coupon < 0.0:
                raise ValueError(
                    f"coupon_rate must be non-negative, got {coupon}."
                )
            object.__setattr__(self, "coupon_rate", coupon)

        if self.remaining_maturity_years is not None:
            maturity_yrs = _validate_finite_number(
                self.remaining_maturity_years, "remaining_maturity_years"
            )
            if maturity_yrs <= 0.0:
                raise ValueError(
                    "remaining_maturity_years must be strictly positive, "
                    f"got {maturity_yrs}."
                )
            object.__setattr__(self, "remaining_maturity_years", maturity_yrs)

        if self.observed_credit_spread_bps is not None:
            spread = _validate_finite_number(
                self.observed_credit_spread_bps, "observed_credit_spread_bps"
            )
            if spread < 0.0:
                raise ValueError(
                    f"observed_credit_spread_bps must be non-negative, got {spread}."
                )
            object.__setattr__(self, "observed_credit_spread_bps", spread)

        _validate_date(self.observation_date, "observation_date")

        if not isinstance(self.is_synthetic, bool):
            raise TypeError(
                f"is_synthetic must be a bool, got {type(self.is_synthetic).__name__}."
            )


@dataclass(frozen=True)
class ExcludedObservation:
    """Record of an observation excluded during comparable retrieval."""

    instrument_id: str
    reason: str


@dataclass(frozen=True)
class ComparableMatch:
    """Explainable comparable observation selected for spread estimation."""

    observation: InstrumentObservation
    similarity_score: float
    feature_similarities: dict[str, float | None]
    feature_contributions: dict[str, float | None]
    missing_features: tuple[str, ...]
    feature_coverage: float
    weight: float
    selection_reason: str
    warnings: tuple[str, ...]
    pre_cap_weight: float = 0.0


@dataclass(frozen=True)
class ComparableRetrievalResult:
    """Result of retrieving and ranking comparable fixed-income instruments."""

    target: InstrumentObservation
    matches: tuple[ComparableMatch, ...]
    excluded: tuple[ExcludedObservation, ...]
    warnings: tuple[str, ...]
    candidate_pool_size: int


@dataclass(frozen=True)
class OutlierDiagnostic:
    """Robust per-comparable spread outlier diagnostic using weighted median/MAD."""

    instrument_id: str
    issuer_id: str
    observed_credit_spread_bps: float
    weight: float
    deviation_bps: float
    robust_z_score: float
    is_outlier: bool
    direction: str


@dataclass(frozen=True)
class ConcentrationMetrics:
    """Weight concentration diagnostics across individual bonds and issuers."""

    largest_observation_weight: float
    largest_issuer_weight: float
    largest_issuer_id: str
    effective_sample_size: float
    distinct_issuers: int
    issuer_weights: dict[str, float]
    is_concentrated: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SpreadEstimateResult:
    """Robust similarity-weighted median credit-spread estimate and diagnostics."""

    target_instrument_id: str
    is_sufficient: bool
    status: str
    estimated_spread_bps: float | None
    weighted_dispersion_bps: float | None
    sample_size: int
    total_raw_weight: float
    comparables: tuple[ComparableMatch, ...]
    excluded: tuple[ExcludedObservation, ...]
    warnings: tuple[str, ...]
    insufficiency_reason: str | None = None
    concentration: ConcentrationMetrics | None = None
    outlier_diagnostics: tuple[OutlierDiagnostic, ...] = ()
    outlier_weight_fraction: float = 0.0


@dataclass(frozen=True)
class TopKSensitivityPoint:
    """Spread estimate evaluated at a specific comparable pool size K."""

    k: int
    is_evaluated: bool
    is_sufficient: bool
    sample_size: int
    estimated_spread_bps: float | None
    weighted_dispersion_bps: float | None
    effective_sample_size: float | None
    status: str
    note: str | None = None


@dataclass(frozen=True)
class TopKSensitivityResult:
    """Sensitivity report showing how spread estimates vary across K values."""

    target_instrument_id: str
    eligible_pool_size: int
    points: tuple[TopKSensitivityPoint, ...]
    evaluated_ks: tuple[int, ...]
    spread_range_bps: float | None
    max_step_change_bps: float | None
    step_changes_bps: dict[tuple[int, int], float]
    reliability_disclaimer: str


@dataclass(frozen=True)
class CalibrationResidual:
    """Single calibration residual R_i = |y_i - mu_hat(x_i; D_ref)|."""

    instrument_id: str
    observed_spread_bps: float
    predicted_spread_bps: float
    nonconformity_score_bps: float
    comparable_sample_size: int
    weighted_dispersion_bps: float | None


@dataclass(frozen=True)
class ConformalLevelSummary:
    """Calibrated finite-sample quantile summary for one nominal coverage level."""

    coverage_level: float
    alpha: float
    is_sufficient: bool
    quantile_index_1_based: int | None
    conformal_quantile_bps: float | None
    insufficiency_reason: str | None = None


@dataclass(frozen=True)
class ConformalCalibrator:
    """Fitted split-conformal calibrator bound to a fixed reference pool."""

    reference_instrument_ids: frozenset[str]
    calibration_instrument_ids: frozenset[str]
    calibration_sample_size: int
    min_calibration_size: int
    nonconformity_scores_bps: tuple[float, ...]
    calibration_residuals: tuple[CalibrationResidual, ...]
    skipped_calibration: tuple[ExcludedObservation, ...]
    level_summaries: dict[float, ConformalLevelSummary]
    warnings: tuple[str, ...]

    @property
    def is_calibrated(self) -> bool:
        """True if at least one requested coverage level has a finite conformal quantile."""
        return any(summary.is_sufficient for summary in self.level_summaries.values())


@dataclass(frozen=True)
class PredictionInterval:
    """Split-conformal prediction interval for a target credit spread (bps)."""

    coverage_level: float
    alpha: float
    lower_bps: float
    raw_lower_bps: float
    upper_bps: float
    width_bps: float
    conformal_quantile_bps: float
    calibration_sample_size: int


@dataclass(frozen=True)
class ConformalPredictionResult:
    """Conformalized spread prediction preserving Phase 2 diagnostics separately."""

    target_instrument_id: str
    is_predicted: bool
    status: str
    point_estimate_bps: float | None
    weighted_dispersion_bps: float | None
    intervals: dict[float, PredictionInterval]
    point_result: SpreadEstimateResult
    warnings: tuple[str, ...]
    abstention_reason: str | None = None


@dataclass(frozen=True)
class ConformalLevelEvaluation:
    """Empirical coverage and width diagnostics on an independent test set."""

    coverage_level: float
    alpha: float
    nominal_coverage: float
    evaluated_test_count: int
    covered_count: int
    empirical_coverage: float | None
    average_interval_width_bps: float | None
    median_interval_width_bps: float | None
    conformal_quantile_bps: float | None


@dataclass(frozen=True)
class ConformalEvaluationReport:
    """Full split-conformal evaluation report on disjoint test observations."""

    calibration_sample_size: int
    total_test_observations: int
    evaluated_test_count: int
    abstained_test_count: int
    abstention_rate: float
    skipped_test: tuple[ExcludedObservation, ...]
    level_evaluations: dict[float, ConformalLevelEvaluation]
    warnings: tuple[str, ...]
