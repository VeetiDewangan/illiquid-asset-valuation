"""Deterministic, explainable comparable-instrument retrieval and spread estimation.

Mathematical Formulation
------------------------
1. **Per-Feature Similarity** (for each feature `j` present on both target and candidate):
   - `credit_rating`:
     `max(0.0, 1.0 - |rank_t - rank_c| / rating_notch_scale)`
   - `remaining_maturity_years`:
     `max(0.0, 1.0 - |T_t - T_c| / max(T_t, T_c, maturity_floor_years))`
   - `sector`:
     `1.0` if `sector_t == sector_c` else `0.0`
   - `seniority`:
     `1.0` if exact match, `adjacent_seniority_similarity` if within the same
     seniority tier (`senior` vs `subordinated`), and hard-excluded across tiers
     by default.
   - `instrument_type`:
     `1.0` if exact match, `compatible_instrument_type_similarity` if within the
     same compatibility group (e.g., `fixed_rate_bullet` vs `zero_coupon_bond`),
     and hard-excluded across groups by default.
   - `coupon_rate`:
     `max(0.0, 1.0 - |c_t - c_c| / coupon_rate_scale)`

2. **Missing Features & Coverage**:
   Missing features (`None`) are never imputed as `0.0`. Instead, weights are
   renormalized over the mutually observed feature subset `O`:
       `coverage = sum_{j in O} w_j / sum_{all j} w_j`
   Candidates with `coverage < min_feature_coverage` are excluded. Remaining
   candidates receive:
       `similarity = (sum_{j in O} w_j * s_j / sum_{j in O} w_j) * coverage_factor`
   where `coverage_factor = 1.0 - missing_feature_penalty * (1.0 - coverage)`.

3. **Robust Spread Estimation**:
   Given top-`K` comparable spreads `x_i` with raw weights `u_i = s_i ** weight_power`,
   weights are normalized (`w_i = u_i / sum(u)`), and the estimator returns the
   weighted median spread and weighted median absolute deviation (Weighted MAD).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import heapq
import math
from typing import Iterable, Sequence

from credence.schemas import (
    CREDIT_RATING_RANKS,
    INSTRUMENT_TYPE_GROUPS,
    SENIORITY_RANKS,
    SENIORITY_TIERS,
    ComparableMatch,
    ComparableRetrievalResult,
    ConcentrationMetrics,
    ExcludedObservation,
    InstrumentObservation,
    OutlierDiagnostic,
    SpreadEstimateResult,
    TopKSensitivityPoint,
    TopKSensitivityResult,
)

FEATURE_NAMES: tuple[str, ...] = (
    "credit_rating",
    "remaining_maturity_years",
    "sector",
    "seniority",
    "instrument_type",
    "coupon_rate",
)

DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "credit_rating": 0.30,
    "remaining_maturity_years": 0.25,
    "sector": 0.15,
    "seniority": 0.15,
    "instrument_type": 0.10,
    "coupon_rate": 0.05,
}


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}.")
    return numeric


def _validate_unit_interval(
    value: object,
    name: str,
    *,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    lower_ok = numeric >= 0.0 if allow_zero else numeric > 0.0
    if not math.isfinite(numeric) or not lower_ok or numeric > 1.0:
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be finite and in {bound}, got {value!r}.")
    return numeric


@dataclass(frozen=True)
class SimilarityConfig:
    """Configurable weights, normalization scales, and hard-exclusion rules."""

    feature_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FEATURE_WEIGHTS)
    )
    rating_notch_scale: float = 6.0
    maturity_floor_years: float = 1.0
    coupon_rate_scale: float = 0.05
    adjacent_seniority_similarity: float = 0.5
    compatible_instrument_type_similarity: float = 0.7
    min_feature_coverage: float = 0.50
    missing_feature_penalty: float = 0.25
    allow_cross_tier_seniority: bool = False
    allow_cross_group_instrument_type: bool = False
    incompatible_seniority_pairs: frozenset[tuple[str, str]] = frozenset()
    incompatible_instrument_type_pairs: frozenset[tuple[str, str]] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.feature_weights, dict):
            raise TypeError("feature_weights must be a dict.")
        if set(self.feature_weights.keys()) != set(FEATURE_NAMES):
            raise ValueError(
                f"feature_weights must have exact keys {FEATURE_NAMES}, "
                f"got {tuple(self.feature_weights.keys())}."
            )
        cleaned_weights: dict[str, float] = {}
        for name, weight in self.feature_weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError(
                    f"Weight for {name!r} must be a real number, got {type(weight).__name__}."
                )
            w = float(weight)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Weight for {name!r} must be finite and >= 0, got {w}.")
            cleaned_weights[name] = w

        if sum(cleaned_weights.values()) <= 0.0:
            raise ValueError("Sum of feature_weights must be strictly positive.")

        object.__setattr__(self, "feature_weights", cleaned_weights)
        object.__setattr__(
            self,
            "rating_notch_scale",
            _validate_positive_float(self.rating_notch_scale, "rating_notch_scale"),
        )
        object.__setattr__(
            self,
            "maturity_floor_years",
            _validate_positive_float(self.maturity_floor_years, "maturity_floor_years"),
        )
        object.__setattr__(
            self,
            "coupon_rate_scale",
            _validate_positive_float(self.coupon_rate_scale, "coupon_rate_scale"),
        )
        object.__setattr__(
            self,
            "adjacent_seniority_similarity",
            _validate_unit_interval(
                self.adjacent_seniority_similarity, "adjacent_seniority_similarity"
            ),
        )
        object.__setattr__(
            self,
            "compatible_instrument_type_similarity",
            _validate_unit_interval(
                self.compatible_instrument_type_similarity,
                "compatible_instrument_type_similarity",
            ),
        )
        object.__setattr__(
            self,
            "min_feature_coverage",
            _validate_unit_interval(
                self.min_feature_coverage, "min_feature_coverage", allow_zero=False
            ),
        )
        object.__setattr__(
            self,
            "missing_feature_penalty",
            _validate_unit_interval(
                self.missing_feature_penalty, "missing_feature_penalty"
            ),
        )
        if not isinstance(self.allow_cross_tier_seniority, bool):
            raise TypeError("allow_cross_tier_seniority must be a bool.")
        if not isinstance(self.allow_cross_group_instrument_type, bool):
            raise TypeError("allow_cross_group_instrument_type must be a bool.")


@dataclass(frozen=True)
class EstimatorConfig:
    """Configuration for comparable retrieval, concentration control, and estimation."""

    top_k: int = 5
    min_similarity: float = 0.40
    min_comparables: int = 2
    weight_power: float = 1.0
    max_issuer_weight: float | None = 0.40
    concentration_warning_issuer_weight: float = 0.40
    concentration_warning_observation_weight: float = 0.50
    min_effective_sample_size: float = 2.0
    outlier_z_threshold: float = 3.0
    outlier_mad_floor_bps: float = 5.0
    majority_outlier_weight_threshold: float = 0.35
    high_dispersion_bps: float = 100.0
    high_relative_dispersion: float = 0.40
    similarity_config: SimilarityConfig = field(default_factory=SimilarityConfig)

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1, got {self.top_k!r}.")
        if (
            isinstance(self.min_comparables, bool)
            or not isinstance(self.min_comparables, int)
            or self.min_comparables < 1
        ):
            raise ValueError(
                f"min_comparables must be an integer >= 1, got {self.min_comparables!r}."
            )
        object.__setattr__(
            self,
            "min_similarity",
            _validate_unit_interval(self.min_similarity, "min_similarity", allow_zero=False),
        )
        object.__setattr__(
            self,
            "weight_power",
            _validate_positive_float(self.weight_power, "weight_power"),
        )
        if self.max_issuer_weight is not None:
            object.__setattr__(
                self,
                "max_issuer_weight",
                _validate_unit_interval(
                    self.max_issuer_weight, "max_issuer_weight", allow_zero=False
                ),
            )
        object.__setattr__(
            self,
            "concentration_warning_issuer_weight",
            _validate_unit_interval(
                self.concentration_warning_issuer_weight,
                "concentration_warning_issuer_weight",
                allow_zero=False,
            ),
        )
        object.__setattr__(
            self,
            "concentration_warning_observation_weight",
            _validate_unit_interval(
                self.concentration_warning_observation_weight,
                "concentration_warning_observation_weight",
                allow_zero=False,
            ),
        )
        ess_min = _validate_positive_float(
            self.min_effective_sample_size, "min_effective_sample_size"
        )
        if ess_min < 1.0:
            raise ValueError(
                f"min_effective_sample_size must be >= 1.0, got {ess_min}."
            )
        object.__setattr__(self, "min_effective_sample_size", ess_min)
        object.__setattr__(
            self,
            "outlier_z_threshold",
            _validate_positive_float(self.outlier_z_threshold, "outlier_z_threshold"),
        )
        object.__setattr__(
            self,
            "outlier_mad_floor_bps",
            _validate_positive_float(self.outlier_mad_floor_bps, "outlier_mad_floor_bps"),
        )
        object.__setattr__(
            self,
            "majority_outlier_weight_threshold",
            _validate_unit_interval(
                self.majority_outlier_weight_threshold,
                "majority_outlier_weight_threshold",
                allow_zero=False,
            ),
        )
        object.__setattr__(
            self,
            "high_dispersion_bps",
            _validate_positive_float(self.high_dispersion_bps, "high_dispersion_bps"),
        )
        object.__setattr__(
            self,
            "high_relative_dispersion",
            _validate_positive_float(
                self.high_relative_dispersion, "high_relative_dispersion"
            ),
        )
        if not isinstance(self.similarity_config, SimilarityConfig):
            raise TypeError("similarity_config must be a SimilarityConfig instance.")


@dataclass(frozen=True)
class SimilarityBreakdown:
    """Detailed feature-level similarity evaluation between target and candidate."""

    is_compatible: bool
    exclusion_reason: str | None
    similarity_score: float
    feature_similarities: dict[str, float | None]
    feature_contributions: dict[str, float | None]
    missing_features: tuple[str, ...]
    feature_coverage: float
    warnings: tuple[str, ...]


def _pair_matches(
    pairs: frozenset[tuple[str, str]],
    value_a: str,
    value_b: str,
) -> bool:
    return (value_a, value_b) in pairs or (value_b, value_a) in pairs


def evaluate_similarity(
    target: InstrumentObservation,
    candidate: InstrumentObservation,
    config: SimilarityConfig | None = None,
) -> SimilarityBreakdown:
    """Compute bounded, explainable similarity between `target` and `candidate`."""
    if not isinstance(target, InstrumentObservation):
        raise TypeError(f"target must be an InstrumentObservation, got {type(target).__name__}.")
    if not isinstance(candidate, InstrumentObservation):
        raise TypeError(
            f"candidate must be an InstrumentObservation, got {type(candidate).__name__}."
        )
    cfg = config if config is not None else SimilarityConfig()

    # 1. Hard compatibility checks on seniority & instrument_type when both present.
    if target.seniority is not None and candidate.seniority is not None:
        if _pair_matches(cfg.incompatible_seniority_pairs, target.seniority, candidate.seniority):
            return SimilarityBreakdown(
                is_compatible=False,
                exclusion_reason="incompatible_seniority",
                similarity_score=0.0,
                feature_similarities={},
                feature_contributions={},
                missing_features=(),
                feature_coverage=0.0,
                warnings=(),
            )
        if (
            not cfg.allow_cross_tier_seniority
            and SENIORITY_TIERS[target.seniority] != SENIORITY_TIERS[candidate.seniority]
        ):
            return SimilarityBreakdown(
                is_compatible=False,
                exclusion_reason="incompatible_seniority",
                similarity_score=0.0,
                feature_similarities={},
                feature_contributions={},
                missing_features=(),
                feature_coverage=0.0,
                warnings=(),
            )

    if target.instrument_type is not None and candidate.instrument_type is not None:
        if _pair_matches(
            cfg.incompatible_instrument_type_pairs,
            target.instrument_type,
            candidate.instrument_type,
        ):
            return SimilarityBreakdown(
                is_compatible=False,
                exclusion_reason="incompatible_instrument_type",
                similarity_score=0.0,
                feature_similarities={},
                feature_contributions={},
                missing_features=(),
                feature_coverage=0.0,
                warnings=(),
            )
        if (
            not cfg.allow_cross_group_instrument_type
            and INSTRUMENT_TYPE_GROUPS[target.instrument_type]
            != INSTRUMENT_TYPE_GROUPS[candidate.instrument_type]
        ):
            return SimilarityBreakdown(
                is_compatible=False,
                exclusion_reason="incompatible_instrument_type",
                similarity_score=0.0,
                feature_similarities={},
                feature_contributions={},
                missing_features=(),
                feature_coverage=0.0,
                warnings=(),
            )

    # 2. Per-feature normalized similarities (None when missing on either side).
    feature_sims: dict[str, float | None] = {}
    missing: list[str] = []

    if target.credit_rating is None or candidate.credit_rating is None:
        feature_sims["credit_rating"] = None
        missing.append("credit_rating")
    else:
        notch_diff = abs(
            CREDIT_RATING_RANKS[target.credit_rating]
            - CREDIT_RATING_RANKS[candidate.credit_rating]
        )
        feature_sims["credit_rating"] = max(
            0.0, 1.0 - notch_diff / cfg.rating_notch_scale
        )

    if (
        target.remaining_maturity_years is None
        or candidate.remaining_maturity_years is None
    ):
        feature_sims["remaining_maturity_years"] = None
        missing.append("remaining_maturity_years")
    else:
        t_target = target.remaining_maturity_years
        t_cand = candidate.remaining_maturity_years
        denom = max(t_target, t_cand, cfg.maturity_floor_years)
        feature_sims["remaining_maturity_years"] = max(
            0.0, 1.0 - abs(t_target - t_cand) / denom
        )

    if target.sector is None or candidate.sector is None:
        feature_sims["sector"] = None
        missing.append("sector")
    else:
        feature_sims["sector"] = 1.0 if target.sector == candidate.sector else 0.0

    if target.seniority is None or candidate.seniority is None:
        feature_sims["seniority"] = None
        missing.append("seniority")
    elif target.seniority == candidate.seniority:
        feature_sims["seniority"] = 1.0
    elif SENIORITY_TIERS[target.seniority] == SENIORITY_TIERS[candidate.seniority]:
        feature_sims["seniority"] = cfg.adjacent_seniority_similarity
    else:
        rank_diff = abs(
            SENIORITY_RANKS[target.seniority] - SENIORITY_RANKS[candidate.seniority]
        )
        feature_sims["seniority"] = max(0.0, 1.0 - rank_diff / 3.0)

    if target.instrument_type is None or candidate.instrument_type is None:
        feature_sims["instrument_type"] = None
        missing.append("instrument_type")
    elif target.instrument_type == candidate.instrument_type:
        feature_sims["instrument_type"] = 1.0
    elif (
        INSTRUMENT_TYPE_GROUPS[target.instrument_type]
        == INSTRUMENT_TYPE_GROUPS[candidate.instrument_type]
    ):
        feature_sims["instrument_type"] = cfg.compatible_instrument_type_similarity
    else:
        feature_sims["instrument_type"] = 0.0

    if target.coupon_rate is None or candidate.coupon_rate is None:
        feature_sims["coupon_rate"] = None
        missing.append("coupon_rate")
    else:
        feature_sims["coupon_rate"] = max(
            0.0,
            1.0 - abs(target.coupon_rate - candidate.coupon_rate) / cfg.coupon_rate_scale,
        )

    # 3. Aggregate observed features with explicit coverage tracking.
    total_weight = math.fsum(cfg.feature_weights.values())
    observed_weight = math.fsum(
        cfg.feature_weights[name]
        for name, sim in feature_sims.items()
        if sim is not None
    )
    coverage = observed_weight / total_weight if total_weight > 0.0 else 0.0

    if observed_weight <= 0.0 or coverage < cfg.min_feature_coverage:
        return SimilarityBreakdown(
            is_compatible=False,
            exclusion_reason="insufficient_feature_coverage",
            similarity_score=0.0,
            feature_similarities=feature_sims,
            feature_contributions={name: None for name in FEATURE_NAMES},
            missing_features=tuple(missing),
            feature_coverage=coverage,
            warnings=(
                f"missing_features:{','.join(missing)}" if missing else ()
            ),
        )

    coverage_factor = 1.0 - cfg.missing_feature_penalty * (1.0 - coverage)
    feature_contributions: dict[str, float | None] = {}
    for name in FEATURE_NAMES:
        sim = feature_sims[name]
        if sim is None:
            feature_contributions[name] = None
        else:
            feature_contributions[name] = (
                (cfg.feature_weights[name] / observed_weight) * sim * coverage_factor
            )

    similarity_score = math.fsum(
        contrib for contrib in feature_contributions.values() if contrib is not None
    )
    # Guard against tiny IEEE-754 overshoot beyond [0, 1].
    similarity_score = min(1.0, max(0.0, similarity_score))

    warnings: tuple[str, ...] = (
        (f"missing_features:{','.join(missing)}",) if missing else ()
    )

    return SimilarityBreakdown(
        is_compatible=True,
        exclusion_reason=None,
        similarity_score=similarity_score,
        feature_similarities=feature_sims,
        feature_contributions=feature_contributions,
        missing_features=tuple(missing),
        feature_coverage=coverage,
        warnings=warnings,
    )


def _format_selection_reason(
    target: InstrumentObservation,
    candidate: InstrumentObservation,
    breakdown: SimilarityBreakdown,
) -> str:
    parts: list[str] = [f"similarity={breakdown.similarity_score:.3f}"]
    if breakdown.feature_similarities.get("credit_rating") is not None:
        parts.append(f"rating={target.credit_rating}->{candidate.credit_rating}")
    if breakdown.feature_similarities.get("remaining_maturity_years") is not None:
        parts.append(
            f"maturity={target.remaining_maturity_years:.2f}y->{candidate.remaining_maturity_years:.2f}y"
        )
    if breakdown.feature_similarities.get("sector") is not None:
        sector_rel = "match" if target.sector == candidate.sector else "cross"
        parts.append(f"sector={sector_rel}({candidate.sector})")
    if breakdown.feature_similarities.get("seniority") is not None:
        parts.append(f"seniority={candidate.seniority}")
    if breakdown.missing_features:
        parts.append(f"missing={','.join(breakdown.missing_features)}")
    return "; ".join(parts)


def retrieve_comparables(
    target: InstrumentObservation,
    observations: Iterable[InstrumentObservation],
    *,
    top_k: int = 5,
    min_similarity: float = 0.40,
    similarity_config: SimilarityConfig | None = None,
) -> ComparableRetrievalResult:
    """Retrieve and rank top-K compatible comparable observations in O(N log K) time.

    Duplicate observations sharing the same `instrument_id` are deduplicated by
    retaining the most recent `observation_date` (with deterministic ordering).
    """
    if not isinstance(target, InstrumentObservation):
        raise TypeError(f"target must be an InstrumentObservation, got {type(target).__name__}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}.")
    min_sim = _validate_unit_interval(min_similarity, "min_similarity", allow_zero=False)
    cfg = similarity_config if similarity_config is not None else SimilarityConfig()

    excluded: list[ExcludedObservation] = []
    deduped: dict[str, InstrumentObservation] = {}
    raw_count = 0

    for obs in observations:
        if not isinstance(obs, InstrumentObservation):
            raise TypeError(
                "All items in observations must be InstrumentObservation instances, "
                f"got {type(obs).__name__}."
            )
        raw_count += 1
        if obs.instrument_id == target.instrument_id:
            excluded.append(
                ExcludedObservation(instrument_id=obs.instrument_id, reason="self_exclusion")
            )
            continue

        existing = deduped.get(obs.instrument_id)
        if existing is None:
            deduped[obs.instrument_id] = obs
        else:
            # Keep the fresher observation; if tied on date, keep the existing first one.
            if obs.observation_date > existing.observation_date:
                excluded.append(
                    ExcludedObservation(
                        instrument_id=existing.instrument_id,
                        reason="duplicate_instrument_id",
                    )
                )
                deduped[obs.instrument_id] = obs
            else:
                excluded.append(
                    ExcludedObservation(
                        instrument_id=obs.instrument_id,
                        reason="duplicate_instrument_id",
                    )
                )

    eligible: list[ComparableMatch] = []
    for obs in deduped.values():
        if obs.observed_credit_spread_bps is None:
            excluded.append(
                ExcludedObservation(
                    instrument_id=obs.instrument_id,
                    reason="missing_observed_spread",
                )
            )
            continue

        breakdown = evaluate_similarity(target, obs, config=cfg)
        if not breakdown.is_compatible:
            excluded.append(
                ExcludedObservation(
                    instrument_id=obs.instrument_id,
                    reason=breakdown.exclusion_reason or "incompatible",
                )
            )
            continue

        if breakdown.similarity_score < min_sim:
            excluded.append(
                ExcludedObservation(
                    instrument_id=obs.instrument_id,
                    reason="below_similarity_threshold",
                )
            )
            continue

        eligible.append(
            ComparableMatch(
                observation=obs,
                similarity_score=breakdown.similarity_score,
                feature_similarities=breakdown.feature_similarities,
                feature_contributions=breakdown.feature_contributions,
                missing_features=breakdown.missing_features,
                feature_coverage=breakdown.feature_coverage,
                weight=0.0,
                selection_reason=_format_selection_reason(target, obs, breakdown),
                warnings=breakdown.warnings,
            )
        )

    # O(N log K) selection with deterministic tie-breaking:
    # highest similarity, newest observation_date, lowest instrument_id.
    top_matches = tuple(
        heapq.nsmallest(
            top_k,
            eligible,
            key=lambda m: (
                -m.similarity_score,
                -m.observation.observation_date.toordinal(),
                m.observation.instrument_id,
            ),
        )
    )

    warnings: list[str] = []
    if not top_matches:
        warnings.append("no_comparable_observations_found")
    elif len(top_matches) < top_k:
        warnings.append(
            f"fewer_than_requested_comparables:found_{len(top_matches)}_of_{top_k}"
        )

    if any(m.missing_features for m in top_matches):
        warnings.append("some_comparables_have_missing_features")

    return ComparableRetrievalResult(
        target=target,
        matches=top_matches,
        excluded=tuple(excluded),
        warnings=tuple(warnings),
        candidate_pool_size=raw_count,
    )


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    """Compute the normalized weighted median of `values` using `weights`.

    Negative or non-finite values/weights and zero total weight are rejected.
    Zero-weight entries do not affect the median. When cumulative normalized
    weight hits `0.5` exactly (within floating-point tolerance), returns the
    midpoint between the two adjacent sorted values, matching the standard
    even-N unweighted median.
    """
    if len(values) != len(weights):
        raise ValueError(
            f"values ({len(values)}) and weights ({len(weights)}) must have equal length."
        )
    if not values:
        raise ValueError("values and weights must be non-empty.")

    positive_pairs: list[tuple[float, float]] = []
    for idx, (val, w) in enumerate(zip(values, weights)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"value at index {idx} must be numeric.")
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise TypeError(f"weight at index {idx} must be numeric.")
        v_f = float(val)
        w_f = float(w)
        if not math.isfinite(v_f):
            raise ValueError(f"value at index {idx} must be finite, got {val!r}.")
        if not math.isfinite(w_f) or w_f < 0.0:
            raise ValueError(f"weight at index {idx} must be finite and >= 0, got {w!r}.")
        if w_f > 0.0:
            positive_pairs.append((v_f, w_f))

    if not positive_pairs:
        raise ValueError("Total positive weight must be strictly greater than zero.")

    total_w = math.fsum(w for _, w in positive_pairs)
    if not math.isfinite(total_w) or total_w <= 0.0:
        raise ValueError("Total positive weight must be finite and strictly positive.")

    sorted_pairs = sorted(positive_pairs, key=lambda pair: pair[0])
    cum_w = 0.0
    tol = 1e-12
    for idx, (val, raw_w) in enumerate(sorted_pairs):
        cum_w += raw_w / total_w
        if abs(cum_w - 0.5) <= tol:
            if idx + 1 < len(sorted_pairs):
                return 0.5 * (val + sorted_pairs[idx + 1][0])
            return val
        if cum_w > 0.5 + tol:
            return val

    return sorted_pairs[-1][0]


def _apply_issuer_weight_cap(
    matches: Sequence[ComparableMatch],
    pre_cap_weights: Sequence[float],
    max_issuer_weight: float | None,
) -> tuple[list[float], tuple[str, ...]]:
    """Redistribute weights via iterative proportional water-filling when an issuer exceeds cap.

    Preserves relative weights within each issuer and among uncapped issuers,
    and guarantees sum(weights) == 1.0. If `distinct_issuers * max_issuer_weight < 1.0`,
    relaxes the effective cap to `1.0 / distinct_issuers` and emits an explicit warning.
    """
    if max_issuer_weight is None or not matches:
        return list(pre_cap_weights), ()

    n_issuers = len({m.observation.issuer_id for m in matches})
    effective_cap = max(max_issuer_weight, 1.0 / n_issuers)
    cap_warnings: list[str] = []
    if effective_cap > max_issuer_weight + 1e-12:
        cap_warnings.append(
            f"issuer_cap_relaxed_due_to_few_issuers:requested_{max_issuer_weight:.3f}_effective_{effective_cap:.3f}"
        )

    weights = list(pre_cap_weights)
    capped_issuers: set[str] = set()
    was_capped = False

    while True:
        issuer_totals: dict[str, float] = {}
        for m, w in zip(matches, weights):
            iid = m.observation.issuer_id
            issuer_totals[iid] = issuer_totals.get(iid, 0.0) + w

        newly_capped = [
            iid
            for iid, total in issuer_totals.items()
            if iid not in capped_issuers and total > effective_cap + 1e-12
        ]
        if not newly_capped:
            break

        was_capped = True
        for iid in newly_capped:
            scale = effective_cap / issuer_totals[iid]
            for idx, m in enumerate(matches):
                if m.observation.issuer_id == iid:
                    weights[idx] *= scale
            capped_issuers.add(iid)

        capped_budget = len(capped_issuers) * effective_cap
        remaining_budget = max(0.0, 1.0 - capped_budget)
        uncapped_total = math.fsum(
            w
            for m, w in zip(matches, weights)
            if m.observation.issuer_id not in capped_issuers
        )
        if uncapped_total > 0.0:
            rescale = remaining_budget / uncapped_total
            for idx, m in enumerate(matches):
                if m.observation.issuer_id not in capped_issuers:
                    weights[idx] *= rescale

    total_after = math.fsum(weights)
    if total_after > 0.0:
        weights = [w / total_after for w in weights]

    if was_capped:
        cap_warnings.append(f"issuer_weight_capped_at:{effective_cap:.3f}")

    return weights, tuple(cap_warnings)


def _compute_concentration_metrics(
    weighted_matches: Sequence[ComparableMatch],
    cfg: EstimatorConfig,
) -> ConcentrationMetrics:
    """Compute observation-level, issuer-level, and effective-sample-size metrics."""
    issuer_weights: dict[str, float] = {}
    for m in weighted_matches:
        iid = m.observation.issuer_id
        issuer_weights[iid] = issuer_weights.get(iid, 0.0) + m.weight

    largest_obs_weight = max(m.weight for m in weighted_matches)
    largest_issuer_id, largest_issuer_weight = max(
        issuer_weights.items(),
        key=lambda kv: (kv[1], kv[0]),
    )
    sum_w_sq = math.fsum(m.weight * m.weight for m in weighted_matches)
    effective_sample_size = (1.0 / sum_w_sq) if sum_w_sq > 0.0 else 0.0
    distinct_issuers = len(issuer_weights)

    conc_warnings: list[str] = []
    if distinct_issuers == 1 and len(weighted_matches) > 1:
        conc_warnings.append("single_issuer_concentration")
    if largest_issuer_weight > cfg.concentration_warning_issuer_weight + 1e-12:
        conc_warnings.append(
            f"high_issuer_concentration:{largest_issuer_id}:{largest_issuer_weight:.3f}"
        )
    if largest_obs_weight > cfg.concentration_warning_observation_weight + 1e-12:
        conc_warnings.append(f"high_observation_concentration:{largest_obs_weight:.3f}")
    if effective_sample_size < cfg.min_effective_sample_size - 1e-12:
        conc_warnings.append(f"low_effective_sample_size:{effective_sample_size:.3f}")

    return ConcentrationMetrics(
        largest_observation_weight=largest_obs_weight,
        largest_issuer_weight=largest_issuer_weight,
        largest_issuer_id=largest_issuer_id,
        effective_sample_size=effective_sample_size,
        distinct_issuers=distinct_issuers,
        issuer_weights=issuer_weights,
        is_concentrated=bool(conc_warnings),
        warnings=tuple(conc_warnings),
    )


def _compute_outlier_diagnostics(
    weighted_matches: Sequence[ComparableMatch],
    median_spread: float,
    weighted_mad: float,
    cfg: EstimatorConfig,
) -> tuple[tuple[OutlierDiagnostic, ...], float, tuple[str, ...]]:
    """Flag unusual spread observations using weighted median and weighted MAD.

    Flagged observations are never automatically removed so genuine distressed
    market risk remains visible.
    """
    scale = max(weighted_mad, cfg.outlier_mad_floor_bps)
    denom = 1.4826 * scale

    diagnostics: list[OutlierDiagnostic] = []
    for m in weighted_matches:
        spread = float(m.observation.observed_credit_spread_bps)  # type: ignore[arg-type]
        deviation = abs(spread - median_spread)
        robust_z = deviation / denom
        is_outlier = robust_z >= cfg.outlier_z_threshold
        if not is_outlier:
            direction = "normal"
        elif spread > median_spread:
            direction = "high"
        else:
            direction = "low"

        diagnostics.append(
            OutlierDiagnostic(
                instrument_id=m.observation.instrument_id,
                issuer_id=m.observation.issuer_id,
                observed_credit_spread_bps=spread,
                weight=m.weight,
                deviation_bps=deviation,
                robust_z_score=robust_z,
                is_outlier=is_outlier,
                direction=direction,
            )
        )

    outlier_count = sum(1 for d in diagnostics if d.is_outlier)
    outlier_weight_fraction = math.fsum(d.weight for d in diagnostics if d.is_outlier)

    outlier_warnings: list[str] = []
    if outlier_count > 0:
        outlier_warnings.append(f"outliers_detected:{outlier_count}")

    rel_dispersion = weighted_mad / max(median_spread, 1.0)
    if (
        outlier_weight_fraction >= cfg.majority_outlier_weight_threshold - 1e-12
        or weighted_mad >= cfg.high_dispersion_bps
        or rel_dispersion >= cfg.high_relative_dispersion
    ):
        outlier_warnings.append("potential_majority_outlier_or_bimodal_regime")

    return tuple(diagnostics), outlier_weight_fraction, tuple(outlier_warnings)


def _estimate_from_retrieved(
    target_instrument_id: str,
    retrieved_matches: Sequence[ComparableMatch],
    base_excluded: Sequence[ExcludedObservation],
    base_warnings: Sequence[str],
    cfg: EstimatorConfig,
) -> SpreadEstimateResult:
    valid_matches: list[tuple[ComparableMatch, float]] = []
    extra_excluded: list[ExcludedObservation] = list(base_excluded)
    for match in retrieved_matches:
        spread = match.observation.observed_credit_spread_bps
        raw_weight = match.similarity_score ** cfg.weight_power
        if spread is None or not math.isfinite(spread):
            extra_excluded.append(
                ExcludedObservation(
                    instrument_id=match.observation.instrument_id,
                    reason="invalid_spread",
                )
            )
            continue
        if not math.isfinite(raw_weight) or raw_weight <= 0.0:
            extra_excluded.append(
                ExcludedObservation(
                    instrument_id=match.observation.instrument_id,
                    reason="invalid_or_zero_weight",
                )
            )
            continue
        valid_matches.append((match, raw_weight))

    sample_size = len(valid_matches)
    total_raw_weight = math.fsum(w for _, w in valid_matches)

    if sample_size < cfg.min_comparables or total_raw_weight <= 0.0:
        reason = (
            f"insufficient_comparables:found_{sample_size}_required_{cfg.min_comparables}"
            if sample_size < cfg.min_comparables
            else "zero_total_weight"
        )
        zeroed_matches = tuple(
            replace(m, weight=0.0, pre_cap_weight=0.0) for m, _ in valid_matches
        )
        return SpreadEstimateResult(
            target_instrument_id=target_instrument_id,
            is_sufficient=False,
            status="insufficient_data",
            estimated_spread_bps=None,
            weighted_dispersion_bps=None,
            sample_size=sample_size,
            total_raw_weight=total_raw_weight,
            comparables=zeroed_matches,
            excluded=tuple(extra_excluded),
            warnings=tuple(base_warnings) + (reason,),
            insufficiency_reason=reason,
            concentration=None,
            outlier_diagnostics=(),
            outlier_weight_fraction=0.0,
        )

    ordered_matches = [m for m, _ in valid_matches]
    pre_cap_weights = [raw_w / total_raw_weight for _, raw_w in valid_matches]
    post_cap_weights, cap_warnings = _apply_issuer_weight_cap(
        ordered_matches,
        pre_cap_weights,
        cfg.max_issuer_weight,
    )

    weighted_matches = tuple(
        replace(m, weight=w_post, pre_cap_weight=w_pre)
        for m, w_pre, w_post in zip(ordered_matches, pre_cap_weights, post_cap_weights)
    )
    spreads = [
        float(m.observation.observed_credit_spread_bps)  # type: ignore[arg-type]
        for m in weighted_matches
    ]
    norm_weights = [m.weight for m in weighted_matches]

    median_spread = weighted_median(spreads, norm_weights)
    abs_deviations = [abs(s - median_spread) for s in spreads]
    weighted_mad = weighted_median(abs_deviations, norm_weights)

    concentration = _compute_concentration_metrics(weighted_matches, cfg)
    outlier_diags, outlier_wt_frac, outlier_warnings = _compute_outlier_diagnostics(
        weighted_matches,
        median_spread,
        weighted_mad,
        cfg,
    )

    warnings: list[str] = list(base_warnings)
    if sample_size < 3:
        warnings.append(f"low_sample_size:{sample_size}")
    warnings.extend(cap_warnings)
    warnings.extend(concentration.warnings)
    warnings.extend(outlier_warnings)

    # Deduplicate warnings while preserving order.
    deduped_warnings = tuple(dict.fromkeys(warnings))

    return SpreadEstimateResult(
        target_instrument_id=target_instrument_id,
        is_sufficient=True,
        status="sufficient",
        estimated_spread_bps=median_spread,
        weighted_dispersion_bps=weighted_mad,
        sample_size=sample_size,
        total_raw_weight=total_raw_weight,
        comparables=weighted_matches,
        excluded=tuple(extra_excluded),
        warnings=deduped_warnings,
        insufficiency_reason=None,
        concentration=concentration,
        outlier_diagnostics=outlier_diags,
        outlier_weight_fraction=outlier_wt_frac,
    )


def estimate_comparable_spread(
    target: InstrumentObservation,
    observations: Iterable[InstrumentObservation],
    *,
    config: EstimatorConfig | None = None,
) -> SpreadEstimateResult:
    """Estimate a target instrument's credit spread via similarity-weighted median."""
    cfg = config if config is not None else EstimatorConfig()
    retrieval = retrieve_comparables(
        target,
        observations,
        top_k=cfg.top_k,
        min_similarity=cfg.min_similarity,
        similarity_config=cfg.similarity_config,
    )
    return _estimate_from_retrieved(
        target.instrument_id,
        retrieval.matches,
        retrieval.excluded,
        retrieval.warnings,
        cfg,
    )


def analyze_top_k_sensitivity(
    target: InstrumentObservation,
    observations: Iterable[InstrumentObservation],
    *,
    k_values: Sequence[int] = (3, 5, 10, 20),
    config: EstimatorConfig | None = None,
) -> TopKSensitivityResult:
    """Evaluate spread estimates across K values where sufficient comparables exist."""
    if not k_values:
        raise ValueError("k_values must be non-empty.")
    cleaned_ks: list[int] = []
    for k in k_values:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Each value in k_values must be an int >= 1, got {k!r}.")
        cleaned_ks.append(k)
    sorted_ks = tuple(sorted(set(cleaned_ks)))

    cfg = config if config is not None else EstimatorConfig()
    max_k = sorted_ks[-1]
    retrieval = retrieve_comparables(
        target,
        observations,
        top_k=max_k,
        min_similarity=cfg.min_similarity,
        similarity_config=cfg.similarity_config,
    )
    eligible_pool = retrieval.matches
    eligible_count = len(eligible_pool)

    points: list[TopKSensitivityPoint] = []
    for k in sorted_ks:
        if eligible_count < k:
            points.append(
                TopKSensitivityPoint(
                    k=k,
                    is_evaluated=False,
                    is_sufficient=False,
                    sample_size=eligible_count,
                    estimated_spread_bps=None,
                    weighted_dispersion_bps=None,
                    effective_sample_size=None,
                    status="insufficient_comparables_for_k",
                    note=f"only_{eligible_count}_eligible_comparables_available",
                )
            )
            continue

        sub_result = _estimate_from_retrieved(
            target.instrument_id,
            eligible_pool[:k],
            retrieval.excluded,
            (),
            replace(cfg, top_k=k),
        )
        points.append(
            TopKSensitivityPoint(
                k=k,
                is_evaluated=True,
                is_sufficient=sub_result.is_sufficient,
                sample_size=sub_result.sample_size,
                estimated_spread_bps=sub_result.estimated_spread_bps,
                weighted_dispersion_bps=sub_result.weighted_dispersion_bps,
                effective_sample_size=(
                    sub_result.concentration.effective_sample_size
                    if sub_result.concentration is not None
                    else None
                ),
                status=sub_result.status,
                note="; ".join(sub_result.warnings) if sub_result.warnings else None,
            )
        )

    evaluated_points = [
        p for p in points if p.is_evaluated and p.estimated_spread_bps is not None
    ]
    evaluated_ks = tuple(p.k for p in evaluated_points)
    spreads = [float(p.estimated_spread_bps) for p in evaluated_points]  # type: ignore[arg-type]

    if len(spreads) >= 2:
        spread_range_bps: float | None = max(spreads) - min(spreads)
        step_changes: dict[tuple[int, int], float] = {
            (k1, k2): abs(s2 - s1)
            for k1, k2, s1, s2 in zip(
                evaluated_ks, evaluated_ks[1:], spreads, spreads[1:]
            )
        }
        max_step_change_bps: float | None = max(step_changes.values())
    elif len(spreads) == 1:
        spread_range_bps = 0.0
        step_changes = {}
        max_step_change_bps = 0.0
    else:
        spread_range_bps = None
        step_changes = {}
        max_step_change_bps = None

    return TopKSensitivityResult(
        target_instrument_id=target.instrument_id,
        eligible_pool_size=eligible_count,
        points=tuple(points),
        evaluated_ks=evaluated_ks,
        spread_range_bps=spread_range_bps,
        max_step_change_bps=max_step_change_bps,
        step_changes_bps=step_changes,
        reliability_disclaimer=(
            "Stability across K values reflects local comparable-pool consistency "
            "only and does not establish valuation accuracy or calibrated coverage."
        ),
    )
