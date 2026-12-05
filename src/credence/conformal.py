"""Split conformal prediction intervals for Phase 2 comparable credit spreads.

Methodological Specification
----------------------------
- **Prediction Target**: Observed credit spread `Y >= 0` (in basis points) of
  an illiquid target bond `X`, estimated via the Phase 2 similarity-weighted
  median `mu_hat(X; D_ref)` computed over a fixed reference pool `D_ref`.
- **Strict Data Separation**: The dataset is partitioned into three strictly
  disjoint sets by `instrument_id`:
  1. `reference_pool (D_ref)`: Comparable instruments used by the estimator.
  2. `calibration_set (D_cal)`: Held-out observations used exclusively to
     compute out-of-sample nonconformity scores. Never included in `D_ref`.
  3. `test_set (D_test)`: Independent observations used only for empirical
     coverage and interval-width evaluation. Never reused from `D_cal` or `D_ref`.
- **Nonconformity Score**:
      R_i = |y_i - mu_hat(x_i; D_ref)|
- **Finite-Sample Conformal Quantile**:
  Given `n` usable calibration scores sorted ascending `R_(1) <= ... <= R_(n)`
  and nominal coverage `1 - alpha` (e.g., `0.90` or `0.95`), the finite-sample
  rank is:
      k = ceil((n + 1) * (1 - alpha))
  When `k <= n`, `q_{1-alpha} = R_(k)` (0-indexed `k - 1`). When `k > n`, no
  finite bounded quantile exists and the calibrator reports insufficient
  calibration data rather than extrapolating.
- **Interval Construction**:
      raw_lower = mu_hat(X) - q_{1-alpha}
      lower     = max(0.0, raw_lower)   # credit spreads are non-negative
      upper     = mu_hat(X) + q_{1-alpha}
- **Guarantee & Scope**:
  Under exchangeability of `(D_cal, (X_new, Y_new))` conditional on the fixed
  `D_ref`, split conformal guarantees **marginal coverage**:
      P(Y_new in C_{1-alpha}(X_new)) >= 1 - alpha
  It does **not** guarantee conditional coverage for every individual sector,
  rating, or maturity bucket, nor coverage under distribution shift or in
  real market data when calibrated on synthetic data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
from typing import Iterable, Sequence

import numpy as np

from credence.comparables import EstimatorConfig, estimate_comparable_spread
from credence.schemas import (
    CalibrationResidual,
    ConformalCalibrator,
    ConformalEvaluationReport,
    ConformalLevelEvaluation,
    ConformalLevelSummary,
    ConformalPredictionResult,
    ExcludedObservation,
    InstrumentObservation,
    PredictionInterval,
)


@dataclass(frozen=True)
class ConformalConfig:
    """Configuration for split conformal calibration and interval construction."""

    coverage_levels: tuple[float, ...] = (0.90, 0.95)
    min_calibration_size: int = 20
    estimator_config: EstimatorConfig = field(default_factory=EstimatorConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.coverage_levels, (tuple, list)) or not self.coverage_levels:
            raise ValueError("coverage_levels must be a non-empty tuple or list of floats.")

        cleaned_levels: list[float] = []
        for lvl in self.coverage_levels:
            if isinstance(lvl, bool) or not isinstance(lvl, (int, float)):
                raise TypeError(
                    f"Each coverage level must be a real number, got {type(lvl).__name__}."
                )
            lvl_f = float(lvl)
            if not math.isfinite(lvl_f) or not (0.0 < lvl_f < 1.0):
                raise ValueError(
                    f"Each coverage level must be finite and in (0, 1), got {lvl!r}."
                )
            cleaned_levels.append(lvl_f)

        if len(set(cleaned_levels)) != len(cleaned_levels):
            raise ValueError("coverage_levels must not contain duplicate values.")

        if (
            isinstance(self.min_calibration_size, bool)
            or not isinstance(self.min_calibration_size, int)
            or self.min_calibration_size < 1
        ):
            raise ValueError(
                f"min_calibration_size must be an integer >= 1, got {self.min_calibration_size!r}."
            )
        if not isinstance(self.estimator_config, EstimatorConfig):
            raise TypeError("estimator_config must be an EstimatorConfig instance.")

        object.__setattr__(self, "coverage_levels", tuple(sorted(cleaned_levels)))


def compute_finite_sample_conformal_quantile(
    scores: Sequence[float],
    coverage_level: float,
) -> tuple[int, float]:
    """Compute `(k, R_(k))` where `k = ceil((n + 1) * coverage_level)` (1-based).

    Uses exact `Decimal` arithmetic for `(n + 1) * coverage_level` so decimal
    levels like `0.90` and `0.95` never suffer IEEE-754 ceiling overshoot.
    """
    if isinstance(coverage_level, bool) or not isinstance(coverage_level, (int, float)):
        raise TypeError(
            f"coverage_level must be a real number, got {type(coverage_level).__name__}."
        )
    level_f = float(coverage_level)
    if not math.isfinite(level_f) or not (0.0 < level_f < 1.0):
        raise ValueError(
            f"coverage_level must be finite and strictly in (0, 1), got {coverage_level!r}."
        )

    if not isinstance(scores, (tuple, list)):
        scores_seq = list(scores)
    else:
        scores_seq = list(scores)

    n = len(scores_seq)
    if n == 0:
        raise ValueError("scores must be non-empty.")

    cleaned_scores: list[float] = []
    for idx, val in enumerate(scores_seq):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"score at index {idx} must be numeric.")
        val_f = float(val)
        if not math.isfinite(val_f) or val_f < 0.0:
            raise ValueError(
                f"score at index {idx} must be finite and >= 0, got {val!r}."
            )
        cleaned_scores.append(val_f)

    level_dec = Decimal(str(level_f))
    k = math.ceil(Decimal(n + 1) * level_dec)
    if k > n:
        alpha_dec = Decimal("1") - level_dec
        min_n = math.ceil(level_dec / alpha_dec)
        raise ValueError(
            f"Insufficient calibration samples n={n} for coverage_level={level_f}: "
            f"finite-sample rank k={k} exceeds n (requires n >= {min_n})."
        )

    sorted_scores = sorted(cleaned_scores)
    return k, sorted_scores[k - 1]


def _validate_observation_collection(
    observations: Iterable[InstrumentObservation],
    name: str,
) -> tuple[InstrumentObservation, ...]:
    items: list[InstrumentObservation] = []
    for obs in observations:
        if not isinstance(obs, InstrumentObservation):
            raise TypeError(
                f"All items in {name} must be InstrumentObservation instances, "
                f"got {type(obs).__name__}."
            )
        items.append(obs)
    return tuple(items)


def split_observations(
    observations: Iterable[InstrumentObservation],
    *,
    reference_fraction: float = 0.50,
    calibration_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[
    tuple[InstrumentObservation, ...],
    tuple[InstrumentObservation, ...],
    tuple[InstrumentObservation, ...],
]:
    """Deterministically partition observations into disjoint `(reference, calibration, test)` sets.

    Duplicate `instrument_id` entries are deduplicated first (keeping the latest
    `observation_date`) so no instrument identifier can ever appear in more than
    one split.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}.")
    for fname, fval in (
        ("reference_fraction", reference_fraction),
        ("calibration_fraction", calibration_fraction),
    ):
        if isinstance(fval, bool) or not isinstance(fval, (int, float)):
            raise TypeError(f"{fname} must be a real number, got {type(fval).__name__}.")
        if not math.isfinite(float(fval)) or float(fval) <= 0.0:
            raise ValueError(f"{fname} must be finite and > 0, got {fval!r}.")

    if float(reference_fraction) + float(calibration_fraction) >= 1.0:
        raise ValueError(
            "reference_fraction + calibration_fraction must be strictly < 1.0 "
            "to leave a non-empty test split."
        )

    raw_items = _validate_observation_collection(observations, "observations")
    deduped_map: dict[str, InstrumentObservation] = {}
    for obs in raw_items:
        existing = deduped_map.get(obs.instrument_id)
        if existing is None or obs.observation_date > existing.observation_date:
            deduped_map[obs.instrument_id] = obs

    # Canonical order before permutation guarantees seed reproducibility regardless of input order.
    unique_obs = [deduped_map[k] for k in sorted(deduped_map.keys())]
    n_total = len(unique_obs)
    if n_total < 3:
        raise ValueError(
            f"At least 3 unique observations are required for a 3-way split, got {n_total}."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)

    n_ref = max(1, int(round(n_total * float(reference_fraction))))
    n_cal = max(1, int(round(n_total * float(calibration_fraction))))
    if n_ref + n_cal >= n_total:
        # Preserve at least 1 observation for the test split.
        excess = (n_ref + n_cal) - (n_total - 1)
        reduce_ref = min(excess, max(0, n_ref - 1))
        n_ref -= reduce_ref
        excess -= reduce_ref
        if excess > 0:
            n_cal = max(1, n_cal - excess)

    ref_pool = tuple(unique_obs[int(i)] for i in perm[:n_ref])
    cal_set = tuple(unique_obs[int(i)] for i in perm[n_ref : n_ref + n_cal])
    test_set = tuple(unique_obs[int(i)] for i in perm[n_ref + n_cal :])
    return ref_pool, cal_set, test_set


def calibrate_conformal_predictor(
    reference_pool: Iterable[InstrumentObservation],
    calibration_observations: Iterable[InstrumentObservation],
    *,
    config: ConformalConfig | None = None,
) -> ConformalCalibrator:
    """Fit a split conformal calibrator strictly on held-out calibration data.

    `reference_pool` and `calibration_observations` must have completely disjoint
    `instrument_id`s so calibration residuals never leak into comparable retrieval.
    """
    cfg = config if config is not None else ConformalConfig()
    if not isinstance(cfg, ConformalConfig):
        raise TypeError("config must be a ConformalConfig instance.")

    ref_tuple = _validate_observation_collection(reference_pool, "reference_pool")
    cal_tuple = _validate_observation_collection(
        calibration_observations, "calibration_observations"
    )
    if not ref_tuple:
        raise ValueError("reference_pool must not be empty.")

    ref_ids = frozenset(obs.instrument_id for obs in ref_tuple)
    cal_id_list = [obs.instrument_id for obs in cal_tuple]
    if len(set(cal_id_list)) != len(cal_id_list):
        raise ValueError("calibration_observations must not contain duplicate instrument_id values.")
    cal_ids = frozenset(cal_id_list)

    overlap = ref_ids & cal_ids
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            "Calibration observations must be strictly disjoint from reference_pool "
            f"to prevent data leakage; overlapping instrument_ids: {sample}."
        )

    residuals: list[CalibrationResidual] = []
    skipped: list[ExcludedObservation] = []

    for cal_obs in cal_tuple:
        if cal_obs.observed_credit_spread_bps is None:
            skipped.append(
                ExcludedObservation(
                    instrument_id=cal_obs.instrument_id,
                    reason="missing_observed_spread",
                )
            )
            continue

        est = estimate_comparable_spread(
            cal_obs,
            ref_tuple,
            config=cfg.estimator_config,
        )
        if not est.is_sufficient or est.estimated_spread_bps is None:
            skipped.append(
                ExcludedObservation(
                    instrument_id=cal_obs.instrument_id,
                    reason=est.insufficiency_reason or "insufficient_comparables",
                )
            )
            continue

        score = abs(cal_obs.observed_credit_spread_bps - est.estimated_spread_bps)
        residuals.append(
            CalibrationResidual(
                instrument_id=cal_obs.instrument_id,
                observed_spread_bps=cal_obs.observed_credit_spread_bps,
                predicted_spread_bps=est.estimated_spread_bps,
                nonconformity_score_bps=score,
                comparable_sample_size=est.sample_size,
                weighted_dispersion_bps=est.weighted_dispersion_bps,
            )
        )

    scores = tuple(r.nonconformity_score_bps for r in residuals)
    n_cal = len(scores)

    level_summaries: dict[float, ConformalLevelSummary] = {}
    warnings: list[str] = []

    if skipped:
        warnings.append(f"skipped_calibration_observations:{len(skipped)}")

    for level in cfg.coverage_levels:
        alpha = float(Decimal("1") - Decimal(str(level)))
        if n_cal == 0:
            reason = "no_usable_calibration_residuals"
            level_summaries[level] = ConformalLevelSummary(
                coverage_level=level,
                alpha=alpha,
                is_sufficient=False,
                quantile_index_1_based=None,
                conformal_quantile_bps=None,
                insufficiency_reason=reason,
            )
            warnings.append(f"insufficient_calibration_data:{level:.2f}:{reason}")
            continue

        level_dec = Decimal(str(level))
        k = math.ceil(Decimal(n_cal + 1) * level_dec)
        if k > n_cal:
            min_n = math.ceil(level_dec / (Decimal("1") - level_dec))
            reason = (
                f"insufficient_calibration_samples_for_finite_sample_level:"
                f"n={n_cal}_requires_n>={min_n}"
            )
            level_summaries[level] = ConformalLevelSummary(
                coverage_level=level,
                alpha=alpha,
                is_sufficient=False,
                quantile_index_1_based=None,
                conformal_quantile_bps=None,
                insufficiency_reason=reason,
            )
            warnings.append(f"insufficient_calibration_data:{level:.2f}:{reason}")
            continue

        if n_cal < cfg.min_calibration_size:
            reason = (
                f"below_min_calibration_size:n={n_cal}_required={cfg.min_calibration_size}"
            )
            level_summaries[level] = ConformalLevelSummary(
                coverage_level=level,
                alpha=alpha,
                is_sufficient=False,
                quantile_index_1_based=None,
                conformal_quantile_bps=None,
                insufficiency_reason=reason,
            )
            warnings.append(f"insufficient_calibration_data:{level:.2f}:{reason}")
            continue

        k_idx, q_val = compute_finite_sample_conformal_quantile(scores, level)
        level_summaries[level] = ConformalLevelSummary(
            coverage_level=level,
            alpha=alpha,
            is_sufficient=True,
            quantile_index_1_based=k_idx,
            conformal_quantile_bps=q_val,
            insufficiency_reason=None,
        )

    return ConformalCalibrator(
        reference_instrument_ids=ref_ids,
        calibration_instrument_ids=cal_ids,
        calibration_sample_size=n_cal,
        min_calibration_size=cfg.min_calibration_size,
        nonconformity_scores_bps=scores,
        calibration_residuals=tuple(residuals),
        skipped_calibration=tuple(skipped),
        level_summaries=level_summaries,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def predict_conformal_interval(
    target: InstrumentObservation,
    reference_pool: Iterable[InstrumentObservation],
    calibrator: ConformalCalibrator,
    *,
    config: ConformalConfig | None = None,
) -> ConformalPredictionResult:
    """Produce Phase 2 spread estimate plus distinct Phase 3 conformal intervals."""
    if not isinstance(target, InstrumentObservation):
        raise TypeError(f"target must be an InstrumentObservation, got {type(target).__name__}.")
    if not isinstance(calibrator, ConformalCalibrator):
        raise TypeError(
            f"calibrator must be a ConformalCalibrator, got {type(calibrator).__name__}."
        )
    cfg = config if config is not None else ConformalConfig()
    if not isinstance(cfg, ConformalConfig):
        raise TypeError("config must be a ConformalConfig instance.")

    ref_tuple = _validate_observation_collection(reference_pool, "reference_pool")
    ref_ids = frozenset(obs.instrument_id for obs in ref_tuple)
    if ref_ids != calibrator.reference_instrument_ids:
        raise ValueError(
            "reference_pool instrument_ids do not match the fixed reference pool "
            "used during conformal calibration."
        )
    if target.instrument_id in calibrator.calibration_instrument_ids:
        raise ValueError(
            f"Target instrument {target.instrument_id!r} belongs to the calibration set; "
            "calibration observations must not be reused as independent test targets."
        )

    point_res = estimate_comparable_spread(
        target,
        ref_tuple,
        config=cfg.estimator_config,
    )

    if not point_res.is_sufficient or point_res.estimated_spread_bps is None:
        return ConformalPredictionResult(
            target_instrument_id=target.instrument_id,
            is_predicted=False,
            status="insufficient_comparables",
            point_estimate_bps=None,
            weighted_dispersion_bps=None,
            intervals={},
            point_result=point_res,
            warnings=point_res.warnings,
            abstention_reason=point_res.insufficiency_reason or "insufficient_comparables",
        )

    if not calibrator.is_calibrated:
        combined_warnings = tuple(dict.fromkeys(point_res.warnings + calibrator.warnings))
        return ConformalPredictionResult(
            target_instrument_id=target.instrument_id,
            is_predicted=False,
            status="insufficient_calibration_data",
            point_estimate_bps=point_res.estimated_spread_bps,
            weighted_dispersion_bps=point_res.weighted_dispersion_bps,
            intervals={},
            point_result=point_res,
            warnings=combined_warnings,
            abstention_reason="no_calibrated_conformal_levels",
        )

    intervals: dict[float, PredictionInterval] = {}
    warnings = list(point_res.warnings)
    for level, summary in calibrator.level_summaries.items():
        if not summary.is_sufficient or summary.conformal_quantile_bps is None:
            if summary.insufficiency_reason:
                warnings.append(f"uncalibrated_level:{level:.2f}:{summary.insufficiency_reason}")
            continue
        q = summary.conformal_quantile_bps
        raw_lower = point_res.estimated_spread_bps - q
        lower = max(0.0, raw_lower)
        upper = point_res.estimated_spread_bps + q
        intervals[level] = PredictionInterval(
            coverage_level=level,
            alpha=summary.alpha,
            lower_bps=lower,
            raw_lower_bps=raw_lower,
            upper_bps=upper,
            width_bps=upper - lower,
            conformal_quantile_bps=q,
            calibration_sample_size=calibrator.calibration_sample_size,
        )

    return ConformalPredictionResult(
        target_instrument_id=target.instrument_id,
        is_predicted=True,
        status="predicted",
        point_estimate_bps=point_res.estimated_spread_bps,
        weighted_dispersion_bps=point_res.weighted_dispersion_bps,
        intervals=intervals,
        point_result=point_res,
        warnings=tuple(dict.fromkeys(warnings)),
        abstention_reason=None,
    )


def evaluate_conformal_coverage(
    test_observations: Iterable[InstrumentObservation],
    reference_pool: Iterable[InstrumentObservation],
    calibrator: ConformalCalibrator,
    *,
    config: ConformalConfig | None = None,
) -> ConformalEvaluationReport:
    """Evaluate empirical coverage and interval width on a strictly disjoint test set."""
    if not isinstance(calibrator, ConformalCalibrator):
        raise TypeError(
            f"calibrator must be a ConformalCalibrator, got {type(calibrator).__name__}."
        )
    cfg = config if config is not None else ConformalConfig()
    if not isinstance(cfg, ConformalConfig):
        raise TypeError("config must be a ConformalConfig instance.")

    ref_tuple = _validate_observation_collection(reference_pool, "reference_pool")
    test_tuple = _validate_observation_collection(test_observations, "test_observations")

    test_id_list = [obs.instrument_id for obs in test_tuple]
    if len(set(test_id_list)) != len(test_id_list):
        raise ValueError("test_observations must not contain duplicate instrument_id values.")
    test_ids = frozenset(test_id_list)

    cal_overlap = test_ids & calibrator.calibration_instrument_ids
    if cal_overlap:
        raise ValueError(
            "Calibration observations must not be reused as independent test observations; "
            f"overlapping instrument_ids: {sorted(cal_overlap)[:5]}."
        )
    ref_overlap = test_ids & calibrator.reference_instrument_ids
    if ref_overlap:
        raise ValueError(
            "Reference-pool observations must not be reused as independent test observations; "
            f"overlapping instrument_ids: {sorted(ref_overlap)[:5]}."
        )

    skipped_test: list[ExcludedObservation] = []
    covered_counts: dict[float, int] = {lvl: 0 for lvl in calibrator.level_summaries}
    widths_by_level: dict[float, list[float]] = {lvl: [] for lvl in calibrator.level_summaries}
    evaluated_counts: dict[float, int] = {lvl: 0 for lvl in calibrator.level_summaries}

    overall_evaluated = 0
    for test_obs in test_tuple:
        if test_obs.observed_credit_spread_bps is None:
            skipped_test.append(
                ExcludedObservation(
                    instrument_id=test_obs.instrument_id,
                    reason="missing_observed_spread",
                )
            )
            continue

        pred = predict_conformal_interval(
            test_obs,
            ref_tuple,
            calibrator,
            config=cfg,
        )
        if not pred.is_predicted:
            skipped_test.append(
                ExcludedObservation(
                    instrument_id=test_obs.instrument_id,
                    reason=pred.abstention_reason or pred.status,
                )
            )
            continue

        overall_evaluated += 1
        y_true = test_obs.observed_credit_spread_bps
        for lvl, interval in pred.intervals.items():
            evaluated_counts[lvl] += 1
            widths_by_level[lvl].append(interval.width_bps)
            if interval.lower_bps <= y_true <= interval.upper_bps:
                covered_counts[lvl] += 1

    level_evaluations: dict[float, ConformalLevelEvaluation] = {}
    for lvl, summary in calibrator.level_summaries.items():
        eval_n = evaluated_counts[lvl]
        cov_n = covered_counts[lvl]
        widths = widths_by_level[lvl]
        if summary.is_sufficient and eval_n > 0:
            emp_cov: float | None = cov_n / eval_n
            avg_w: float | None = math.fsum(widths) / eval_n
            med_w: float | None = float(np.median(widths))
        else:
            emp_cov = None
            avg_w = None
            med_w = None

        level_evaluations[lvl] = ConformalLevelEvaluation(
            coverage_level=lvl,
            alpha=summary.alpha,
            nominal_coverage=lvl,
            evaluated_test_count=eval_n,
            covered_count=cov_n,
            empirical_coverage=emp_cov,
            average_interval_width_bps=avg_w,
            median_interval_width_bps=med_w,
            conformal_quantile_bps=summary.conformal_quantile_bps,
        )

    total_test = len(test_tuple)
    abstained = len(skipped_test)
    abstention_rate = (abstained / total_test) if total_test > 0 else 0.0

    warnings = list(calibrator.warnings)
    if overall_evaluated == 0:
        warnings.append("no_test_observations_evaluated")

    return ConformalEvaluationReport(
        calibration_sample_size=calibrator.calibration_sample_size,
        total_test_observations=total_test,
        evaluated_test_count=overall_evaluated,
        abstained_test_count=abstained,
        abstention_rate=abstention_rate,
        skipped_test=tuple(skipped_test),
        level_evaluations=level_evaluations,
        warnings=tuple(dict.fromkeys(warnings)),
    )
