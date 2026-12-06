"""Immutable startup-initialized application state for the Credence web app."""

from __future__ import annotations

from dataclasses import dataclass

from credence.comparables import EstimatorConfig
from credence.conformal import (
    ConformalConfig,
    calibrate_conformal_predictor,
    evaluate_conformal_coverage,
    split_observations,
)
from credence.schemas import (
    ConformalCalibrator,
    ConformalEvaluationReport,
    InstrumentObservation,
)
from credence.synthetic_data import generate_synthetic_observations

DEFAULT_N_OBSERVATIONS: int = 800
DEFAULT_N_ISSUERS: int = 80
DEFAULT_DATA_SEED: int = 42
DEFAULT_SPLIT_SEED: int = 2026


def default_conformal_config() -> ConformalConfig:
    """Return the frozen default ConformalConfig used for startup calibration."""
    return ConformalConfig(
        coverage_levels=(0.90, 0.95),
        min_calibration_size=30,
        estimator_config=EstimatorConfig(
            top_k=7,
            min_similarity=0.50,
            max_issuer_weight=0.40,
        ),
    )


@dataclass(frozen=True)
class CredenceAppState:
    """Immutable startup state shared safely across all read-only web requests."""

    conformal_config: ConformalConfig
    reference_pool: tuple[InstrumentObservation, ...]
    calibration_set: tuple[InstrumentObservation, ...]
    test_set: tuple[InstrumentObservation, ...]
    calibrator: ConformalCalibrator
    evaluation_report: ConformalEvaluationReport
    data_seed: int
    split_seed: int
    n_observations: int
    n_issuers: int


def build_default_app_state(
    *,
    n_observations: int = DEFAULT_N_OBSERVATIONS,
    n_issuers: int = DEFAULT_N_ISSUERS,
    data_seed: int = DEFAULT_DATA_SEED,
    split_seed: int = DEFAULT_SPLIT_SEED,
    conformal_config: ConformalConfig | None = None,
) -> CredenceAppState:
    """Build and freeze the synthetic reference universe, calibrator, and test report once."""
    cfg = conformal_config if conformal_config is not None else default_conformal_config()
    if not isinstance(cfg, ConformalConfig):
        raise TypeError("conformal_config must be a ConformalConfig instance.")

    observations = generate_synthetic_observations(
        n_observations=n_observations,
        seed=data_seed,
        n_issuers=n_issuers,
    )
    ref_pool, cal_set, test_set = split_observations(
        observations,
        reference_fraction=0.50,
        calibration_fraction=0.25,
        seed=split_seed,
    )
    calibrator = calibrate_conformal_predictor(ref_pool, cal_set, config=cfg)
    evaluation_report = evaluate_conformal_coverage(
        test_set,
        ref_pool,
        calibrator,
        config=cfg,
    )

    return CredenceAppState(
        conformal_config=cfg,
        reference_pool=ref_pool,
        calibration_set=cal_set,
        test_set=test_set,
        calibrator=calibrator,
        evaluation_report=evaluation_report,
        data_seed=data_seed,
        split_seed=split_seed,
        n_observations=n_observations,
        n_issuers=n_issuers,
    )
