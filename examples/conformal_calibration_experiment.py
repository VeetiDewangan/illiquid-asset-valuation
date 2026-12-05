"""Reproducible Phase 3 synthetic split-conformal calibration experiment.

Demonstrates:
1. Synthetic universe generation via `synthetic_data.py` (with structural ground
   truth + noise + controlled outliers).
2. Strict disjoint 3-way split into reference pool, calibration set, and test set.
3. Finite-sample split conformal calibration at 90% and 95% nominal coverage.
4. Empirical coverage, average/median interval width, abstention accounting, and
   comparison against Phase 2 Weighted MAD dispersion.

Note: Synthetic validation confirms pipeline correctness under exchangeable
synthetic data only and does NOT establish real-market coverage.
"""

from __future__ import annotations

import time

from credence.comparables import EstimatorConfig
from credence.conformal import (
    ConformalConfig,
    calibrate_conformal_predictor,
    evaluate_conformal_coverage,
    split_observations,
)
from credence.synthetic_data import (
    generate_synthetic_observations,
    synthetic_ground_truth_spread_bps,
)


def run_experiment(
    *,
    n_observations: int = 800,
    n_issuers: int = 80,
    data_seed: int = 42,
    split_seed: int = 2026,
    noise_std_bps: float = 12.0,
    outlier_fraction: float = 0.05,
) -> dict[str, object]:
    """Run an end-to-end reproducible synthetic split-conformal experiment."""
    t0 = time.perf_counter()

    observations = generate_synthetic_observations(
        n_observations=n_observations,
        seed=data_seed,
        n_issuers=n_issuers,
        noise_std_bps=noise_std_bps,
        outlier_fraction=outlier_fraction,
    )
    ref_pool, cal_set, test_set = split_observations(
        observations,
        reference_fraction=0.50,
        calibration_fraction=0.25,
        seed=split_seed,
    )

    config = ConformalConfig(
        coverage_levels=(0.90, 0.95),
        min_calibration_size=30,
        estimator_config=EstimatorConfig(
            top_k=7,
            min_similarity=0.50,
            max_issuer_weight=0.40,
        ),
    )

    calibrator = calibrate_conformal_predictor(ref_pool, cal_set, config=config)
    report = evaluate_conformal_coverage(test_set, ref_pool, calibrator, config=config)

    # Structural ground-truth check on a representative synthetic specification.
    sample_target = test_set[0]
    structural_ref = synthetic_ground_truth_spread_bps(
        credit_rating=str(sample_target.credit_rating),
        seniority=str(sample_target.seniority),
        sector=str(sample_target.sector),
        instrument_type=str(sample_target.instrument_type),
        remaining_maturity_years=float(sample_target.remaining_maturity_years),
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "n_total": len(observations),
        "n_reference": len(ref_pool),
        "n_calibration_input": len(cal_set),
        "n_calibration_usable": calibrator.calibration_sample_size,
        "n_calibration_skipped": len(calibrator.skipped_calibration),
        "n_test_input": report.total_test_observations,
        "n_test_evaluated": report.evaluated_test_count,
        "n_test_abstained": report.abstained_test_count,
        "abstention_rate": report.abstention_rate,
        "level_evaluations": report.level_evaluations,
        "sample_target_id": sample_target.instrument_id,
        "sample_structural_spread_bps": structural_ref,
        "runtime_seconds": elapsed_s,
    }


if __name__ == "__main__":
    summary = run_experiment()
    print("Credence Phase 3 — Synthetic Split Conformal Calibration Experiment")
    print("=" * 68)
    print(f"Total observations:       {summary['n_total']}")
    print(f"Reference pool size:      {summary['n_reference']}")
    print(
        f"Calibration observations: {summary['n_calibration_usable']} usable "
        f"/ {summary['n_calibration_input']} input "
        f"({summary['n_calibration_skipped']} skipped)"
    )
    print(
        f"Test observations:        {summary['n_test_evaluated']} evaluated "
        f"/ {summary['n_test_input']} input "
        f"({summary['n_test_abstained']} abstained, "
        f"abstention_rate={summary['abstention_rate']:.2%})"
    )
    print(f"Runtime:                  {summary['runtime_seconds']:.3f} s")
    print("-" * 68)
    print(
        f"{'Nominal':>8} | {'Quantile (bps)':>14} | {'Empirical':>10} | "
        f"{'Avg Width (bps)':>15} | {'Med Width (bps)':>15}"
    )
    print("-" * 68)
    level_evals = summary["level_evaluations"]
    assert isinstance(level_evals, dict)
    for lvl, ev in sorted(level_evals.items()):
        q_str = f"{ev.conformal_quantile_bps:.2f}" if ev.conformal_quantile_bps is not None else "N/A"
        cov_str = f"{ev.empirical_coverage:.2%}" if ev.empirical_coverage is not None else "N/A"
        avg_str = f"{ev.average_interval_width_bps:.2f}" if ev.average_interval_width_bps is not None else "N/A"
        med_str = f"{ev.median_interval_width_bps:.2f}" if ev.median_interval_width_bps is not None else "N/A"
        print(f"{lvl:>7.0%} | {q_str:>14} | {cov_str:>10} | {avg_str:>15} | {med_str:>15}")
