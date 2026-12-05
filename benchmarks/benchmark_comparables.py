"""Reproducible CPU benchmark for Phase 2 comparable retrieval and estimation."""

from __future__ import annotations

from datetime import date
import time

from credence.comparables import EstimatorConfig, estimate_comparable_spread, retrieve_comparables
from credence.schemas import InstrumentObservation
from credence.synthetic_data import generate_synthetic_observations

BENCHMARK_SEED: int = 42
BENCHMARK_N_ISSUERS: int = 60
BENCHMARK_SIZES: tuple[int, ...] = (1_000, 5_000, 20_000, 50_000)

BENCHMARK_TARGET = InstrumentObservation(
    instrument_id="BENCH_TARGET",
    issuer_id="SYNTH_ISSUER_BENCH",
    sector="industrials",
    instrument_type="fixed_rate_bullet",
    credit_rating="BBB+",
    seniority="senior_unsecured",
    coupon_rate=0.0725,
    remaining_maturity_years=5.0,
    observed_credit_spread_bps=None,
    observation_date=date(2026, 6, 15),
    is_synthetic=True,
)


def get_benchmark_target() -> InstrumentObservation:
    """Return the fixed deterministic target instrument used across all benchmark sizes."""
    return BENCHMARK_TARGET


def run_benchmark(
    sizes: tuple[int, ...] = BENCHMARK_SIZES,
    *,
    seed: int = BENCHMARK_SEED,
    n_issuers: int = BENCHMARK_N_ISSUERS,
) -> list[dict[str, float | int | str]]:
    """Measure retrieval and estimation scaling with identical target and generation methodology."""
    target = get_benchmark_target()
    config = EstimatorConfig(top_k=5, min_similarity=0.50, max_issuer_weight=0.40)

    results: list[dict[str, float | int | str]] = []
    for n in sizes:
        pool = generate_synthetic_observations(
            n_observations=n,
            seed=seed,
            n_issuers=n_issuers,
        )

        t0 = time.perf_counter()
        retrieval = retrieve_comparables(
            target,
            pool,
            top_k=config.top_k,
            min_similarity=config.min_similarity,
            similarity_config=config.similarity_config,
        )
        t1 = time.perf_counter()

        estimate = estimate_comparable_spread(target, pool, config=config)
        t2 = time.perf_counter()

        conc = estimate.concentration
        results.append(
            {
                "target_id": target.instrument_id,
                "n_observations": n,
                "retrieval_ms": (t1 - t0) * 1000.0,
                "estimate_ms": (t2 - t1) * 1000.0,
                "matched": len(retrieval.matches),
                "estimated_spread_bps": float(estimate.estimated_spread_bps or 0.0),
                "effective_sample_size": float(conc.effective_sample_size if conc else 0.0),
                "largest_issuer_weight": float(conc.largest_issuer_weight if conc else 0.0),
                "warnings": ";".join(estimate.warnings),
            }
        )
    return results


if __name__ == "__main__":
    rows = run_benchmark()
    print(
        f"{'N':>8} | {'Retrieval (ms)':>14} | {'Estimate (ms)':>13} | "
        f"{'Matches':>7} | {'Spread (bps)':>12} | {'ESS':>6} | {'MaxIssWt':>8}"
    )
    print("-" * 86)
    for row in rows:
        print(
            f"{row['n_observations']:>8} | "
            f"{row['retrieval_ms']:>14.3f} | "
            f"{row['estimate_ms']:>13.3f} | "
            f"{row['matched']:>7} | "
            f"{row['estimated_spread_bps']:>12.2f} | "
            f"{row['effective_sample_size']:>6.2f} | "
            f"{row['largest_issuer_weight']:>8.3f}"
        )
