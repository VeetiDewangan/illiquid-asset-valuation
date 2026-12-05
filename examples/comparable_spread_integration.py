"""Phase 2 integration example: Target BondSpec -> Comparable Retrieval -> Weighted Spread.

Note: This script demonstrates comparable spread inference for an illiquid
target bond. The estimated credit spread is reported separately in basis points
and is NOT fed back into Phase 1 `value_bond()` unless explicitly converted to
an annual effective all-in discount rate compatible with `1 / (1 + r)^t`.
"""

from __future__ import annotations

from datetime import date

from credence.comparables import EstimatorConfig, estimate_comparable_spread
from credence.schemas import BondSpec, InstrumentObservation
from credence.synthetic_data import (
    generate_synthetic_observations,
    synthetic_ground_truth_spread_bps,
)


def main() -> None:
    # 1. Define the target illiquid bond using Phase 1 BondSpec.
    target_bond = BondSpec(
        face_value=1000.0,
        annual_coupon_rate=0.0725,
        issue_date=date(2024, 6, 15),
        settlement_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_frequency=2,
        annual_discount_rate=0.068,  # Illustrative prior rate; not updated automatically.
    )
    remaining_maturity_years = (
        target_bond.maturity_date - target_bond.settlement_date
    ).days / 365.0

    # 2. Construct the comparable-inference query with credit metadata.
    target_obs = InstrumentObservation(
        instrument_id="SYNTH_TARGET_001",
        issuer_id="SYNTH_ISSUER_TARGET",
        sector="industrials",
        instrument_type="fixed_rate_bullet",
        credit_rating="BBB+",
        seniority="senior_unsecured",
        coupon_rate=target_bond.annual_coupon_rate,
        remaining_maturity_years=remaining_maturity_years,
        observed_credit_spread_bps=None,
        observation_date=target_bond.settlement_date,
        is_synthetic=True,
    )

    # 3. Generate reproducible synthetic comparable universe (with controlled outliers).
    pool = generate_synthetic_observations(n_observations=150, seed=2026)

    # 4. Retrieve top-K comparables and compute similarity-weighted median spread.
    result = estimate_comparable_spread(
        target_obs,
        pool,
        config=EstimatorConfig(top_k=5, min_similarity=0.55),
    )

    structural_truth = synthetic_ground_truth_spread_bps(
        credit_rating="BBB+",
        seniority="senior_unsecured",
        sector="industrials",
        instrument_type="fixed_rate_bullet",
        remaining_maturity_years=remaining_maturity_years,
    )

    print(f"Target: {result.target_instrument_id} | Status: {result.status}")
    print(f"Sample size: {result.sample_size} | Excluded: {len(result.excluded)}")
    print(f"Estimated spread (weighted median): {result.estimated_spread_bps:.2f} bps")
    print(f"Weighted dispersion (MAD):          {result.weighted_dispersion_bps:.2f} bps")
    print(f"Synthetic structural reference:     {structural_truth:.2f} bps")
    print("\nSelected Comparables:")
    for match in result.comparables:
        obs = match.observation
        print(
            f"  - {obs.instrument_id} ({obs.issuer_id}): "
            f"spread={obs.observed_credit_spread_bps:.2f} bps, "
            f"sim={match.similarity_score:.3f}, weight={match.weight:.3f} "
            f"[{match.selection_reason}]"
        )


if __name__ == "__main__":
    main()
