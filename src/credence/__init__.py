"""Credence fixed-income cash-flow and deterministic valuation foundation."""

from credence.cashflows import (
    compute_accrued_interest,
    generate_coupon_schedule,
    generate_future_cash_flows,
    year_fraction,
)
from credence.comparables import (
    EstimatorConfig,
    SimilarityBreakdown,
    SimilarityConfig,
    analyze_top_k_sensitivity,
    estimate_comparable_spread,
    evaluate_similarity,
    retrieve_comparables,
    weighted_median,
)
from credence.schemas import (
    BondSpec,
    CashFlow,
    ComparableMatch,
    ComparableRetrievalResult,
    ConcentrationMetrics,
    ExcludedObservation,
    InstrumentObservation,
    OutlierDiagnostic,
    SpreadEstimateResult,
    TopKSensitivityPoint,
    TopKSensitivityResult,
    ValuationResult,
    ValuedCashFlow,
)
from credence.synthetic_data import (
    generate_synthetic_observations,
    synthetic_ground_truth_spread_bps,
)
from credence.valuation import discount_factor, value_bond

__all__ = [
    "BondSpec",
    "CashFlow",
    "ComparableMatch",
    "ComparableRetrievalResult",
    "ConcentrationMetrics",
    "EstimatorConfig",
    "ExcludedObservation",
    "InstrumentObservation",
    "OutlierDiagnostic",
    "SimilarityBreakdown",
    "SimilarityConfig",
    "SpreadEstimateResult",
    "TopKSensitivityPoint",
    "TopKSensitivityResult",
    "ValuationResult",
    "ValuedCashFlow",
    "analyze_top_k_sensitivity",
    "compute_accrued_interest",
    "discount_factor",
    "estimate_comparable_spread",
    "evaluate_similarity",
    "generate_coupon_schedule",
    "generate_future_cash_flows",
    "generate_synthetic_observations",
    "retrieve_comparables",
    "synthetic_ground_truth_spread_bps",
    "value_bond",
    "weighted_median",
    "year_fraction",
]
