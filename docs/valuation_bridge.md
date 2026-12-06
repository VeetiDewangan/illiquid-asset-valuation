# Credence Phase 4: Spread-to-Valuation Bridge & Conventions

## 1. Separation of Stages

Credence keeps three distinct analytical stages separate so users and reviewers can audit every intermediate assumption without black-box mixing:

1. **Stage 1 — Comparable Spread Estimation (Phase 2)**:
   `SpreadEstimateResult` and `TopKSensitivityResult` report the similarity-weighted median spread (bps), individual comparable feature contributions, pre-cap and post-cap issuer weights, effective sample size, and outlier diagnostics.
2. **Stage 2 — Conformal Uncertainty Calibration (Phase 3)**:
   `ConformalPredictionResult` reports finite-sample calibrated `90%` and `95%` spread intervals (`lower_bps`, `raw_lower_bps`, `upper_bps`, `width_bps`) computed using the **exact same frozen** `ConformalConfig` (`EstimatorConfig` and `SimilarityConfig`) used during calibration. Conformal intervals are strictly distinct from Phase 2 Weighted MAD (`weighted_dispersion_bps`).
3. **Stage 3 — Implied Bond Valuation (Phase 1 Bridge)**:
   `ImpliedPriceStage` converts the illustrative risk-free benchmark rate plus the Stage 1/2 spread estimates into Phase 1 `annual_discount_rate` values and invokes `value_bond()` deterministically. When Stage 2 abstains (`is_predicted=False`), Stage 3 is `None` (no credit price or price interval is fabricated), while `risk_free_baseline` still displays the contractual cash-flow valuation at the illustrative risk-free baseline rate.

---

## 2. Target-to-Observation Mapping (`bond_to_observation`)

`bond_to_observation(bond, metadata)` translates contractual terms from `BondSpec` and credit attributes from `CreditMetadata` into an `InstrumentObservation` with `observed_credit_spread_bps=None`:

- `coupon_rate = bond.annual_coupon_rate` (decimal, required by `BondSpec`).
- `remaining_maturity_years = year_fraction(bond.settlement_date, bond.maturity_date, convention=bond.day_count_convention)` — reusing Phase 1 `ACT/365F` day-count logic directly.
- `observation_date = bond.settlement_date`.
- `is_synthetic = metadata.is_synthetic` — provenance of the target instrument is explicit and independent of whether the comparable reference universe is synthetic (`is_synthetic=True`).
- Note: `InstrumentObservation` does not model redemption premiums (`redemption_value != face_value`) or `coupon_frequency`, so those contractual features are not explicitly captured in comparable similarity even though Phase 1 prices them.

---

## 3. Spread-to-Discount-Rate Compounding Conventions

Phase 1 `value_bond()` discounts every future cash flow using an **annual effective** rate $r_{\text{eff}}$ under `ACT/365F`:
$$PV_i = \frac{CF_i}{(1 + r_{\text{eff}})^{t_i}}, \qquad t_i = \frac{(\text{payment\_date}_i - \text{settlement\_date}).\text{days}}{365.0}$$

`spread_to_annual_effective_rate()` supports two explicit conventions for combining an illustrative `annual_risk_free_rate` ($r_{\text{rf}}$, decimal) and credit spread ($s_{\text{bps}}$, basis points):

1. **`"annual_effective"` (default)**:
   Both $r_{\text{rf}}$ and $s_{\text{bps}} / 10{,}000$ are treated as additive annual-effective rates:
   $$r_{\text{eff}} = r_{\text{rf}} + \frac{s_{\text{bps}}}{10{,}000}$$
   At $s_{\text{bps}} = 0$, `risk_free_baseline` uses $r_{\text{rf}}$ directly.
2. **`"nominal_periodic"`**:
   Both $r_{\text{rf}}$ and $s_{\text{bps}} / 10{,}000$ are treated as nominal rates compounded at the bond's `coupon_frequency` $f \in \{1, 2, 4\}$:
   $$r_{\text{eff}} = \left(1 + \frac{r_{\text{rf}} + s_{\text{bps}} / 10{,}000}{f}\right)^f - 1$$
   At $s_{\text{bps}} = 0$, `risk_free_baseline` uses the exact converted baseline rate:
   $$r_{\text{rf, eff}} = \left(1 + \frac{r_{\text{rf}}}{f}\right)^f - 1$$
   This guarantees full consistency across `risk_free_baseline`, `point_valuation`, and `interval_valuations`.

Inputs yielding $1 + (r_{\text{rf}} + s_{\text{bps}} / 10{,}000) / f \le 0$ or $r_{\text{eff}} \le -1.0$ are rejected with `ValueError`.

---

## 4. Monotonic Spread-to-Price Interval Inversion

Because `dirty_price` is strictly decreasing in `annual_discount_rate` for positive future cash flows, a spread interval $[s_{\text{lower}}, s_{\text{upper}}]$ maps monotonically with reversed endpoints to an implied price interval:
$$\text{dirty\_price\_lower} = \text{dirty\_price}(s_{\text{upper}}), \qquad \text{dirty\_price\_upper} = \text{dirty\_price}(s_{\text{lower}})$$
and similarly for `clean_price` (shifted by constant `-accrued_interest`, which is independent of the discount rate). Because discounting is convex in rate, implied price intervals are asymmetric around `dirty_price_point`.

---

## 5. Provenance & Limitations

- Comparable spread estimates and conformal intervals calibrated on `synthetic_data.py` reflect synthetic exchangeability only and do **not** represent live Yubi or Indian/global market valuations.
- Benchmark `annual_risk_free_rate` is an illustrative input rather than a live sovereign zero/par yield curve.
- `BridgedAnalysisResult` preserves explicit provenance (`target_is_synthetic` vs. `reference_pool_all_synthetic`) so user-submitted targets are never silently relabeled as synthetic.
- **Caller configuration consistency**: Because Phase 3 `ConformalCalibrator` does not store the `ConformalConfig` used during calibration, callers invoking `run_staged_bond_analysis()` directly are responsible for passing the exact same `ConformalConfig` (`EstimatorConfig` and `SimilarityConfig`) that generated the `ConformalCalibrator`. (In the web layer, startup state binds both together immutably.)
