# Credence Phase 5: Deterministic Stress Testing & Scenario Analysis

## 1. Purpose & Statistical Integrity

`src/credence/stress.py` implements **deterministic sensitivity analysis** around a completed Phase 4 `BridgedAnalysisResult`. It evaluates how hypothetical parallel shocks to the illustrative risk-free benchmark rate and/or credit spread affect contractual risk-free prices, credit-adjusted prices, and shifted spread/price sensitivity bands.

> **Critical Distinction**:
> - **Conformal Prediction Intervals (Phase 3)** provide finite-sample marginal coverage $\ge 1 - \alpha$ **only** under exchangeability between the calibration dataset and the unstressed target universe.
> - **Stressed Spread & Price Bands (Phase 5)** are **uncalibrated deterministic sensitivity bands** (`is_illustrative=True`, `is_calibrated_under_shock=False`, `band_label="uncalibrated_deterministic_sensitivity_band"`). Hypothetical shocks violate historical exchangeability, and conformal quantiles are **not** recalibrated under stress. Stress outputs must never be interpreted as market forecasts, live quotes, or coverage-guaranteed intervals.

---

## 2. Scenario Definitions & Mathematical Calculations

Each `ScenarioSpec` defines a parallel risk-free shock $\Delta r_{\text{rf, bps}}$ (bounded within $\pm 2{,}500$ bps, `MAX_RATE_SHOCK_BPS`) and credit-spread shock $\Delta s_{\text{bps}}$ (bounded within $\pm 5{,}000$ bps, `MAX_SPREAD_SHOCK_BPS`). All rate conversions and bond repricings delegate directly to `spread_to_annual_effective_rate()` ([bridge.py](file:///d:/PROJECTS/credence/src/credence/bridge.py)) and `value_bond()` ([valuation.py](file:///d:/PROJECTS/credence/src/credence/valuation.py)).

### A. Risk-Free Rate Shocks ($\Delta r_{\text{rf, bps}}$)
$$r_{\text{rf}}^{(k)} = r_{\text{rf}} + \frac{\Delta r_{\text{rf, bps}}}{10{,}000}$$
- Reprices the **risk-free baseline** at $0$ bps credit spread using the active `compounding_convention` (`"annual_effective"` or `"nominal_periodic"`).
- Shifts the all-in discount rate of the credit-adjusted point valuation and sensitivity band endpoints while holding the **credit spread** unchanged.

### B. Credit-Spread Shocks ($\Delta s_{\text{bps}}$)
When the base analysis produced a prediction (`conformal_prediction.is_predicted == True`):
$$s_{\text{point}}^{(k)} = s_{\text{point}} + \Delta s_{\text{bps}}, \qquad s_{\text{lower}}^{(k)} = s_{\text{lower}} + \Delta s_{\text{bps}}, \qquad s_{\text{upper}}^{(k)} = s_{\text{upper}} + \Delta s_{\text{bps}}$$
- **Risk-free baseline is unchanged** under pure credit-spread shocks ($\Delta P_{\text{RF}} = 0$).
- **No silent zero-flooring**: If a tightening shock produces $s < 0$ bps, the raw negative shocked spread is preserved and flagged with explicit warnings (`negative_shocked_point_spread`, `negative_shocked_band_lower`, `negative_shocked_band_upper`).
- **Endpoint inversion preserved**: Because bond prices decrease monotonically with discount rate for positive cash flows, the lower implied price bound uses $s_{\text{upper}}^{(k)}$ and the upper implied price bound uses $s_{\text{lower}}^{(k)}$.

### C. Price Changes & Abstention Preservation
- Absolute and percentage changes ($\Delta P$, $\Delta P / P_{\text{base}}$) are reported separately for the **risk-free baseline** and the **credit-adjusted point valuation**.
- When the base analysis abstained (`is_predicted == False` / `implied_pricing is None`), `compounding_convention` cannot be inferred from `analysis` and must be passed explicitly (no silent default). If `annual_risk_free_rate` is also supplied, it is verified against `risk_free_baseline.bond.annual_discount_rate` under the chosen convention within `RISK_FREE_BASELINE_TOLERANCE` (`1e-12`). `evaluate_scenario()` still computes the shocked risk-free baseline under $\Delta r_{\text{rf, bps}}$, preserves `abstention_reason`, and leaves all credit-adjusted outputs as `None` / empty (`status="abstained_baseline"`).

### D. Domain Error Isolation
- Mild negative risk-free rates and negative spreads remain valid whenever the resulting Phase 1 annual-effective rate satisfies $r_{\text{eff}} > -1.0$ (and `1 + all_in / f > 0` for `nominal_periodic`).
- Any scenario whose shocked rate violates the valuation domain (`ValueError`, `TypeError`, or `OverflowError`) is marked `is_valid=False` (`status="invalid_domain"`) with `error_reason` populated, without aborting remaining scenarios in `run_stress_suite()`.

---

## 3. Preset Scenarios

`default_preset_scenarios()` provides 10 deterministic scenarios:
1. `Baseline (0 / 0 bps)`
2. `Rate Rally (-100 bps)`
3. `Rate Hike (+100 bps)`
4. `Rate Shock (+200 bps)`
5. `Spread Tightening (-50 bps)`
6. `Spread Widening (+100 bps)`
7. `Spread Stress (+250 bps)`
8. `Flight to Quality (-50 RF / +150 Spread)`
9. `Stagflation (+100 RF / +200 Spread)`
10. `Severe Combined Stress (+200 RF / +300 Spread)`

---

## 4. Assumptions & Limitations

1. **Flat Parallel Shifts**: Shocks apply uniformly across all maturities without modeling yield-curve steepening, twisting, or key-rate durations.
2. **No Statistical Recalibration**: Conformal quantiles from Phase 3 are not updated under hypothetical stress; distribution shift breaks exchangeability.
3. **No Correlation or Credit-Migration Model**: Step 1 keeps comparable credit metadata fixed and applies explicit shock magnitudes rather than modeling macro rate-spread correlation or rating transitions.
4. **Fixed Contractual Cash Flows**: Assumes bullet fixed-rate cash flows without embedded call/put option exercise effects.
5. **Illustrative Inputs**: Benchmark risk-free rates and comparable spreads come from user inputs and synthetic reference data (`is_synthetic=True`), not live market curves.
