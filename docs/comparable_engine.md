# Credence Phase 2: Comparable Instrument Inference Engine

## 1. Objective & Design Principles

Illiquid corporate and structured fixed-income instruments often lack recent executable market quotes. Phase 2 estimates an illiquid target instrument's credit/liquidity spread (in basis points, bps) from comparable observed instruments in a way that is:

- **Deterministic**: identical inputs and seeds yield identical rankings, weights, and estimates.
- **Explainable**: every comparable exposes its similarity score, feature-level similarities, additive feature contributions, missing features, assigned normalized weight, and human-readable selection reason; every excluded candidate records an explicit exclusion reason.
- **Outlier-resistant**: uses a normalized similarity-weighted median and weighted median absolute deviation (Weighted MAD) rather than a weighted mean.
- **Honest under data scarcity**: refuses to emit a point estimate when comparable coverage is insufficient (`status="insufficient_data"`, `estimated_spread_bps=None`).

> **Scope note**: Phase 2 reports point estimates and weighted dispersion only. Formal uncertainty intervals (conformal prediction) belong to Phase 3.

---

## 2. Data Model (`InstrumentObservation`)

Defined in `src/credence/schemas.py`:

- Rates (`coupon_rate`) are expressed as **decimals** (e.g., `0.075` = 7.5%).
- Spreads (`observed_credit_spread_bps`) are expressed in **basis points** (`100.0` bps = 1.00%), or `None` for an unpriced target instrument.
- Missing similarity features (`sector`, `instrument_type`, `credit_rating`, `seniority`, `coupon_rate`, `remaining_maturity_years`) are represented explicitly as `None` and never imputed as `0.0`.
- All non-`None` values are strictly validated (finite numbers, non-negative coupons and spreads, strictly positive maturities, valid 22-notch credit ratings `AAA`–`D`, canonical seniorities and instrument types, `datetime.date` dates, boolean `is_synthetic`).

---

## 3. Mathematical Similarity Formulation

Given a target $t$ and candidate $c$, each mutually observed feature $j \in \mathcal{O}$ receives a bounded similarity $s_j \in [0, 1]$:

| Feature | Default Weight $w_j$ | Formula / Rule |
| --- | :---: | --- |
| `credit_rating` | `0.30` | $\max\left(0, 1 - \frac{\lvert \text{rank}(t) - \text{rank}(c) \rvert}{\Delta_{\text{rating}}}\right)$, $\Delta_{\text{rating}} = 6.0$ notches |
| `remaining_maturity_years` | `0.25` | $\max\left(0, 1 - \frac{\lvert T_t - T_c \rvert}{\max(T_t, T_c, \tau_{\min})}\right)$, $\tau_{\min} = 1.0$ yr |
| `sector` | `0.15` | $1.0$ if `sector_t == sector_c` else $0.0$ |
| `seniority` | `0.15` | $1.0$ if exact; $0.5$ if same tier (`senior` or `subordinated`); hard-excluded across tiers |
| `instrument_type` | `0.10` | $1.0$ if exact; $0.7$ if same group (`fixed_rate_bullet` / `zero_coupon_bond`); hard-excluded across groups |
| `coupon_rate` | `0.05` | $\max\left(0, 1 - \frac{\lvert c_t - c_c \rvert}{\Delta_c}\right)$, $\Delta_c = 0.05$ (500 bps) |

### Normalization & Missing Feature Handling

1. **Hard Exclusions**: Before scoring, candidates with incompatible seniority tiers (e.g., `senior_unsecured` vs `subordinated`) or incompatible instrument type groups (e.g., `fixed_rate_bullet` vs `convertible_bond`, `floating_rate_note`, `callable_bond`) are excluded unless explicitly overridden in `SimilarityConfig`.
2. **Feature Coverage**:
   $$\text{coverage} = \frac{\sum_{j \in \mathcal{O}} w_j}{\sum_{\text{all } j} w_j}$$
   Candidates with $\text{coverage} < \text{min\_feature\_coverage}$ (default `0.50`) are excluded (`"insufficient_feature_coverage"`).
3. **Renormalization & Mild Coverage Factor**:
   $$\text{coverage\_factor} = 1 - \lambda \,(1 - \text{coverage}), \qquad \lambda = \text{missing\_feature\_penalty} \text{ (default } 0.25\text{)}$$
   $$\text{contrib}_j = \frac{w_j}{\sum_{k \in \mathcal{O}} w_k} \, s_j \, \text{coverage\_factor}, \qquad S(t, c) = \sum_{j \in \mathcal{O}} \text{contrib}_j \in [0, 1]$$
   This guarantees:
   - Missing features are never imputed as zero.
   - Exact complete matches ($1.0$) strictly outrank partial-information matches.
   - Per-feature contributions sum directly to the reported `similarity_score`.

---

## 4. Retrieval Strategy & Complexity

`retrieve_comparables()` executes a single linear scan over the input observations:

1. **Self-exclusion**: Drops any observation where `obs.instrument_id == target.instrument_id` (`"self_exclusion"`).
2. **Deduplication**: Deduplicates by `instrument_id` in $O(1)$ per item, keeping the newest `observation_date` (`"duplicate_instrument_id"`).
3. **Eligibility & Scoring**: Filters out missing spreads (`"missing_observed_spread"`), hard incompatibilities, insufficient feature coverage, and scores below `min_similarity` (`"below_similarity_threshold"`).
4. **Top-$K$ Selection**: Uses `heapq.nsmallest` on `(-similarity_score, -observation_date.toordinal(), instrument_id)` to retrieve the top $K$ comparables in $O(N \log K)$ time and deterministic order, avoiding $O(N^2)$ pairwise comparisons.

---

## 5. Weighted Median & Dispersion

Given $m$ eligible comparables with spreads $x_1, \dots, x_m$ and raw weights $u_i = s_i^{p}$ ($p = \text{weight\_power}$, default `1.0`):

1. **Weight Normalization**:
   $$w_i = \frac{u_i}{\sum_{j=1}^m u_j}, \qquad \sum_{i=1}^m w_i = 1$$
2. **Weighted Median**:
   Sort pairs by spread $x_{(1)} \le \dots \le x_{(m)}$ and accumulate $C_k = \sum_{i=1}^k w_{(i)}$. The weighted median $\hat{m}$ is the first $x_{(k)}$ where $C_k \ge 0.5$ (taking the midpoint $\frac{x_{(k)} + x_{(k+1)}}{2}$ when $C_k = 0.5$ within $10^{-12}$, matching the standard even-$N$ unweighted median).
3. **Weighted Dispersion (Weighted MAD)**:
   $$\text{Weighted MAD} = \text{WeightedMedian}\!\left(\left\{\lvert x_i - \hat{m} \rvert,\; w_i\right\}_{i=1}^m\right)$$
4. **Insufficiency Guard**: If $m < \text{min\_comparables}$ (default `2`) or $\sum u_i \le 0$, `estimate_comparable_spread()` returns `is_sufficient=False`, `status="insufficient_data"`, and `estimated_spread_bps=None`.

---

## 6. Synthetic Data Limitations

`src/credence/synthetic_data.py` generates reproducible synthetic observations (`is_synthetic=True`, fictional IDs `SYNTH_ISSUER_xx` and `SYNTH_INST_xxxx`) from a transparent additive-plus-square-root structural spread formula plus Gaussian noise and controlled positive outlier shocks.

Limitations:
- Does **not** reflect real Yubi, Indian corporate debt, or global market transactions.
- Assumes additive sector/seniority/rating effects and $\sqrt{T}$ maturity scaling, without macro regime shifts, rating transition momentum, issuer-specific liquidity cliffs, or bid-ask microstructure.

---

---

## 6. Issuer Concentration Control & Metrics

When multiple bonds come from the same issuer, unconstrained similarity weighting can let a single issuer dominate the estimate. `EstimatorConfig` applies configurable issuer-level weight capping (`max_issuer_weight`, default `0.40`):

1. **Pre-cap vs. Post-cap Transparency**: Every `ComparableMatch` retains both `pre_cap_weight` (normalized similarity weight) and `weight` (post-cap estimator weight).
2. **Proportional Water-Filling**:
   - Let $M$ be the number of distinct issuers in the retrieved pool. Because all weights sum to $1.0$, the minimum feasible cap is $1/M$. Thus `effective_cap = max(max_issuer_weight, 1.0 / M)`. If `effective_cap > max_issuer_weight`, an explicit `issuer_cap_relaxed_due_to_few_issuers` warning is emitted.
   - Any issuer whose aggregate weight exceeds `effective_cap` has its bonds scaled proportionally so its total weight equals `effective_cap`; the surplus weight is redistributed proportionally across uncapped issuers until all issuers satisfy the cap and $\sum_i w_i = 1.0$.
3. **Concentration Metrics** (`ConcentrationMetrics`):
   - `largest_observation_weight`: $\max_i w_i$.
   - `largest_issuer_weight` & `largest_issuer_id`: $\max_g \sum_{i \in g} w_i$.
   - `effective_sample_size` (ESS): $1 / \sum_i w_i^2$.
   - `distinct_issuers`: count of unique `issuer_id`s.
   - Warnings fire when configurable thresholds (`concentration_warning_issuer_weight`, `concentration_warning_observation_weight`, `min_effective_sample_size`) are exceeded.

---

## 7. Robust Outlier Diagnostics (No Automatic Removal)

Using the weighted median $\hat{m}$ and weighted MAD $\text{MAD}_w$, each comparable receives an `OutlierDiagnostic`:
$$\text{robust\_z}_i = \frac{\lvert x_i - \hat{m} \rvert}{1.4826 \cdot \max(\text{MAD}_w,\; \text{outlier\_mad\_floor\_bps})}$$
with default `outlier_mad_floor_bps = 5.0` and `outlier_z_threshold = 3.0`.

- **Genuine distressed risk preservation**: Flagged observations (`is_outlier=True`) are **never automatically dropped**, because elevated spreads may represent genuine credit/liquidity deterioration rather than bad data.
- **Majority-outlier / bimodal detection**: By definition of the weighted median, strictly $>50\%$ of weight cannot exceed $3\text{ MAD}_w$ around $\hat{m}$ simultaneously; however, when outliers pull $\hat{m}$ or cause a bimodal split, either a large fraction of weight (`outlier_weight_fraction >= 0.35`) sits far from $\hat{m}$ or dispersion spikes (`weighted_mad >= 100.0` bps or `weighted_mad / max(median, 1.0) >= 0.40`). In both cases, `potential_majority_outlier_or_bimodal_regime` is emitted.

---

## 8. Top-$K$ Sensitivity Analysis

`analyze_top_k_sensitivity()` evaluates estimates across `k_values = (3, 5, 10, 20)` in a single $O(N \log K_{\max})$ retrieval pass:

- A given $K$ is evaluated **only** if at least $K$ eligible comparables exist (`is_evaluated=False` otherwise, avoiding artificial stability from repeating smaller pools).
- Reports `spread_range_bps`, `step_changes_bps`, and `max_step_change_bps`.
- **Important limitation**: Stability across $K$ measures local pool consistency only and **does not** establish valuation accuracy or calibrated statistical coverage (Phase 3).

---

## 9. Failure Cases & Trade-Offs

- **Sparse Pools / High Thresholds**: A strict `min_similarity` on a thin universe can return `insufficient_data` rather than forcing poor matches; this is intentional and conservative.
- **Clustered Outliers > 50% Weight**: A weighted median resists up to just under 50% normalized weight in outliers; if a majority of retrieved comparables are distressed outliers, the median will shift toward them (flagged via `potential_majority_outlier_or_bimodal_regime` when dispersion or opposing tail weight spikes).
- **Phase 1 Valuation Convention Compatibility**: Phase 1 `value_bond()` discounts cash flows with an **annual effective** rate `1 / (1 + r)^t`. A comparable credit spread in bps (typically quoted on a nominal or Z-spread basis over a benchmark curve) must be mapped to a compatible annual effective all-in discount rate before feeding into Phase 1 `BondSpec.annual_discount_rate`.
