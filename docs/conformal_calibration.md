# Credence Phase 3: Split Conformal Uncertainty Calibration

## 1. Objective & Distinction from Phase 2 Metrics

Phase 2 provides a similarity-weighted median spread estimate $\hat{\mu}(x; \mathcal{D}_{\text{ref}})$, along with Weighted MAD dispersion and Top-$K$ sensitivity ranges. Neither Weighted MAD nor Top-$K$ range is a calibrated prediction interval with a coverage guarantee:

- **Weighted MAD** measures dispersion among the retrieved comparable bonds around $\hat{\mu}(x)$. When all retrieved comparables happen to sit at the same spread (or when all retrieved comparables are from a biased subset), Weighted MAD can be `0.0` bps even when true out-of-sample pricing error is substantial.
- **Top-$K$ Sensitivity Range** measures how sensitive $\hat{\mu}(x)$ is to $K \in \{3, 5, 10, 20\}$, not how far the true spread $Y$ can deviate from $\hat{\mu}(x)$.
- **Phase 3 Conformal Prediction Intervals** calibrate out-of-sample residual errors on a strictly held-out calibration dataset to construct distribution-free finite-sample prediction intervals at configurable nominal levels (default `90%` and `95%`).

---

## 2. Prediction Target & Strict Three-Way Split

### Prediction Target
For an illiquid bond $X$, the prediction target is its observed credit spread $Y \in \mathbb{R}_{\ge 0}$ (in basis points) relative to a **fixed reference universe** $\mathcal{D}_{\text{ref}}$ and the Phase 2 estimator $\hat{\mu}(X; \mathcal{D}_{\text{ref}})$.

### Zero-Leakage Data Separation
`split_observations()`, `calibrate_conformal_predictor()`, and `evaluate_conformal_coverage()` enforce strict `instrument_id` disjointness across three sets:

1. **Reference Pool ($\mathcal{D}_{\text{ref}}$)**: Used exclusively as the candidate comparable pool for `estimate_comparable_spread()`.
2. **Calibration Set ($\mathcal{D}_{\text{cal}}$)**: Held-out instruments scored against $\mathcal{D}_{\text{ref}}$ to compute calibration residuals. Calibration observations are **never** included in $\mathcal{D}_{\text{ref}}$ and are rejected if reused during prediction or test evaluation.
3. **Test Set ($\mathcal{D}_{\text{test}}$)**: Independent held-out instruments used strictly to measure empirical coverage, abstention rate, and interval widths.

---

## 3. Nonconformity Score & Finite-Sample Quantile

### Nonconformity Score
For each usable calibration observation $(x_i, y_i) \in \mathcal{D}_{\text{cal}}$ (where $y_i$ is non-`None` and Phase 2 returns `is_sufficient=True`):
$$R_i = \lvert y_i - \hat{\mu}(x_i; \mathcal{D}_{\text{ref}}) \rvert$$

Outliers in $\mathcal{D}_{\text{cal}}$ are **retained** in $\{R_i\}$; removing large residuals would break exchangeability and cause systematic under-coverage on future outliers.

### Finite-Sample Conformal Quantile
Let $n$ be the number of usable calibration residuals sorted ascending $R_{(1)} \le R_{(2)} \le \dots \le R_{(n)}$. For nominal coverage $1 - \alpha \in (0, 1)$ (e.g., `0.90` for $\alpha = 0.10$, `0.95` for $\alpha = 0.05$), the finite-sample rank is:
$$k = \lceil (n + 1)(1 - \alpha) \rceil$$
computed in exact `Decimal` arithmetic (`compute_finite_sample_conformal_quantile()`) to prevent binary floating-point ceiling overshoot.

- If $k > n$ (which occurs for $n < 9$ at `90%`, or $n < 19$ at `95%`) or $n < \text{min\_calibration\_size}$ (default `20`), no finite-sample calibrated quantile is emitted and the calibrator records `insufficient_calibration_data` warnings.
- Otherwise, $\hat{q}_{1-\alpha} = R_{(k)}$ (0-indexed `sorted_scores[k - 1]`).

### Prediction Interval Construction
For a new target $x_{\text{new}}$ with sufficient Phase 2 comparables:
$$\text{raw\_lower} = \hat{\mu}(x_{\text{new}}; \mathcal{D}_{\text{ref}}) - \hat{q}_{1-\alpha}$$
$$\text{lower} = \max(0.0,\; \text{raw\_lower}), \qquad \text{upper} = \hat{\mu}(x_{\text{new}}; \mathcal{D}_{\text{ref}}) + \hat{q}_{1-\alpha}$$
Clamping `lower` at `0.0` bps reflects non-negativity of credit spreads ($Y \ge 0$) without reducing coverage. If Phase 2 abstains (`is_sufficient=False`), Phase 3 also abstains cleanly (`status="insufficient_comparables"`) rather than fabricating an interval.

---

## 4. Exchangeability Guarantee & Critical Limitations

### What Is Guaranteed
Conditional on the fixed reference pool $\mathcal{D}_{\text{ref}}$, **if** the calibration pairs $\{(X_i, Y_i)\}_{i=1}^n$ and the test pair $(X_{\text{new}}, Y_{\text{new}})$ are **exchangeable** (their joint distribution is invariant under permutations), then split conformal guarantees **marginal finite-sample coverage**:
$$\mathbb{P}\!\left(Y_{\text{new}} \in \hat{C}_{1-\alpha}(X_{\text{new}})\right) \ge 1 - \alpha$$

### What Is NOT Guaranteed
1. **Marginal vs. Conditional Coverage**: The guarantee averages over all $(X_{\text{new}}, Y_{\text{new}})$ in the population. It does **not** guarantee $1 - \alpha$ conditional coverage within every individual sector, credit rating (e.g. `BB` vs `AA`), seniority, or maturity bucket. High-yield or sparse buckets can experience lower conditional coverage than liquid investment-grade buckets while overall marginal coverage still exceeds $1 - \alpha$.
2. **Distribution Shift**: During credit crises, liquidity freezes, macro regime shifts, or structural issuer downgrades, $(X_{\text{new}}, Y_{\text{new}})$ is no longer exchangeable with historical $\mathcal{D}_{\text{cal}}$, and coverage guarantees do **not** hold.
3. **Homoscedastic Residual Width**: The basic absolute residual score $R_i = \lvert y_i - \hat{\mu}(x_i) \rvert$ yields constant half-width $\hat{q}_{1-\alpha}$ across all bonds (except where clamped at `0.0`), regardless of whether a specific bond has tight `AA` comparables or wide `BB` comparables.
4. **Abstention Accounting**: Empirical coverage on evaluated test instruments must always be read alongside `abstention_rate` (`abstained_test_count / total_test_observations`).
5. **Synthetic Validation Scope**: Experiments using `src/credence/synthetic_data.py` validate the mathematical pipeline under controlled exchangeable synthetic data only; they do **not** establish real-market coverage on Yubi or Indian/global corporate debt markets.
