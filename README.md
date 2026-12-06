# Credence

**Illiquid Fixed-Income Valuation, Comparable Spread Inference, Split-Conformal Uncertainty Calibration, and Deterministic Stress Testing**

> **Experimental & Synthetic-Data Notice**
> Credence is a deterministic fixed-income analytics and uncertainty-quantification prototype. Comparable bond observations and conformal calibration sets in the repository are generated synthetically (`is_synthetic=True`), and benchmark risk-free rates are illustrative user-supplied inputs. Outputs **do not** represent live market quotes, Yubi transaction prices, or regulatory/production valuations.
>
> Challenge submission summary: see [SUBMISSION.md](SUBMISSION.md).

---

## 1. Project Overview & Problem Statement

Valuing illiquid corporate bonds involves two coupled challenges:
1. **Contractual cash-flow valuation** requires exact, auditable discounting of future coupons and principal given settlement and maturity conventions, but contractual cash flows alone do not supply a market credit spread.
2. **Comparable-bond spread estimation** infers a spread from similar observed instruments, yet point estimates and sample dispersion metrics (such as weighted MAD) do not provide finite-sample uncertainty bounds—and silent fallback or heuristic smoothing can fabricate unreliable credit prices when comparables are scarce.

**Credence** addresses both problems with a staged, non-black-box pipeline in pure Python:
- Keeps contractual risk-free cash-flow valuation, comparable credit spread estimation, calibrated conformal uncertainty intervals, implied bond pricing, and parallel stress sensitivity strictly separate and inspectable.
- Refuses to fabricate credit prices or spread intervals when comparable coverage or calibration data is insufficient (propagating explicit **abstention** while retaining contractual risk-free baselines).
- Preserves explicit target vs. reference provenance and clearly separates statistically calibrated uncertainty intervals (valid only under exchangeable unstressed data) from uncalibrated deterministic stress-sensitivity bands.

---

## 2. Key Features

- **Phase 1 — Contractual Bond Valuation ([cashflows.py](src/credence/cashflows.py), [valuation.py](src/credence/valuation.py))**:
  - Backward unadjusted coupon schedule generation from maturity with end-of-month (EOM) anchor preservation across annual (`1`), semiannual (`2`), and quarterly (`4`) frequencies.
  - `ACT/365F` day-count fractions, linear accrued interest, dirty/clean prices, zero-coupon support, custom redemption values, and strict `BondSpec` validation.
- **Phase 2 & 2.1 — Explainable Comparable Spread Inference ([comparables.py](src/credence/comparables.py))**:
  - Single-pass $O(N \log K)$ retrieval of top $K$ comparables with hard exclusions across incompatible seniority tiers and instrument-type groups.
  - Missing-feature renormalization (missing fields stay `None` and are never imputed as `0.0`).
  - Similarity-weighted median spread and weighted median absolute deviation (Weighted MAD), proportional water-filling issuer concentration caps (`max_issuer_weight`), effective sample size (`ESS`), non-destructive outlier flagging (`robust_z`), and multi-$K$ sensitivity checks.
- **Phase 3 — Split-Conformal Uncertainty Calibration ([conformal.py](src/credence/conformal.py))**:
  - Strict zero-leakage three-way partitioning by `instrument_id` into disjoint reference ($\mathcal{D}_{\text{ref}}$), calibration ($\mathcal{D}_{\text{cal}}$), and test ($\mathcal{D}_{\text{test}}$) sets.
  - Exact `Decimal` rank computation $k = \lceil (n + 1)(1 - \alpha) \rceil$ for finite-sample conformal quantiles without floating-point ceiling overshoot, retaining calibration outliers and clamping spread lower bounds at `0.0` bps.
- **Phase 4 — Valuation Bridge & Local Flask Workbench ([bridge.py](src/credence/bridge.py), [web/](src/credence/web/))**:
  - Staged `BridgedAnalysisResult` separating risk-free baseline, Stage 1 comparable spread, Stage 2 conformal intervals, and Stage 3 implied bond prices.
  - Supports `"annual_effective"` and `"nominal_periodic"` risk-free + spread compounding conventions with consistent risk-free baseline conversion and monotonic spread-to-price interval inversion.
  - Local Flask workbench (`/`, `/calibration`, `/health`) backed by an immutable startup calibration state (`CredenceAppState`), strict form validation (no silent zero-coercion of required coupons), and zero per-request recalibration.
- **Phase 5 — Deterministic Stress Testing & Scenario Analysis ([stress.py](src/credence/stress.py), integrated into [web/](src/credence/web/))**:
  - Evaluates parallel risk-free rate shifts ($\pm 2,500$ bps max) and credit-spread shifts ($\pm 5,000$ bps max) across 10 preset scenarios or custom `ScenarioSpec` sequences.
  - Preserves negative post-shock spreads with explicit warnings (no silent zero-flooring), isolates invalid domain/overflow scenarios per scenario, verifies abstained baseline compounding assumptions, and labels shifted bands as uncalibrated deterministic sensitivity bands.

---

## 3. Technical Architecture

```text
  [BondSpec + CreditMetadata]       [Synthetic Universe (800 obs / 80 issuers)]
              │                                        │
              ▼                                        ▼ split_observations()
   (Phase 1) value_bond()              ┌───────────────┴───────────────┬──────────────┐
   Risk-Free Baseline (0 bps)          ▼                               ▼              ▼
              │                     D_ref (400)                     D_cal (200)    D_test (200)
              │                        │                               │              │
              │                        └───────► (Phase 3) calibrate_conformal_predictor() ◄──┘
              │                                            │ (Frozen ConformalConfig)
              ▼                                            ▼
   (Phase 4) bridge.run_staged_bond_analysis() ◄──── ConformalCalibrator
              ├── Stage 1: estimate_comparable_spread() + analyze_top_k_sensitivity()
              ├── Stage 2: predict_conformal_interval()   [or Abstain -> implied_pricing=None]
              └── Stage 3: implied point & inverted price intervals
              │
              ▼
   (Phase 5) stress.run_stress_suite()
              ├── Reprices Risk-Free Baseline under Δr_rf
              ├── Reprices Credit Point & Sensitivity Bands under (Δr_rf, Δs) [if predicted]
              └── Preserves abstention / isolates per-scenario domain errors
              │
              ▼
   Flask Web UI (/, /calibration, /health) with immutable CredenceAppState
```

**Frozen Configuration Guarantee**:
`ConformalCalibrator` does not store the estimator hyperparameters used to compute calibration residuals. `CredenceAppState` (and `run_staged_bond_analysis()`) binds the exact same `ConformalConfig` (`EstimatorConfig` and `SimilarityConfig`) used during calibration to every user prediction and ignores tampered client-submitted estimator parameters.

---

## 4. Bond Valuation Methodology (Phase 1)

Implemented in [schemas.py](src/credence/schemas.py), [cashflows.py](src/credence/cashflows.py), and [valuation.py](src/credence/valuation.py):

- **Day-Count Convention**: `"ACT/365F"` (Actual/365 Fixed):

  $$
  t = \frac{(\text{end date} - \text{start date}).\text{days}}{365.0}
  $$

- **Discount Factor**: Cash flows are discounted with an **annual effective** rate $r_{\text{eff}} > -1.0$:

  $$
  DF(r_{\text{eff}}, t) = \frac{1}{(1 + r_{\text{eff}})^t}
  $$

- **Coupon Schedule**: Generated backwards from `maturity_date` in integer steps of $12 / f$ months ($f \in \lbrace 1, 2, 4 \rbrace$) to prevent calendar-day drift across shorter months; preserves end-of-month (EOM) schedules when `maturity_date` is the last day of its month.
- **Accrued Interest & Clean Price**:

  $$
  \text{Accrued Interest} = \text{face value} \times c \times t_{\text{ACT/365F}}(\text{accrual start}, \text{settlement date})
  $$

  $$
  \text{Dirty Price} = \sum_{CF_i > \text{settlement}} CF_i \cdot DF(r_{\text{eff}}, t_i), \qquad \text{Clean Price} = \text{Dirty Price} - \text{Accrued Interest}
  $$

  Settling directly on `issue_date` or on a coupon date yields `0.0` accrued interest and excludes the cash flow on the settlement date.

See also: [docs/comparable_engine.md](docs/comparable_engine.md) and [docs/valuation_bridge.md](docs/valuation_bridge.md).

---

## 5. Comparable Instrument Inference (Phase 2 & 2.1)

Implemented in [comparables.py](src/credence/comparables.py) and documented in [docs/comparable_engine.md](docs/comparable_engine.md):

- **Bounded Multi-Feature Similarity** ($S(t, c) \in [0, 1]$):
  Default feature weights sum to `1.0`: `credit_rating` (`0.30`), `remaining_maturity_years` (`0.25`), `sector` (`0.15`), `seniority` (`0.15`), `instrument_type` (`0.10`), and `coupon_rate` (`0.05`).
  - Hard-excludes cross-tier seniorities (`senior` vs `subordinated`) and cross-group instrument types (e.g., `fixed_rate_bullet` vs `callable_bond`, `floating_rate_note`, `convertible_bond`) by default.
  - Excludes observations failing `min_feature_coverage` (`0.50`) or `min_similarity` (`0.50` default), self-matches, and duplicate `instrument_id`s (retaining the latest `observation_date`).
  - Renormalizes weights over mutually observed features and applies a mild coverage penalty (`missing_feature_penalty = 0.25`) so missing values are never coerced to zero.
- **Deterministic Top-$K$ & Robust Estimator**:
  Uses `heapq.nsmallest` in $O(N \log K)$ time, normalizes $u_i = s_i^p$ (where $p$ is `weight_power`), applies proportional water-filling issuer concentration caps (`max_issuer_weight=0.40` default, relaxing automatically to $1 / M$ with an explicit warning when distinct issuers $M$ make a lower cap infeasible), and computes the **similarity-weighted median** and **Weighted MAD**.
- **Diagnostics**:
  Reports Effective Sample Size ($\text{ESS} = 1 / \sum w_i^2$), largest issuer/observation weights, potential majority-outlier / bimodal warnings, Top-$K$ sensitivity across $K \in \lbrace 3, 5, 10, 20 \rbrace$, and non-destructive outlier diagnostics (`robust_z_score`):

  $$
  z_{\text{robust}} = \frac{\lvert s_i - \text{median spread} \rvert}{1.4826 \cdot \max(\text{weighted mad},\; 5.0\text{ bps})}
  $$

  where $s_i$ is the comparable's observed spread, `median_spread` is the similarity-weighted median spread, and `weighted_mad` is the Weighted MAD (floored at `5.0` bps via `outlier_mad_floor_bps`). An observation is flagged as an outlier when $z_{\text{robust}} \ge 3.0$.

---

## 6. Split-Conformal Uncertainty Calibration (Phase 3)

Implemented in [conformal.py](src/credence/conformal.py) and documented in [docs/conformal_calibration.md](docs/conformal_calibration.md):

- **Zero-Leakage Separation**: `split_observations()`, `calibrate_conformal_predictor()`, and `evaluate_conformal_coverage()` enforce strict `instrument_id` disjointness across $\mathcal{D}_{\text{ref}}$, $\mathcal{D}_{\text{cal}}$, and $\mathcal{D}_{\text{test}}$.
- **Nonconformity Score & Finite-Sample Quantile**:

  $$
  R_i = \lvert y_i - \hat{\mu}(x_i; \mathcal{D}_{\text{ref}}) \rvert, \qquad k = \lceil (n + 1)(1 - \alpha) \rceil, \qquad \hat{q}_{1-\alpha} = R_{(k)}
  $$

  computed using `Decimal` arithmetic (`compute_finite_sample_conformal_quantile()`) for default nominal levels `(0.90, 0.95)`.
- **Interval Construction & Abstention**:

  $$
  \text{lower} = \max(0.0,\; \hat{\mu}(x) - \hat{q}_{1-\alpha}), \qquad \text{upper} = \hat{\mu}(x) + \hat{q}_{1-\alpha}
  $$

  Under exchangeability conditional on $\mathcal{D}_{\text{ref}}$, marginal coverage satisfies:

  $$
  \mathbb{P}\!\left(Y_{\text{new}} \in \hat{C}_{1-\alpha}(X_{\text{new}})\right) \ge 1 - \alpha
  $$

  If Phase 2 lacks sufficient comparables, usable calibration size $n < n_{\min}$ (where $n_{\min}$ is `min_calibration_size`), or $k > n$, prediction **abstains** (`is_predicted=False`) rather than fabricating bounds.

---

## 7. Valuation Bridge & Compounding Conventions (Phase 4)

Implemented in [bridge.py](src/credence/bridge.py) and [web/](src/credence/web/), documented in [docs/valuation_bridge.md](docs/valuation_bridge.md):

- **`bond_to_observation(bond, metadata)`**: Maps `BondSpec` + `CreditMetadata` into an `InstrumentObservation`, computing `remaining_maturity_years` via Phase 1 `year_fraction(..., convention=bond.day_count_convention)` and keeping `metadata.is_synthetic` explicit.
- **Compounding Conventions (`spread_to_annual_effective_rate()`)**:
  - `"annual_effective"` (default) combines risk-free rate $r_{\text{rf}}$ and credit spread $s_{\text{bps}}$ additively, and uses $r_{\text{rf}}$ directly for the baseline:

    $$
    r_{\text{eff}} = r_{\text{rf}} + \frac{s_{\text{bps}}}{10,000}
    $$

  - `"nominal_periodic"` compounds at `coupon_frequency` $f \in \lbrace 1, 2, 4 \rbrace$, and converts the risk-free baseline consistently at $s_{\text{bps}} = 0$:

    $$
    r_{\text{eff}} = \left(1 + \frac{r_{\text{rf}} + s_{\text{bps}} / 10,000}{f}\right)^f - 1, \qquad r_{\text{rf, eff}} = \left(1 + \frac{r_{\text{rf}}}{f}\right)^f - 1
    $$

- **Monotonic Price Inversion**:
  Because bond present value decreases strictly with discount rate for positive cash flows, spread interval $[s_{\text{lower}}, s_{\text{upper}}]$ inverts into price bounds:

  $$
  \text{price}_{\text{lower}} = \text{price}(s_{\text{upper}}), \qquad \text{price}_{\text{upper}} = \text{price}(s_{\text{lower}})
  $$

- **Startup Web State ([state.py](src/credence/web/state.py))**:
  Initializes once at startup (`n_observations=800`, `n_issuers=80`, `data_seed=42`, `split_seed=2026`, `400` reference / `200` calibration / `200` test observations, `top_k=7`, `min_similarity=0.50`, `max_issuer_weight=0.40`, `min_calibration_size=30`).

---

## 8. Stress Testing & Scenario Analysis (Phase 5)

Implemented in [stress.py](src/credence/stress.py), integrated in [routes.py](src/credence/web/routes.py) and [index.html](src/credence/web/templates/index.html), and documented in [docs/stress_testing.md](docs/stress_testing.md):

- **Shock Bounds**: `ScenarioSpec` enforces finite shocks bounded within `MAX_RATE_SHOCK_BPS = 2,500.0` bps ($\pm 2,500$ bps / $\pm 25\%$) and `MAX_SPREAD_SHOCK_BPS = 5,000.0` bps ($\pm 5,000$ bps / $\pm 50\%$).
- **10 Deterministic Preset Scenarios (`default_preset_scenarios()`)**:
  `Baseline (0 / 0 bps)`, `Rate Rally (-100 bps)`, `Rate Hike (+100 bps)`, `Rate Shock (+200 bps)`, `Spread Tightening (-50 bps)`, `Spread Widening (+100 bps)`, `Spread Stress (+250 bps)`, `Flight to Quality (-50 RF / +150 Spread)`, `Stagflation (+100 RF / +200 Spread)`, and `Severe Combined Stress (+200 RF / +300 Spread)`.
- **Financial & Statistical Safeguards**:
  - Delegates every rate conversion and bond repricing to `spread_to_annual_effective_rate()` and `value_bond()`.
  - Does **not** recalibrate conformal quantiles under shock (`is_calibrated_under_shock=False`, labeled `"uncalibrated deterministic sensitivity bands"`).
  - Does **not** silently clamp negative post-shock spreads to zero (preserves raw negative spread and emits explicit warnings).
  - When base `analysis.implied_pricing` is `None` (abstained), callers must provide `compounding_convention` explicitly, supplied `annual_risk_free_rate` is verified against `risk_free_baseline.bond.annual_discount_rate` within `RISK_FREE_BASELINE_TOLERANCE = 1e-12`, only the shocked risk-free baseline is repriced (`status="abstained_baseline"`), and credit outputs stay `None` / empty.
  - Captures `(TypeError, ValueError, OverflowError)` per scenario (`status="invalid_domain"`) without aborting valid scenarios, and isolates suite failures in the web route (`_evaluate_stress_suite_safely()`) so Stage 0–3 valuation still returns HTTP `200`.

---

## 9. Installation Instructions (Windows)

Requires **Python 3.12+** (verified on Python `3.12.3`) and standard Python `venv` / `pip`.

From PowerShell in the repository root (`credence`):

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pinned dependencies in [requirements.txt](requirements.txt):
- `numpy==2.2.6`
- `Flask==3.1.1`
- `pytest==8.4.1`
- `pandas==2.3.1`

---

## 10. Running the Flask Application

### One-Command Windows Launch (`run.ps1`)

From PowerShell in the repository root, run the automated setup and launcher script [run.ps1](run.ps1), which creates `.venv` if needed, installs exact pinned packages from [requirements.txt](requirements.txt), automatically initializes the synthetic reference/calibration dataset at startup, and serves the app at `http://127.0.0.1:5000`:

```powershell
.\run.ps1
```

If local PowerShell execution policy restricts running `.ps1` scripts directly:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

To verify environment setup and synthetic calibration initialization without starting the blocking server:

```powershell
.\run.ps1 -CheckOnly
```

### Manual Launch (`run_app.py`)

Alternatively, launch the local web server directly via [run_app.py](run_app.py) (which automatically adds `src/` to `sys.path`):

```powershell
.\.venv\Scripts\python.exe run_app.py
```

Or with the virtual environment activated:

```powershell
python run_app.py
```

The server listens on **`http://127.0.0.1:5000`** (`debug=False`) and exposes:
- `GET /` and `POST /` — Interactive valuation workbench (Stage 0 contractual risk-free baseline, Stage 1 comparable spread + diagnostics, Stage 2 conformal spread intervals, Stage 3 implied credit valuation, and Phase 5 stress testing & sensitivity bands).
- `GET /calibration` — Startup synthetic conformal split summary, empirical test-set coverage report, and frozen estimator/conformal parameters.
- `GET /health` — Lightweight JSON status endpoint (`status`, `is_calibrated`, `reference_pool_size`, `calibration_sample_size`, `test_sample_size`, `synthetic_data_only`).

### Docker Container

[Dockerfile](Dockerfile) builds a lightweight non-root image on `python:3.12.3-slim`, installs only [requirements.txt](requirements.txt), binds Flask to `0.0.0.0:5000`, and defines a `/health` check:

```powershell
docker build -t credence .
docker run --rm -p 5000:5000 credence
```

Then open **`http://127.0.0.1:5000`** in your browser.

### Running Examples & Benchmarks

With `PYTHONPATH` pointed at `src`:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe examples/comparable_spread_integration.py
.\.venv\Scripts\python.exe examples/conformal_calibration_experiment.py
.\.venv\Scripts\python.exe benchmarks/benchmark_comparables.py
```

---

## 11. Running Tests (Including Optimized Mode)

[pyproject.toml](pyproject.toml) configures `pythonpath = ["src"]` and `testpaths = ["tests"]`.

### Standard Mode
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Expected result: **`139 passed`** across all 8 test modules (`test_bridge.py`, `test_cashflows.py`, `test_comparables.py`, `test_conformal.py`, `test_stress.py`, `test_synthetic_data.py`, `test_valuation.py`, and `test_web.py`).

### Python Optimized Mode (`-O`)
Run with Python's `-O` flag (which strips `assert` statements inside runtime code paths so tests also confirm production validation relies on explicit checks rather than `assert`):

```powershell
.\.venv\Scripts\python.exe -O -m pytest -q
```
Note: Running `pytest` under `python -O` emits pytest's standard `PytestConfigWarning` noting that `assert` statements in test modules are ignored by Python `-O`, while confirming runtime module code paths initialize, validate, and execute without relying on `assert`.

---

## 12. Limitations & Assumptions

1. **Synthetic Data & Non-Market Scope**: [synthetic_data.py](src/credence/synthetic_data.py) generates spreads from an additive structural model plus Gaussian noise and positive outliers. Calibrated quantiles and web diagnostics reflect exchangeable synthetic data only and do **not** validate live market pricing or coverage.
2. **Illustrative Benchmark Rate**: `annual_risk_free_rate` is a single flat scalar entered by the user rather than a bootstrapped sovereign zero or par yield curve.
3. **Contractual Simplifications (Phase 1)**: Assumes unadjusted calendar coupon dates without holiday calendars or business-day rolling, `"ACT/365F"` day-count only, regular un-prorated coupon periods (`coupon_frequency` in `{1, 2, 4}`), and fixed bullet cash flows without embedded option exercise.
4. **Observation Schema Gap**: `InstrumentObservation` does not model bond redemption premiums (`redemption_value != face_value`) or `coupon_frequency`; comparable similarity therefore does not match on those two contractual terms even though Phase 1 prices them.
5. **Marginal vs. Conditional Conformal Coverage**: Split conformal prediction guarantees marginal finite-sample coverage under exchangeability, not conditional coverage per rating/sector/maturity bucket, and loses guarantees under credit crises or distribution shifts.
6. **Stress-Testing Scope**: Phase 5 models flat parallel shifts in risk-free rate and credit spread only—no curve twists, key-rate durations, rating-migration modeling, or macro rate-spread correlation. Shifted intervals under stress have no conformal coverage guarantees.
7. **Web UI Input Limits**: [forms.py](src/credence/web/forms.py) caps UI rates at `MAX_DECIMAL_RATE = 10.0` (1,000% p.a. decimal) and notional values at `MAX_NOTIONAL_VALUE = 1e15` to keep cash-flow and discount arithmetic well inside `float64` precision.

---

## 13. Project Structure

```text
credence/
├── Dockerfile                           # Reproducible python:3.12.3-slim Flask container
├── README.md                            # Project overview, methodology, and usage guide
├── SUBMISSION.md                        # Yubi Campus Challenge submission (<= 800 words)
├── pyproject.toml                       # Pytest pythonpath and testpaths config
├── requirements.txt                     # Pinned Python dependencies
├── run.ps1                              # One-command Windows venv/install/launch script
├── run_app.py                           # Local Flask app launcher (127.0.0.1:5000)
├── benchmarks/
│   └── benchmark_comparables.py         # CPU scaling benchmark for Phase 2 retrieval
├── docs/
│   ├── comparable_engine.md             # Phase 2 & 2.1 specification
│   ├── conformal_calibration.md         # Phase 3 split-conformal specification
│   ├── stress_testing.md                # Phase 5 deterministic stress-testing spec
│   └── valuation_bridge.md              # Phase 4 bridge & conventions spec
├── examples/
│   ├── comparable_spread_integration.py # Phase 2 + BondSpec integration example
│   └── conformal_calibration_experiment.py # Phase 3 empirical coverage script
├── src/
│   └── credence/
│       ├── __init__.py                  # Public exports for Phase 1–3 modules
│       ├── bridge.py                    # Phase 4 staged valuation bridge & conventions
│       ├── cashflows.py                 # Phase 1 coupon schedule, ACT/365F, accrued interest
│       ├── comparables.py               # Phase 2/2.1 similarity, weighting, diagnostics
│       ├── conformal.py                 # Phase 3 3-way split, quantiles, interval prediction
│       ├── schemas.py                   # Validated immutable dataclasses across Phases 1–3
│       ├── stress.py                    # Phase 5 deterministic stress-testing engine
│       ├── synthetic_data.py            # Reproducible synthetic bond observation generator
│       ├── valuation.py                 # Phase 1 discount_factor() and value_bond()
│       └── web/
│           ├── __init__.py              # Flask app factory (create_app)
│           ├── forms.py                 # Strict HTML form parsing & validation
│           ├── routes.py                # /, /calibration, /health endpoints
│           ├── state.py                 # Immutable startup CredenceAppState
│           ├── static/
│           │   └── styles.css           # Local CSS (no external frameworks/CDNs)
│           └── templates/
│               ├── base.html            # Shared page chrome & synthetic-data banner
│               ├── calibration.html     # /calibration diagnostics view
│               └── index.html           # Main workbench & Phase 5 stress UI
└── tests/
    ├── test_bridge.py                   # Phase 4 bridge unit tests
    ├── test_cashflows.py                # Phase 1 cash-flow & BondSpec tests
    ├── test_comparables.py              # Phase 2 & 2.1 unit tests
    ├── test_conformal.py                # Phase 3 conformal calibration & coverage tests
    ├── test_stress.py                   # Phase 5 stress-testing unit & regression tests
    ├── test_synthetic_data.py           # Synthetic generator reproducibility tests
    ├── test_valuation.py                # Phase 1 discounting & valuation tests
    └── test_web.py                      # Flask app, validation, & Phase 5 UI tests
```
