# Credence — Yubi Engineering Campus Challenge Submission

- **Selected Problem:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
- **Candidate Name:** Veeti Dewangan | **Institution:** VIT Bhopal University | **Roll Number:** 23BAI10100
- **GitHub URL:** `[GITHUB_REPO_URL — no git remote configured yet]`
- **Target Commit SHA:** Final SHA will be supplied separately in the coordinator submission after freezing the repository.

---

## 1. Problem Definition
Illiquid corporate bonds lack frequent market quotes. Contractual cash-flow discounting alone omits credit spreads, while comparable lookups lack finite-sample uncertainty bounds and can fabricate unreliable prices when comparables are scarce or stressed. Credence separates contractual valuation, comparable spread inference, conformal intervals, implied pricing, and deterministic stress analysis into auditable stages.

## 2. Solution Approach & Use Case
**Use Case:** Pricing an unquoted 5-year `BBB+` corporate bullet bond given an illustrative benchmark risk-free rate (`5.5%`) and compounding convention (`annual_effective` or `nominal_periodic`).

Credence runs five stages: (1) Phase 1 `ACT/365F` cash-flow discounting (`cashflows.py`, `valuation.py`); (2) Phase 2/2.1 top-$K$ comparable retrieval with missing-feature renormalization, water-filling issuer caps, weighted median/MAD, outlier diagnostics, and $K$-sensitivity (`comparables.py`); (3) Phase 3 zero-leakage split-conformal spread intervals in exact `Decimal` ranks (`conformal.py`); (4) Phase 4 staged valuation bridge with explicit provenance and price-interval inversion (`bridge.py`); (5) Phase 5 parallel rate/spread stress tests (`stress.py`).

## 3. User Interface Design
The Flask app (`src/credence/web/`) uses local assets only (zero external CDNs/JS) and serves `/`, `/calibration`, and `/health`. The `/` workbench validates required coupons strictly without zero-coercion, separates Stage 0–3 outputs, shows an experimental synthetic-data banner, omits implied credit outputs on abstention, and renders Phase 5 tables labeled `uncalibrated deterministic sensitivity bands` with percentage-scaled deltas.

## 4. System Architecture & Technical Approach
An immutable startup `CredenceAppState` (`state.py`) generates `800` synthetic bonds (`data_seed=42`, `80` issuers), splits them disjointly (`400` reference / `200` calibration / `200` test, `split_seed=2026`), calibrates `90%`/`95%` quantiles under a frozen `ConformalConfig` (`top_k=7`, `min_similarity=0.50`, `max_issuer_weight=0.40`, `min_calibration_size=30`), and serves requests read-only. Every valuation reuses `run_staged_bond_analysis()` and passes `parsed.annual_risk_free_rate` and `parsed.compounding_convention` to `run_stress_suite()` inside an isolated route guard so stress errors never hide Stage 0–3 outputs.

## 5. Invariants, Concurrency & Edge Conditions
- **Immutability & Config Consistency:** Frozen dataclasses and `MappingProxyType` guard state; startup binds the exact calibration `EstimatorConfig` and `SimilarityConfig` to every prediction and ignores tampered client inputs.
- **Zero Leakage & Abstention:** Calibration IDs are rejected from reference/target queries; sparse pools propagate `implied_pricing=None` cleanly without fabricating prices.
- **Domain Isolation & Negative Spreads:** Stress shocks (`±2,500` bps RF, `±5,000` bps spread) never silently zero-floor negative post-shock spreads (emitting warnings instead) and isolate `(TypeError, ValueError, OverflowError)` per scenario (`invalid_domain`).

## 6. Empirical Benchmarks & Performance Metrics
Measured locally on **Windows 11 (`10.0.26200`, AMD64, 12 logical CPUs), Python `3.12.3`**:
- **Test Suite:** `139 passed` in `5.11s` (standard) and `4.82s` (`python -O`).
- **Flask Startup (`run_app`):** `1.85 s` total initialization (`800` synthetic bonds + calibration + evaluation).
- **Phase 2 Scaling (`benchmark_comparables.py`):** Retrieval / Estimate: `1k`: `6.22 / 5.38 ms`; `5k`: `32.03 / 31.60 ms`; `20k`: `146.50 / 131.46 ms`; `50k`: `804.05 / 721.54 ms`.
- **Phase 3 (`conformal_calibration_experiment.py`, `400/200/200`, `0.952 s`, `0.00%` abstention):** `90%` quantile `84.18 bps`, empirical `86.50%` (avg width `168.01 bps`); `95%` quantile `141.57 bps`, empirical `90.50%` (avg width `276.30 bps`), reflecting finite-sample variance on $n_{\text{test}}=200$.

## 7. Trade-Off Analysis & Scalability Limits
- **Linear Retrieval vs. ANN Index:** Exact $O(N \log K)$ linear scan guarantees deterministic reproducibility up to ~50k bonds (`~0.8s` retrieval) before pre-indexing is needed.
- **Synthetic Limitation:** Observations use `synthetic_data.py` (`is_synthetic=True`) with an additive structural model and illustrative flat benchmark rates—validating software invariants only, not real Yubi or market debt pricing.
- **Coverage & Stress Scope:** Split conformal guarantees *marginal* coverage only under unstressed exchangeability; `InstrumentObservation` omits coupon frequency and redemption premiums; Phase 5 applies parallel shifts only without rate-spread correlation or curve twists.

## 8. AI Assistance Audit Log
Used **ChatGPT** for architecture planning and **Antigravity** for modular implementation, test engineering, and independent read-only audits.

**Real Flaw Corrected (`src/credence/stress.py`):** Initial Phase 5 code silently defaulted `compounding_convention="annual_effective"` when `analysis.implied_pricing` was `None` (abstained) and accepted any caller-supplied `annual_risk_free_rate` without verifying agreement with `risk_free_baseline.bond.annual_discount_rate`, risking distorted zero-shock baseline deltas under `nominal_periodic`.

**Correction & Tests:** Updated `_resolve_risk_free_assumptions()` to require an explicit `compounding_convention` on abstained inputs and verify supplied rates (directly or via `spread_to_annual_effective_rate(..., 0.0)`) against the baseline within `RISK_FREE_BASELINE_TOLERANCE = 1e-12`, rejecting mismatches with `ValueError`. Added regression tests in `tests/test_stress.py` covering omitted conventions, mismatched rates across both conventions, and zero-shock baseline preservation.
