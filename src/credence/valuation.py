"""Deterministic discounted cash-flow (DCF) bond valuation.

Conventions
-----------
- **Discounting**: Annual effective discount rate `r` (expressed as a decimal).
  Each future cash flow `CF_i` occurring at `t_i = year_fraction(settlement, date_i)`
  is discounted as:

      DF(t_i) = 1 / (1 + r) ** t_i
      PV_i    = CF_i * DF(t_i)

  Note that `r` is an **annual effective** rate rather than a nominal
  bond-equivalent yield compounded at `coupon_frequency` (`f`). For `f > 1`, a
  nominal yield `y` has a higher effective annual rate `(1 + y / f) ** f - 1`
  than `y`; therefore passing `annual_discount_rate = annual_coupon_rate` on a
  semiannual or quarterly coupon bond does not yield exact par pricing on
  coupon dates unless `y` is first converted to annual effective form
  (`r_eff = (1 + y / f) ** f - 1`) and ignoring calendar day-count differences.
  Discount rates `r <= -1.0` or non-finite values are rejected because
  `(1 + r) ** t_i` is zero, negative-based fractional (complex), or undefined.
- **Price Conventions**:
  - `dirty_price`: Sum of present values of all future cash flows (`PV_i`).
  - `accrued_interest`: Interest accrued from the previous coupon date (or
    `issue_date`) to `settlement_date` under `ACT/365F`.
  - `clean_price`: `dirty_price - accrued_interest`.
"""

from __future__ import annotations

import math

from credence.cashflows import (
    compute_accrued_interest,
    generate_coupon_schedule,
    generate_future_cash_flows,
    year_fraction,
)
from credence.schemas import BondSpec, ValuationResult, ValuedCashFlow


def discount_factor(annual_discount_rate: float, year_fraction_value: float) -> float:
    """Compute the annual-effective discount factor `1 / (1 + r) ** t`.

    Parameters
    ----------
    annual_discount_rate:
        Annual effective discount rate as a decimal (`r > -1.0`, finite).
    year_fraction_value:
        Non-negative year fraction from settlement to cash-flow date.
    """
    if isinstance(annual_discount_rate, bool) or not isinstance(
        annual_discount_rate, (int, float)
    ):
        raise TypeError(
            "annual_discount_rate must be a real number, "
            f"got {type(annual_discount_rate).__name__}."
        )
    if isinstance(year_fraction_value, bool) or not isinstance(
        year_fraction_value, (int, float)
    ):
        raise TypeError(
            "year_fraction_value must be a real number, "
            f"got {type(year_fraction_value).__name__}."
        )

    r = float(annual_discount_rate)
    t = float(year_fraction_value)

    if not math.isfinite(r) or r <= -1.0:
        raise ValueError(
            "annual_discount_rate must be finite and strictly greater than -1.0, "
            f"got {annual_discount_rate!r}."
        )
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(
            f"year_fraction_value must be finite and non-negative, got {year_fraction_value!r}."
        )

    return 1.0 / ((1.0 + r) ** t)


def value_bond(bond: BondSpec) -> ValuationResult:
    """Value a fixed-rate bond by discounting all future cash flows to settlement."""
    if not isinstance(bond, BondSpec):
        raise TypeError(f"bond must be a BondSpec instance, got {type(bond).__name__}.")

    schedule = (
        None
        if bond.annual_coupon_rate == 0.0
        else generate_coupon_schedule(
            bond.issue_date, bond.maturity_date, bond.coupon_frequency
        )
    )
    future_cash_flows = generate_future_cash_flows(bond, schedule=schedule)

    valued_flows: list[ValuedCashFlow] = []
    for cf in future_cash_flows:
        t = year_fraction(
            bond.settlement_date,
            cf.payment_date,
            convention=bond.day_count_convention,
        )
        df = discount_factor(bond.annual_discount_rate, t)
        pv = cf.total_amount * df
        valued_flows.append(
            ValuedCashFlow(
                payment_date=cf.payment_date,
                year_fraction=t,
                coupon_amount=cf.coupon_amount,
                principal_amount=cf.principal_amount,
                total_amount=cf.total_amount,
                discount_factor=df,
                present_value=pv,
            )
        )

    dirty_price = math.fsum(vcf.present_value for vcf in valued_flows)
    accrued_interest = compute_accrued_interest(bond, schedule=schedule)
    clean_price = dirty_price - accrued_interest

    return ValuationResult(
        bond=bond,
        cash_flows=tuple(valued_flows),
        dirty_price=dirty_price,
        accrued_interest=accrued_interest,
        clean_price=clean_price,
    )
