"""Fixed-income coupon schedule generation, day-count conventions, and cash flows.

Conventions & Simplifications
-----------------------------
1. **Unadjusted Calendar Dates**: Coupon dates follow actual calendar dates
   without business-day rolling or holiday calendars.
2. **Backward Schedule Generation**: Coupon dates are stepped backwards from
   `maturity_date` in integer multiples of `12 // coupon_frequency` months.
   Stepping from `maturity_date` (rather than iteratively from intermediate
   clamped dates) prevents anchor-day drift across short months like February.
3. **End-of-Month (EOM) Consistency**: If `maturity_date` is the last calendar
   day of its month (e.g., Feb 28/29, Apr 30, Aug 31), all scheduled coupon
   dates snap to the last calendar day of their respective months. Otherwise,
   each date keeps `maturity_date.day` clamped to the target month's length.
4. **Regular Periodic Coupons**: Every scheduled coupon payment strictly after
   `settlement_date` pays `face_value * annual_coupon_rate / coupon_frequency`.
   Irregular first stub periods (when `issue_date` does not align with the
   backward grid) are not pro-rated.
5. **ACT/365 Fixed (`"ACT/365F"`)**: Year fraction is always
   `(end_date - start_date).days / 365.0`, including across leap years.
6. **Accrued Interest (`ACT/365F`)**: Accrued interest equals
   `face_value * annual_coupon_rate * year_fraction(accrual_start, settlement_date)`,
   where `accrual_start` is the latest coupon date `<= settlement_date` (or
   `issue_date` if before the first coupon). Settling on a coupon date or on
   `issue_date` yields `0.0` accrued interest, and the coupon on `settlement_date`
   is excluded from future cash flows.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime

from credence.schemas import (
    SUPPORTED_COUPON_FREQUENCIES,
    SUPPORTED_DAY_COUNT_CONVENTIONS,
    BondSpec,
    CashFlow,
)


def _check_date(value: date, name: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{name} must be a datetime.date, got {type(value).__name__}.")


def _check_bond(bond: object) -> BondSpec:
    if not isinstance(bond, BondSpec):
        raise TypeError(f"bond must be a BondSpec instance, got {type(bond).__name__}.")
    return bond


def _validate_schedule(schedule: object) -> tuple[date, ...]:
    if not isinstance(schedule, (tuple, list)):
        raise TypeError(
            "schedule must be a tuple or list of datetime.date objects, "
            f"got {type(schedule).__name__}."
        )
    for item in schedule:
        _check_date(item, "schedule item")
    return tuple(schedule)


def year_fraction(
    start_date: date,
    end_date: date,
    convention: str = "ACT/365F",
) -> float:
    """Compute the year fraction between two calendar dates.

    Under `"ACT/365F"` (Actual/365 Fixed), the year fraction is the exact
    number of calendar days between `start_date` and `end_date` divided by `365.0`,
    regardless of leap years.
    """
    _check_date(start_date, "start_date")
    _check_date(end_date, "end_date")
    if not isinstance(convention, str):
        raise TypeError(
            f"convention must be a str, got {type(convention).__name__}."
        )
    if convention not in SUPPORTED_DAY_COUNT_CONVENTIONS:
        raise ValueError(
            f"Unsupported day-count convention {convention!r}. "
            f"Supported: {SUPPORTED_DAY_COUNT_CONVENTIONS}."
        )
    if end_date < start_date:
        raise ValueError(
            f"end_date ({end_date}) must not precede start_date ({start_date})."
        )
    return (end_date - start_date).days / 365.0


def subtract_months(
    anchor_date: date,
    months: int,
    preserve_eom: bool = False,
) -> date:
    """Step backwards by an exact number of months from `anchor_date`.

    If `preserve_eom` is True, the returned date is always the last calendar day
    of the target month. Otherwise, the day is `min(anchor_date.day, last_day)`.
    """
    _check_date(anchor_date, "anchor_date")
    if isinstance(months, bool) or not isinstance(months, int):
        raise TypeError(f"months must be an int, got {type(months).__name__}.")
    if months < 0:
        raise ValueError(f"months must be a non-negative integer, got {months!r}.")
    if not isinstance(preserve_eom, bool):
        raise TypeError(
            f"preserve_eom must be a bool, got {type(preserve_eom).__name__}."
        )

    total_months = anchor_date.year * 12 + (anchor_date.month - 1) - months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    _, last_day = calendar.monthrange(target_year, target_month)
    target_day = last_day if preserve_eom else min(anchor_date.day, last_day)
    return date(target_year, target_month, target_day)


def generate_coupon_schedule(
    issue_date: date,
    maturity_date: date,
    coupon_frequency: int,
) -> tuple[date, ...]:
    """Generate sorted, duplicate-free coupon dates backwards from maturity.

    Returns all scheduled coupon payment dates strictly after `issue_date` up
    to and including `maturity_date`.
    """
    _check_date(issue_date, "issue_date")
    _check_date(maturity_date, "maturity_date")
    if issue_date >= maturity_date:
        raise ValueError(
            f"issue_date ({issue_date}) must be strictly before maturity_date ({maturity_date})."
        )
    if isinstance(coupon_frequency, bool) or not isinstance(coupon_frequency, int):
        raise TypeError(
            "coupon_frequency must be an int in {1, 2, 4}, "
            f"got {type(coupon_frequency).__name__}."
        )
    if coupon_frequency not in SUPPORTED_COUPON_FREQUENCIES:
        raise ValueError(
            f"coupon_frequency must be one of {SUPPORTED_COUPON_FREQUENCIES}, "
            f"got {coupon_frequency!r}."
        )

    months_per_period = 12 // coupon_frequency
    _, maturity_month_last_day = calendar.monthrange(
        maturity_date.year, maturity_date.month
    )
    preserve_eom = maturity_date.day == maturity_month_last_day

    dates: list[date] = []
    step = 0
    while True:
        candidate = subtract_months(
            maturity_date,
            step * months_per_period,
            preserve_eom=preserve_eom,
        )
        if candidate <= issue_date:
            break
        dates.append(candidate)
        step += 1

    # Deduplicate and sort chronologically as an explicit invariant safeguard.
    return tuple(sorted(set(dates)))


def previous_coupon_or_issue_date(
    bond: BondSpec,
    schedule: tuple[date, ...] | None = None,
) -> date:
    """Return the accrual start date for `bond.settlement_date`.

    This is the most recent coupon date on or before `settlement_date`, or
    `bond.issue_date` if `settlement_date` precedes the first coupon date.
    """
    _check_bond(bond)
    full_schedule = (
        _validate_schedule(schedule)
        if schedule is not None
        else generate_coupon_schedule(
            bond.issue_date, bond.maturity_date, bond.coupon_frequency
        )
    )
    accrual_start = bond.issue_date
    for coupon_date in full_schedule:
        if coupon_date <= bond.settlement_date:
            accrual_start = coupon_date
        else:
            break
    return accrual_start


def compute_accrued_interest(
    bond: BondSpec,
    schedule: tuple[date, ...] | None = None,
) -> float:
    """Compute accrued interest at `bond.settlement_date` under `ACT/365F`.

    Assumes linear ACT/365F accrual:
        accrued_interest = face_value * annual_coupon_rate * (days_accrued / 365)

    Returns `0.0` for zero-coupon bonds, settlement on `issue_date`, or
    settlement exactly on a scheduled coupon payment date.
    """
    _check_bond(bond)
    validated_schedule = _validate_schedule(schedule) if schedule is not None else None
    if bond.annual_coupon_rate == 0.0:
        return 0.0

    accrual_start = previous_coupon_or_issue_date(bond, schedule=validated_schedule)
    if accrual_start == bond.settlement_date:
        return 0.0

    accrual_yf = year_fraction(
        accrual_start,
        bond.settlement_date,
        convention=bond.day_count_convention,
    )
    return bond.face_value * bond.annual_coupon_rate * accrual_yf


def generate_future_cash_flows(
    bond: BondSpec,
    schedule: tuple[date, ...] | None = None,
) -> tuple[CashFlow, ...]:
    """Generate all future coupon and principal cash flows after `settlement_date`.

    - Any coupon date `<= settlement_date` (including settling on a coupon date)
      is excluded from future cash flows.
    - Principal (`bond.redemption_value`) is paid exactly once at `maturity_date`.
    - Zero-coupon bonds (`annual_coupon_rate == 0.0`) emit a single redemption
      cash flow at `maturity_date`.
    - Optionally accepts a precomputed `schedule` from `generate_coupon_schedule`
      to avoid redundant schedule generation during valuation.
    """
    _check_bond(bond)
    if bond.redemption_value is None:
        raise ValueError("bond.redemption_value must not be None.")

    if bond.annual_coupon_rate == 0.0:
        return (
            CashFlow(
                payment_date=bond.maturity_date,
                coupon_amount=0.0,
                principal_amount=bond.redemption_value,
                total_amount=bond.redemption_value,
            ),
        )

    full_schedule = (
        _validate_schedule(schedule)
        if schedule is not None
        else generate_coupon_schedule(
            bond.issue_date, bond.maturity_date, bond.coupon_frequency
        )
    )
    future_dates = tuple(d for d in full_schedule if d > bond.settlement_date)
    periodic_coupon = (
        bond.face_value * bond.annual_coupon_rate / bond.coupon_frequency
    )

    cash_flows: list[CashFlow] = []
    for payment_date in future_dates:
        principal = (
            bond.redemption_value if payment_date == bond.maturity_date else 0.0
        )
        cash_flows.append(
            CashFlow(
                payment_date=payment_date,
                coupon_amount=periodic_coupon,
                principal_amount=principal,
                total_amount=periodic_coupon + principal,
            )
        )
    return tuple(cash_flows)
