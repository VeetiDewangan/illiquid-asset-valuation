"""Unit tests for coupon schedule generation, ACT/365F day count, and cash flows."""

from datetime import date, datetime
import math

import pytest

from credence.cashflows import (
    compute_accrued_interest,
    generate_coupon_schedule,
    generate_future_cash_flows,
    previous_coupon_or_issue_date,
    subtract_months,
    year_fraction,
)
from credence.schemas import BondSpec


class TestYearFractionACT365F:
    def test_exact_non_leap_year(self) -> None:
        assert year_fraction(date(2025, 1, 1), date(2026, 1, 1)) == pytest.approx(1.0)

    def test_leap_year_uses_actual_days_over_365(self) -> None:
        # 2024 is a leap year (366 actual calendar days); ACT/365F still divides by 365.
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == pytest.approx(
            366.0 / 365.0
        )
        # Spanning Feb 29, 2024 directly.
        assert year_fraction(date(2024, 2, 28), date(2024, 3, 1)) == pytest.approx(
            2.0 / 365.0
        )

    def test_same_date_is_zero(self) -> None:
        assert year_fraction(date(2026, 5, 15), date(2026, 5, 15)) == 0.0

    def test_end_before_start_raises(self) -> None:
        with pytest.raises(ValueError, match="must not precede"):
            year_fraction(date(2026, 5, 16), date(2026, 5, 15))

    def test_unsupported_convention_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported day-count"):
            year_fraction(date(2026, 1, 1), date(2026, 6, 1), convention="30/360")

    def test_type_errors_for_year_fraction_and_schedule_helpers(self) -> None:
        with pytest.raises(TypeError, match="datetime.date"):
            year_fraction(datetime(2026, 1, 1), date(2026, 6, 1))
        with pytest.raises(TypeError, match="convention must be a str"):
            year_fraction(date(2026, 1, 1), date(2026, 6, 1), convention=365)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="months must be an int"):
            subtract_months(date(2026, 1, 1), True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="months must be an int"):
            subtract_months(date(2026, 1, 1), 1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-negative"):
            subtract_months(date(2026, 1, 1), -1)
        with pytest.raises(TypeError, match="preserve_eom must be a bool"):
            subtract_months(date(2026, 1, 1), 3, preserve_eom=1)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="coupon_frequency must be an int"):
            generate_coupon_schedule(date(2025, 1, 1), date(2027, 1, 1), True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="coupon_frequency"):
            generate_coupon_schedule(date(2025, 1, 1), date(2027, 1, 1), 12)
        with pytest.raises(ValueError, match="strictly before"):
            generate_coupon_schedule(date(2027, 1, 1), date(2027, 1, 1), 2)


class TestCouponScheduleGeneration:
    def test_annual_schedule(self) -> None:
        schedule = generate_coupon_schedule(
            issue_date=date(2024, 3, 15),
            maturity_date=date(2027, 3, 15),
            coupon_frequency=1,
        )
        assert schedule == (
            date(2025, 3, 15),
            date(2026, 3, 15),
            date(2027, 3, 15),
        )

    def test_semiannual_schedule(self) -> None:
        schedule = generate_coupon_schedule(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_frequency=2,
        )
        assert schedule == (
            date(2025, 7, 15),
            date(2026, 1, 15),
            date(2026, 7, 15),
            date(2027, 1, 15),
        )

    def test_quarterly_schedule(self) -> None:
        schedule = generate_coupon_schedule(
            issue_date=date(2026, 1, 10),
            maturity_date=date(2027, 1, 10),
            coupon_frequency=4,
        )
        assert schedule == (
            date(2026, 4, 10),
            date(2026, 7, 10),
            date(2026, 10, 10),
            date(2027, 1, 10),
        )

    def test_month_end_maturity_preserves_eom_without_drift(self) -> None:
        # Maturing on Aug 31 (month-end) steps cleanly to Feb 28/29 and Aug 31.
        schedule = generate_coupon_schedule(
            issue_date=date(2025, 8, 31),
            maturity_date=date(2028, 8, 31),
            coupon_frequency=2,
        )
        assert schedule == (
            date(2026, 2, 28),
            date(2026, 8, 31),
            date(2027, 2, 28),
            date(2027, 8, 31),
            date(2028, 2, 29),
            date(2028, 8, 31),
        )
        assert len(schedule) == len(set(schedule))

    def test_april_30_month_end_quarterly(self) -> None:
        schedule = generate_coupon_schedule(
            issue_date=date(2025, 4, 30),
            maturity_date=date(2026, 4, 30),
            coupon_frequency=4,
        )
        assert schedule == (
            date(2025, 7, 31),
            date(2025, 10, 31),
            date(2026, 1, 31),
            date(2026, 4, 30),
        )

    def test_leap_day_maturity_schedule(self) -> None:
        # Maturing on 2028-02-29 (EOM) preserves Feb 29 in leap years and Feb 28 otherwise.
        schedule = generate_coupon_schedule(
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            coupon_frequency=1,
        )
        assert schedule == (
            date(2025, 2, 28),
            date(2026, 2, 28),
            date(2027, 2, 28),
            date(2028, 2, 29),
        )

    def test_non_eom_day_30_clamps_only_february(self) -> None:
        # Day 30 is NOT month-end for January; non-Feb months keep day 30.
        schedule = generate_coupon_schedule(
            issue_date=date(2025, 1, 30),
            maturity_date=date(2026, 1, 30),
            coupon_frequency=4,
        )
        assert schedule == (
            date(2025, 4, 30),
            date(2025, 7, 30),
            date(2025, 10, 30),
            date(2026, 1, 30),
        )


class TestFutureCashFlowsAndAccrual:
    def test_excludes_past_coupons_and_pays_principal_once_at_maturity(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.08,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2026, 3, 1),
            maturity_date=date(2027, 1, 15),
            coupon_frequency=2,
            annual_discount_rate=0.07,
        )
        cfs = generate_future_cash_flows(bond)
        assert [cf.payment_date for cf in cfs] == [
            date(2026, 7, 15),
            date(2027, 1, 15),
        ]
        assert cfs[0].coupon_amount == pytest.approx(40.0)
        assert cfs[0].principal_amount == 0.0
        assert cfs[0].total_amount == pytest.approx(40.0)

        assert cfs[1].coupon_amount == pytest.approx(40.0)
        assert cfs[1].principal_amount == pytest.approx(1000.0)
        assert cfs[1].total_amount == pytest.approx(1040.0)

        # Principal paid strictly once.
        assert sum(1 for cf in cfs if cf.principal_amount > 0.0) == 1
        assert sum(cf.principal_amount for cf in cfs) == pytest.approx(1000.0)

    def test_settlement_exactly_on_coupon_date(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.06,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2026, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_frequency=2,
            annual_discount_rate=0.06,
        )
        cfs = generate_future_cash_flows(bond)
        # The 2026-01-15 coupon is settled/excluded; only 2026-07-15 and 2027-01-15 remain.
        assert [cf.payment_date for cf in cfs] == [
            date(2026, 7, 15),
            date(2027, 1, 15),
        ]
        assert compute_accrued_interest(bond) == 0.0

    def test_accrued_interest_between_coupons_act_365f(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.073,  # 73 / 1000 -> exact 0.20 per day under ACT/365F
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 4, 11),  # 100 days after issue
            maturity_date=date(2027, 1, 1),
            coupon_frequency=2,
            annual_discount_rate=0.07,
        )
        expected_accrued = 1000.0 * 0.073 * (100.0 / 365.0)
        assert compute_accrued_interest(bond) == pytest.approx(expected_accrued)

    def test_zero_coupon_bond_cash_flows_and_accrual(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.0,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 6, 1),
            maturity_date=date(2028, 1, 1),
            coupon_frequency=2,
            annual_discount_rate=0.06,
            redemption_value=1050.0,
        )
        cfs = generate_future_cash_flows(bond)
        assert len(cfs) == 1
        assert cfs[0].payment_date == date(2028, 1, 1)
        assert cfs[0].coupon_amount == 0.0
        assert cfs[0].principal_amount == pytest.approx(1050.0)
        assert cfs[0].total_amount == pytest.approx(1050.0)
        assert compute_accrued_interest(bond) == 0.0

    def test_missing_redemption_value_raises_value_error_even_under_optimization(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.05,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_frequency=1,
            annual_discount_rate=0.05,
        )
        assert bond.redemption_value == 1000.0
        object.__setattr__(bond, "redemption_value", None)
        with pytest.raises(ValueError, match="redemption_value must not be None"):
            generate_future_cash_flows(bond)

    def test_cashflow_functions_validate_bond_and_schedule_types(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.05,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 6, 1),
            maturity_date=date(2026, 1, 1),
            coupon_frequency=2,
            annual_discount_rate=0.05,
        )
        with pytest.raises(TypeError, match="BondSpec"):
            previous_coupon_or_issue_date("not_a_bond")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BondSpec"):
            compute_accrued_interest("not_a_bond")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BondSpec"):
            generate_future_cash_flows("not_a_bond")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="schedule must be a tuple or list"):
            generate_future_cash_flows(bond, schedule="2026-01-01")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="datetime.date"):
            compute_accrued_interest(bond, schedule=(datetime(2026, 1, 1),))  # type: ignore[arg-type]


class TestBondSpecValidation:
    @pytest.mark.parametrize("bad_freq", [0, 3, 6, 12, -2])
    def test_invalid_coupon_frequency(self, bad_freq: int) -> None:
        with pytest.raises(ValueError, match="coupon_frequency"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=bad_freq,
                annual_discount_rate=0.05,
            )

    def test_invalid_date_ordering(self) -> None:
        # settlement before issue
        with pytest.raises(ValueError, match="precede issue_date"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 6, 1),
                settlement_date=date(2025, 5, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        # settlement on maturity
        with pytest.raises(ValueError, match="strictly before maturity_date"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2027, 1, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        # issue >= maturity
        with pytest.raises(ValueError, match="strictly before maturity_date"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2027, 1, 1),
                settlement_date=date(2027, 1, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )

    def test_rejects_datetime_objects_for_dates(self) -> None:
        with pytest.raises(TypeError, match="datetime.date"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=datetime(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )

    def test_invalid_financial_inputs(self) -> None:
        with pytest.raises(ValueError, match="face_value"):
            BondSpec(
                face_value=0.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        with pytest.raises(ValueError, match="annual_coupon_rate"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=-0.01,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        with pytest.raises(ValueError, match="redemption_value"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
                redemption_value=-100.0,
            )
        with pytest.raises(ValueError, match="day_count_convention"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
                day_count_convention="ACT/360",
            )
        # No silent case-folding or whitespace stripping.
        with pytest.raises(ValueError, match="day_count_convention"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
                day_count_convention="act/365f",
            )

    def test_rejects_invalid_input_types_without_coercion(self) -> None:
        with pytest.raises(TypeError, match="face_value must be a real number"):
            BondSpec(
                face_value=True,  # type: ignore[arg-type]
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        with pytest.raises(TypeError, match="coupon_frequency must be an int"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2.0,  # type: ignore[arg-type]
                annual_discount_rate=0.05,
            )
        with pytest.raises(TypeError, match="coupon_frequency must be an int"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=True,  # type: ignore[arg-type]
                annual_discount_rate=0.05,
            )
        with pytest.raises(TypeError, match="day_count_convention must be a str"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
                day_count_convention=123,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="annual_coupon_rate must be finite"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=math.nan,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
            )
        with pytest.raises(ValueError, match="redemption_value must be finite"):
            BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.05,
                issue_date=date(2025, 1, 1),
                settlement_date=date(2025, 6, 1),
                maturity_date=date(2027, 1, 1),
                coupon_frequency=2,
                annual_discount_rate=0.05,
                redemption_value=math.inf,
            )
