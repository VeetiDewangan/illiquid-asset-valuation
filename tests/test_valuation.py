"""Unit tests for deterministic discounted cash-flow (DCF) bond valuation."""

from datetime import date
import math
from unittest.mock import patch

import pytest

from credence.cashflows import (
    compute_accrued_interest,
    generate_coupon_schedule,
    generate_future_cash_flows,
)
from credence.schemas import BondSpec, ValuationResult
from credence.valuation import discount_factor, value_bond


class TestDiscountFactor:
    def test_exact_formula(self) -> None:
        df = discount_factor(annual_discount_rate=0.08, year_fraction_value=1.5)
        assert df == pytest.approx(1.0 / (1.08 ** 1.5))

    def test_zero_rate_and_zero_time(self) -> None:
        assert discount_factor(0.0, 2.0) == pytest.approx(1.0)
        assert discount_factor(0.10, 0.0) == pytest.approx(1.0)

    def test_small_negative_rate_is_valid(self) -> None:
        df = discount_factor(-0.005, 2.0)
        assert df == pytest.approx(1.0 / (0.995 ** 2.0))
        assert df > 1.0

    @pytest.mark.parametrize("bad_rate", [-1.0, -1.5, float("nan"), float("inf"), float("-inf")])
    def test_rejects_undefined_discount_rates(self, bad_rate: float) -> None:
        with pytest.raises(ValueError, match="annual_discount_rate"):
            discount_factor(bad_rate, 1.0)

    def test_rejects_negative_year_fraction(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            discount_factor(0.05, -0.01)

    def test_rejects_invalid_types(self) -> None:
        with pytest.raises(TypeError, match="annual_discount_rate must be a real number"):
            discount_factor(True, 1.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="year_fraction_value must be a real number"):
            discount_factor(0.05, "1.0")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BondSpec"):
            value_bond("not_a_bond")  # type: ignore[arg-type]


class TestBondValuation:
    def test_annual_par_bond_on_issue_date_non_leap_year(self) -> None:
        # 1-year non-leap bond (365 days = 1.0 year fraction under ACT/365F).
        # With annual effective discount rate == coupon rate, dirty == clean == par.
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.08,
            issue_date=date(2025, 3, 1),
            settlement_date=date(2025, 3, 1),
            maturity_date=date(2026, 3, 1),
            coupon_frequency=1,
            annual_discount_rate=0.08,
        )
        result = value_bond(bond)
        assert isinstance(result, ValuationResult)
        assert result.cash_flow_dates == (date(2026, 3, 1),)
        assert result.cash_flow_amounts == (1080.0,)
        assert result.discount_factors == pytest.approx((1.0 / 1.08,))
        assert result.present_values == pytest.approx((1000.0,))
        assert result.dirty_price == pytest.approx(1000.0)
        assert result.accrued_interest == 0.0
        assert result.clean_price == pytest.approx(1000.0)

    def test_semiannual_valuation_before_maturity_with_accrued_interest(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.08,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2026, 4, 15),  # 90 days after 2026-01-15 coupon
            maturity_date=date(2027, 1, 15),
            coupon_frequency=2,
            annual_discount_rate=0.06,
        )
        result = value_bond(bond)

        expected_dates = (date(2026, 7, 15), date(2027, 1, 15))
        assert result.cash_flow_dates == expected_dates
        assert result.cash_flow_amounts == pytest.approx((40.0, 1040.0))

        t1 = (date(2026, 7, 15) - date(2026, 4, 15)).days / 365.0
        t2 = (date(2027, 1, 15) - date(2026, 4, 15)).days / 365.0
        expected_dirty = 40.0 / (1.06 ** t1) + 1040.0 / (1.06 ** t2)
        expected_accrued = 1000.0 * 0.08 * ((date(2026, 4, 15) - date(2026, 1, 15)).days / 365.0)
        expected_clean = expected_dirty - expected_accrued

        assert result.dirty_price == pytest.approx(expected_dirty)
        assert result.accrued_interest == pytest.approx(expected_accrued)
        assert result.clean_price == pytest.approx(expected_clean)
        assert result.dirty_price > result.clean_price

    def test_quarterly_valuation_settlement_on_coupon_date(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.10,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2026, 1, 15),
            maturity_date=date(2026, 10, 15),
            coupon_frequency=4,
            annual_discount_rate=0.09,
        )
        result = value_bond(bond)
        assert result.cash_flow_dates == (
            date(2026, 4, 15),
            date(2026, 7, 15),
            date(2026, 10, 15),
        )
        assert result.cash_flow_amounts == pytest.approx((25.0, 25.0, 1025.0))
        assert result.accrued_interest == 0.0
        assert result.clean_price == pytest.approx(result.dirty_price)

    def test_leap_year_valuation_uses_actual_days_over_365(self) -> None:
        # 2024-01-01 to 2025-01-01 is 366 days.
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.0,
            issue_date=date(2024, 1, 1),
            settlement_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            coupon_frequency=1,
            annual_discount_rate=0.05,
        )
        result = value_bond(bond)
        expected_t = 366.0 / 365.0
        expected_pv = 1000.0 / (1.05 ** expected_t)
        assert result.cash_flows[0].year_fraction == pytest.approx(expected_t)
        assert result.dirty_price == pytest.approx(expected_pv)
        assert result.accrued_interest == 0.0
        assert result.clean_price == pytest.approx(expected_pv)

    def test_zero_coupon_bond_valuation(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.0,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 7, 2),
            maturity_date=date(2028, 1, 1),
            coupon_frequency=2,
            annual_discount_rate=0.075,
        )
        result = value_bond(bond)
        assert len(result.cash_flows) == 1
        t = (date(2028, 1, 1) - date(2025, 7, 2)).days / 365.0
        expected = 1000.0 / (1.075 ** t)
        assert result.dirty_price == pytest.approx(expected)
        assert result.accrued_interest == 0.0
        assert result.clean_price == pytest.approx(expected)

    def test_increasing_discount_rates_never_increase_dirty_price(self) -> None:
        rates = [-0.02, 0.0, 0.03, 0.06, 0.10, 0.18, 0.35]
        dirty_prices: list[float] = []
        for rate in rates:
            bond = BondSpec(
                face_value=1000.0,
                annual_coupon_rate=0.07,
                issue_date=date(2024, 6, 30),
                settlement_date=date(2025, 9, 15),
                maturity_date=date(2029, 6, 30),
                coupon_frequency=2,
                annual_discount_rate=rate,
            )
            dirty_prices.append(value_bond(bond).dirty_price)

        for earlier, later in zip(dirty_prices, dirty_prices[1:]):
            assert later < earlier

    def test_invalid_discount_rate_rejected_in_bond_spec(self) -> None:
        for bad_rate in (-1.0, -1.25, math.nan, math.inf):
            with pytest.raises(ValueError, match="annual_discount_rate"):
                BondSpec(
                    face_value=1000.0,
                    annual_coupon_rate=0.05,
                    issue_date=date(2025, 1, 1),
                    settlement_date=date(2025, 6, 1),
                    maturity_date=date(2027, 1, 1),
                    coupon_frequency=2,
                    annual_discount_rate=bad_rate,
                )

    def test_custom_redemption_value_defaults_and_override(self) -> None:
        default_bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.05,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_frequency=1,
            annual_discount_rate=0.05,
        )
        assert default_bond.redemption_value == 1000.0

        premium_bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.05,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_frequency=1,
            annual_discount_rate=0.05,
            redemption_value=1050.0,
        )
        res_default = value_bond(default_bond)
        res_premium = value_bond(premium_bond)
        assert res_premium.cash_flows[-1].principal_amount == pytest.approx(1050.0)
        assert res_premium.dirty_price - res_default.dirty_price == pytest.approx(
            50.0 / 1.05
        )

    def test_valuation_is_reproducible(self) -> None:
        bond = BondSpec(
            face_value=5000.0,
            annual_coupon_rate=0.0625,
            issue_date=date(2024, 2, 29),
            settlement_date=date(2026, 5, 10),
            maturity_date=date(2028, 2, 29),
            coupon_frequency=4,
            annual_discount_rate=0.071,
        )
        first = value_bond(bond)
        second = value_bond(bond)
        assert first == second

    def test_annual_effective_vs_nominal_bond_equivalent_yield_distinction(self) -> None:
        # Semiannual 8% coupon bond on issue date (2025-01-15 to 2026-01-15 = 365 days).
        # Under annual effective discounting, passing r = 0.08 discounts the 6-month
        # coupon at (1.08 ** t1) < 1.04, so dirty_price > par (1000.0).
        nominal_yield = 0.08
        bond_with_unconverted_rate = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.08,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_frequency=2,
            annual_discount_rate=nominal_yield,
        )
        res_unconverted = value_bond(bond_with_unconverted_rate)
        assert res_unconverted.dirty_price > 1000.0

        # Converting a nominal semiannual bond-equivalent yield (0.08) to its
        # annual effective equivalent r_eff = (1 + 0.08 / 2)^2 - 1 = 0.0816 moves
        # the valuation back to ~par (differing slightly only from 181/365 vs 0.5).
        r_eff = (1.0 + nominal_yield / 2.0) ** 2 - 1.0
        bond_with_effective_rate = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.08,
            issue_date=date(2025, 1, 15),
            settlement_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_frequency=2,
            annual_discount_rate=r_eff,
        )
        res_effective = value_bond(bond_with_effective_rate)
        assert abs(res_effective.dirty_price - 1000.0) < abs(
            res_unconverted.dirty_price - 1000.0
        )
        assert res_effective.dirty_price == pytest.approx(1000.0, abs=0.25)

    def test_value_bond_generates_schedule_once_and_matches_unshared_calls(self) -> None:
        bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.075,
            issue_date=date(2024, 8, 31),
            settlement_date=date(2026, 4, 10),
            maturity_date=date(2028, 8, 31),
            coupon_frequency=2,
            annual_discount_rate=0.068,
        )
        with patch(
            "credence.valuation.generate_coupon_schedule",
            wraps=generate_coupon_schedule,
        ) as mock_sched:
            result = value_bond(bond)
            assert mock_sched.call_count == 1

        schedule = generate_coupon_schedule(
            bond.issue_date, bond.maturity_date, bond.coupon_frequency
        )
        assert tuple(
            cf.payment_date for cf in generate_future_cash_flows(bond)
        ) == result.cash_flow_dates
        assert tuple(
            cf.payment_date for cf in generate_future_cash_flows(bond, schedule=schedule)
        ) == result.cash_flow_dates
        assert compute_accrued_interest(bond) == result.accrued_interest
        assert compute_accrued_interest(bond, schedule=schedule) == result.accrued_interest

        zero_bond = BondSpec(
            face_value=1000.0,
            annual_coupon_rate=0.0,
            issue_date=date(2025, 1, 1),
            settlement_date=date(2025, 6, 1),
            maturity_date=date(2028, 1, 1),
            coupon_frequency=2,
            annual_discount_rate=0.06,
        )
        with patch(
            "credence.valuation.generate_coupon_schedule",
            wraps=generate_coupon_schedule,
        ) as mock_zero_sched:
            zero_res = value_bond(zero_bond)
            assert mock_zero_sched.call_count == 0
        assert len(zero_res.cash_flows) == 1
