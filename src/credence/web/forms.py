"""Strict HTML form parsing and validation for Credence bond analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Mapping

from credence.bridge import (
    SUPPORTED_COMPOUNDING_CONVENTIONS,
    CreditMetadata,
    bond_to_observation,
    spread_to_annual_effective_rate,
)
from credence.schemas import (
    CREDIT_RATING_RANKS,
    SUPPORTED_COUPON_FREQUENCIES,
    SUPPORTED_INSTRUMENT_TYPES,
    SUPPORTED_SENIORITIES,
    BondSpec,
)

# Documented UI domain bounds to keep fixed-income inputs financially realistic
# and prevent IEEE-754 exponential overflow in (1 + r)^t during discounting:
# - MAX_DECIMAL_RATE = 10.0 corresponds to 1,000% p.a. decimal rate.
# - MAX_NOTIONAL_VALUE = 1e15 keeps cash-flow and PV arithmetic well inside float64 precision.
MAX_DECIMAL_RATE: float = 10.0
MAX_NOTIONAL_VALUE: float = 1e15


@dataclass(frozen=True)
class ParsedAnalysisRequest:
    """Validated contractual bond, credit metadata, and benchmark assumptions."""

    bond: BondSpec
    metadata: CreditMetadata
    annual_risk_free_rate: float
    compounding_convention: str


def default_form_values() -> dict[str, str]:
    """Return illustrative default form values for initial page render."""
    return {
        "instrument_id": "USER_TARGET_001",
        "issuer_id": "USER_ISSUER_01",
        "face_value": "1000.00",
        "redemption_value": "",
        "annual_coupon_rate": "0.0725",
        "coupon_frequency": "2",
        "issue_date": "2024-06-15",
        "settlement_date": "2026-06-15",
        "maturity_date": "2031-06-15",
        "annual_risk_free_rate": "0.055",
        "compounding_convention": "annual_effective",
        "sector": "industrials",
        "credit_rating": "BBB+",
        "seniority": "senior_unsecured",
        "instrument_type": "fixed_rate_bullet",
        "target_is_synthetic": "false",
    }


def _get_trimmed(form_data: Mapping[str, str], key: str) -> str:
    raw = form_data.get(key, "")
    return raw.strip() if isinstance(raw, str) else str(raw).strip()


def _parse_required_float(
    form_data: Mapping[str, str],
    key: str,
    label: str,
    errors: dict[str, str],
) -> float | None:
    text = _get_trimmed(form_data, key)
    if not text:
        errors[key] = f"{label} is required."
        return None
    try:
        val = float(text)
    except ValueError:
        errors[key] = f"{label} must be a valid decimal number."
        return None
    if not math.isfinite(val):
        errors[key] = f"{label} must be finite."
        return None
    return val


def _parse_optional_float(
    form_data: Mapping[str, str],
    key: str,
    label: str,
    errors: dict[str, str],
) -> float | None:
    text = _get_trimmed(form_data, key)
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        errors[key] = f"{label} must be a valid decimal number when provided."
        return None
    if not math.isfinite(val):
        errors[key] = f"{label} must be finite."
        return None
    return val


def _parse_required_date(
    form_data: Mapping[str, str],
    key: str,
    label: str,
    errors: dict[str, str],
) -> date | None:
    text = _get_trimmed(form_data, key)
    if not text:
        errors[key] = f"{label} is required (YYYY-MM-DD)."
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        errors[key] = f"{label} must be a valid calendar date in YYYY-MM-DD format."
        return None


def _parse_optional_choice(
    form_data: Mapping[str, str],
    key: str,
    label: str,
    allowed: tuple[str, ...] | dict[str, int] | None,
    errors: dict[str, str],
) -> str | None:
    text = _get_trimmed(form_data, key)
    if not text:
        return None
    if allowed is not None and text not in allowed:
        errors[key] = f"Unsupported {label} {text!r}."
        return None
    return text


def parse_analysis_form(
    form_data: Mapping[str, str],
) -> tuple[ParsedAnalysisRequest | None, dict[str, str], list[str]]:
    """Parse and validate HTTP form inputs without silently coercing required fields."""
    field_errors: dict[str, str] = {}
    form_errors: list[str] = []

    instrument_id = _get_trimmed(form_data, "instrument_id")
    if not instrument_id:
        field_errors["instrument_id"] = "Target instrument ID is required."

    issuer_id = _get_trimmed(form_data, "issuer_id")
    if not issuer_id:
        field_errors["issuer_id"] = "Target issuer ID is required."

    face_value = _parse_required_float(form_data, "face_value", "Face value", field_errors)
    if face_value is not None and face_value > MAX_NOTIONAL_VALUE:
        field_errors["face_value"] = (
            f"Face value must be <= {MAX_NOTIONAL_VALUE:.0e} to preserve numerical precision."
        )
    redemption_value = _parse_optional_float(
        form_data, "redemption_value", "Redemption value", field_errors
    )
    if redemption_value is not None and redemption_value > MAX_NOTIONAL_VALUE:
        field_errors["redemption_value"] = (
            f"Redemption value must be <= {MAX_NOTIONAL_VALUE:.0e} to preserve numerical precision."
        )

    coupon_text = _get_trimmed(form_data, "annual_coupon_rate")
    if not coupon_text:
        field_errors["annual_coupon_rate"] = (
            "Annual coupon rate is required (enter 0.0 for a zero-coupon bond)."
        )
        annual_coupon_rate: float | None = None
    else:
        annual_coupon_rate = _parse_required_float(
            form_data, "annual_coupon_rate", "Annual coupon rate", field_errors
        )
        if annual_coupon_rate is not None and annual_coupon_rate > MAX_DECIMAL_RATE:
            field_errors["annual_coupon_rate"] = (
                f"Annual coupon rate must be <= {MAX_DECIMAL_RATE:.1f} "
                "(1,000% p.a. decimal) to remain within supported fixed-income bounds."
            )

    freq_text = _get_trimmed(form_data, "coupon_frequency")
    coupon_frequency: int | None = None
    if not freq_text:
        field_errors["coupon_frequency"] = "Coupon frequency is required (1, 2, or 4)."
    else:
        try:
            freq_val = int(freq_text)
        except ValueError:
            field_errors["coupon_frequency"] = "Coupon frequency must be 1, 2, or 4."
        else:
            if freq_val not in SUPPORTED_COUPON_FREQUENCIES:
                field_errors["coupon_frequency"] = (
                    f"Coupon frequency must be one of {SUPPORTED_COUPON_FREQUENCIES}."
                )
            else:
                coupon_frequency = freq_val

    issue_date = _parse_required_date(form_data, "issue_date", "Issue date", field_errors)
    settlement_date = _parse_required_date(
        form_data, "settlement_date", "Settlement date", field_errors
    )
    maturity_date = _parse_required_date(
        form_data, "maturity_date", "Maturity date", field_errors
    )

    annual_risk_free_rate = _parse_required_float(
        form_data, "annual_risk_free_rate", "Benchmark risk-free rate", field_errors
    )
    if annual_risk_free_rate is not None and annual_risk_free_rate > MAX_DECIMAL_RATE:
        field_errors["annual_risk_free_rate"] = (
            f"Benchmark risk-free rate must be <= {MAX_DECIMAL_RATE:.1f} "
            "(1,000% p.a. decimal) to prevent discount-factor overflow."
        )

    compounding_convention = _get_trimmed(form_data, "compounding_convention")
    if not compounding_convention:
        field_errors["compounding_convention"] = "Compounding convention is required."
    elif compounding_convention not in SUPPORTED_COMPOUNDING_CONVENTIONS:
        field_errors["compounding_convention"] = (
            f"Compounding convention must be one of {SUPPORTED_COMPOUNDING_CONVENTIONS}."
        )

    # Only optional credit metadata maps blank string -> None.
    sector = _parse_optional_choice(form_data, "sector", "sector", None, field_errors)
    credit_rating = _parse_optional_choice(
        form_data, "credit_rating", "credit rating", CREDIT_RATING_RANKS, field_errors
    )
    seniority = _parse_optional_choice(
        form_data, "seniority", "seniority", SUPPORTED_SENIORITIES, field_errors
    )
    instrument_type = _parse_optional_choice(
        form_data,
        "instrument_type",
        "instrument type",
        SUPPORTED_INSTRUMENT_TYPES,
        field_errors,
    )

    raw_synth = _get_trimmed(form_data, "target_is_synthetic").lower()
    if raw_synth in ("", "false", "0", "no"):
        target_is_synthetic = False
    elif raw_synth in ("true", "1", "yes", "on"):
        target_is_synthetic = True
    else:
        field_errors["target_is_synthetic"] = "Invalid target provenance flag."
        target_is_synthetic = False

    if (
        field_errors
        or face_value is None
        or annual_coupon_rate is None
        or coupon_frequency is None
        or issue_date is None
        or settlement_date is None
        or maturity_date is None
        or annual_risk_free_rate is None
    ):
        return None, field_errors, form_errors

    try:
        baseline_rate = spread_to_annual_effective_rate(
            annual_risk_free_rate,
            0.0,
            coupon_frequency=coupon_frequency,
            compounding_convention=compounding_convention,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        field_errors["annual_risk_free_rate"] = str(exc)
        return None, field_errors, form_errors

    try:
        bond = BondSpec(
            face_value=face_value,
            annual_coupon_rate=annual_coupon_rate,
            issue_date=issue_date,
            settlement_date=settlement_date,
            maturity_date=maturity_date,
            coupon_frequency=coupon_frequency,
            annual_discount_rate=baseline_rate,
            redemption_value=redemption_value,
        )
    except (TypeError, ValueError) as exc:
        msg = str(exc)
        if "face_value" in msg:
            field_errors["face_value"] = msg
        elif "redemption_value" in msg:
            field_errors["redemption_value"] = msg
        elif "annual_coupon_rate" in msg:
            field_errors["annual_coupon_rate"] = msg
        elif "issue_date" in msg or "settlement_date" in msg or "maturity_date" in msg:
            form_errors.append(msg)
        else:
            form_errors.append(msg)
        return None, field_errors, form_errors

    try:
        metadata = CreditMetadata(
            instrument_id=instrument_id,
            issuer_id=issuer_id,
            sector=sector,
            instrument_type=instrument_type,
            credit_rating=credit_rating,
            seniority=seniority,
            is_synthetic=target_is_synthetic,
        )
        # Validate target mapping early so categorical/schema errors surface clearly.
        bond_to_observation(bond, metadata)
    except (TypeError, ValueError) as exc:
        form_errors.append(str(exc))
        return None, field_errors, form_errors

    return (
        ParsedAnalysisRequest(
            bond=bond,
            metadata=metadata,
            annual_risk_free_rate=annual_risk_free_rate,
            compounding_convention=compounding_convention,
        ),
        field_errors,
        form_errors,
    )
