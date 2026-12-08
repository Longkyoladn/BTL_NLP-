"""Normalization utilities for Vietnamese numbers, units, and reporting periods."""

import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from src.verifier.schemas import UnitType

_CURRENCY_MULTIPLIERS: dict[UnitType, Decimal] = {
    UnitType.VND: Decimal("1"),
    UnitType.THOUSAND_VND: Decimal("1000"),
    UnitType.MILLION_VND: Decimal("1000000"),
    UnitType.BILLION_VND: Decimal("1000000000"),
}

_UNIT_PATTERNS: list[tuple[re.Pattern[str], UnitType]] = [
    (re.compile(r"\bđiểm\s+phần\s+trăm\b", re.IGNORECASE), UnitType.PERCENTAGE_POINT),
    (re.compile(r"%|(?:\bphần\s+trăm\b)", re.IGNORECASE), UnitType.PERCENT),
    (re.compile(r"\btỷ\s*(?:đồng|vnđ|vnd)?\b", re.IGNORECASE), UnitType.BILLION_VND),
    (re.compile(r"\btriệu\s*(?:đồng|vnđ|vnd)?\b", re.IGNORECASE), UnitType.MILLION_VND),
    (re.compile(r"\b(?:nghìn|ngàn)\s*(?:đồng|vnđ|vnd)?\b", re.IGNORECASE), UnitType.THOUSAND_VND),
    (re.compile(r"\b(?:đồng|vnđ|vnd)\b", re.IGNORECASE), UnitType.VND),
]


def parse_vietnamese_number(raw: str) -> Optional[Decimal]:
    """Parse a Vietnamese-formatted number string into Decimal (never float)."""
    if not raw or not isinstance(raw, str):
        return None

    text = raw.strip()
    if not text:
        return None

    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()
    elif text.startswith("-"):
        is_negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()

    cleaned = re.sub(r"[^\d.,]", "", text)
    if not cleaned:
        return None

    if "." in cleaned and "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit()):
            cleaned = cleaned.replace(".", "")

    try:
        value = Decimal(cleaned)
        return -value if is_negative else value
    except InvalidOperation:
        return None


def parse_unit(text: str) -> Optional[UnitType]:
    """Extract and normalize a financial unit from text."""
    if not text or not isinstance(text, str):
        return None

    for pattern, unit in _UNIT_PATTERNS:
        if pattern.search(text):
            return unit
    return None


def convert_currency_value(
    value: Decimal, from_unit: UnitType, to_unit: UnitType
) -> Optional[Decimal]:
    """Convert a currency Decimal value between VND-based units."""
    if from_unit == to_unit:
        return value
    if from_unit not in _CURRENCY_MULTIPLIERS or to_unit not in _CURRENCY_MULTIPLIERS:
        return None

    base_vnd = value * _CURRENCY_MULTIPLIERS[from_unit]
    return base_vnd / _CURRENCY_MULTIPLIERS[to_unit]


def values_match(
    val1: Decimal,
    unit1: UnitType,
    val2: Decimal,
    unit2: UnitType,
    tolerance_ratio: Decimal = Decimal("0.01"),
    abs_tolerance: Decimal = Decimal("0.1"),
) -> bool:
    """Check whether two values with units match within rounding tolerance."""
    if unit1 != unit2:
        converted = convert_currency_value(val1, unit1, unit2)
        if converted is None:
            return False
        v1 = converted
    else:
        v1 = val1

    if (v1 < 0) != (val2 < 0) and not (v1 == 0 and val2 == 0):
        return False

    diff = abs(v1 - val2)
    if diff <= abs_tolerance:
        return True

    denom = max(abs(val2), Decimal("1"))
    return (diff / denom) <= tolerance_ratio


def normalize_period(text: str, reference_period: Optional[str] = None) -> Optional[str]:
    """Normalize Vietnamese period expressions to standard codes (e.g. '2025-Q4', '2025-FY')."""
    if not text or not isinstance(text, str):
        return reference_period

    lowered = text.lower()

    if "cùng kỳ" in lowered and "so với cùng kỳ" not in lowered and reference_period:
        match_ref = re.match(r"^(\d{4})-(Q[1-4]|FY)$", reference_period)
        if match_ref:
            prev_year = int(match_ref.group(1)) - 1
            return f"{prev_year}-{match_ref.group(2)}"

    q_match = re.search(
        r"(?:quý|q)\s*([1-4])\s*(?:/|-|\s+năm\s+|\s+)(\d{4})", lowered
    )
    if q_match:
        return f"{q_match.group(2)}-Q{q_match.group(1)}"

    fy_match = re.search(r"(?:cả\s+năm|năm|fy)\s*(\d{4})", lowered)
    if fy_match:
        return f"{fy_match.group(1)}-FY"

    return reference_period

