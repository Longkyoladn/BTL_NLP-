"""Source number representation only, never summary claim verification."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

MISSING = {"", "-", "–", "—", "n/a", "na", "null"}
UNIT_PATTERN = r"(?:nghìn|ngàn|triệu|tỷ|đồng|vnd|usd|eur|cổ\s+phiếu|%)"


def normalize_number(
    raw: str | None, raw_unit: str | None = None, locale: str | None = None
) -> dict[str, Any]:
    """Require locale='vi' for punctuation; return ambiguity instead of guessing."""
    result: dict[str, Any] = {
        "raw_value": raw,
        "normalized_value": None,
        "raw_unit": raw_unit,
        "normalized_unit": None,
        "currency": None,
        "scale_factor": "1",
        "parsing_status": "missing",
        "warnings": [],
    }
    text = (raw or "").strip().replace("\u00a0", " ").replace("\u202f", " ")
    if text.lower() in MISSING:
        return result
    unit_match = re.search(rf"\s*({UNIT_PATTERN}(?:\s+(?:đồng|vnd))?)\s*$", text, re.I)
    inline_unit = unit_match.group(1) if unit_match else None
    if unit_match:
        text = text[: unit_match.start()].strip()
    unit = inline_unit or raw_unit
    result["raw_unit"] = unit
    unit_lower = (unit or "").lower().strip()
    if unit_lower:
        if not re.fullmatch(rf"{UNIT_PATTERN}(?:\s+(?:đồng|vnd))?", unit_lower):
            result.update(parsing_status="ambiguous", warnings=["UNKNOWN_UNIT"])
            return result
        scale = (
            "1000000000"
            if "tỷ" in unit_lower
            else "1000000"
            if "triệu" in unit_lower
            else "1000"
            if any(w in unit_lower for w in ("nghìn", "ngàn"))
            else "1"
        )
        currency = (
            "VND"
            if any(w in unit_lower for w in ("đồng", "vnd"))
            else "USD"
            if unit_lower == "usd"
            else "EUR"
            if unit_lower == "eur"
            else None
        )
        result.update(
            scale_factor=scale,
            currency=currency,
            normalized_unit="percent"
            if unit_lower == "%"
            else "shares"
            if unit_lower.split() == ["cổ", "phiếu"]
            else currency,
        )
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()
    text = text.replace("−", "-")
    if locale not in (None, "vi"):
        raise ValueError("Only explicit Vietnamese locale is supported")
    if locale is None and any(c in text for c in "., "):
        result.update(parsing_status="ambiguous", warnings=["LOCALE_REQUIRED"])
        return result
    if locale == "vi":
        # Separators must form complete groups; mixed punctuation is not repaired.
        pattern = r"[+-]?(?:\d+|\d{1,3}(?:\.\d{3})+|\d{1,3}(?: \d{3})+)(?:,\d+)?"
        if not re.fullmatch(pattern, text):
            result.update(parsing_status="invalid", warnings=["INVALID_NUMBER"])
            return result
        text = text.replace(".", "").replace(" ", "").replace(",", ".")
    elif not re.fullmatch(r"[+-]?\d+", text):
        result.update(parsing_status="invalid", warnings=["INVALID_NUMBER"])
        return result
    try:
        with localcontext() as context:
            context.prec = max(50, len(text) + 20)
            value = Decimal(text) * Decimal(result["scale_factor"])
        result.update(normalized_value=format(value, "f"), parsing_status="parsed")
    except InvalidOperation:
        result.update(parsing_status="invalid", warnings=["INVALID_NUMBER"])
    return result
