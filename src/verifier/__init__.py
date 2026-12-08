"""Verification module (TV4) for Vietnamese financial report summarization."""

from src.verifier.checker import (
    METRIC_ALIASES,
    extract_numerical_claims,
    verify_summary,
)
from src.verifier.normalizer import (
    convert_currency_value,
    normalize_period,
    parse_unit,
    parse_vietnamese_number,
    values_match,
)
from src.verifier.schemas import (
    ClaimVerificationResult,
    FactItem,
    OverallStatus,
    ReportType,
    SummaryDraftV1,
    UnitType,
    VerificationStatus,
    VerifiedSummaryV1,
)

__all__ = [
    "ClaimVerificationResult",
    "FactItem",
    "METRIC_ALIASES",
    "OverallStatus",
    "ReportType",
    "SummaryDraftV1",
    "UnitType",
    "VerificationStatus",
    "VerifiedSummaryV1",
    "convert_currency_value",
    "extract_numerical_claims",
    "normalize_period",
    "parse_unit",
    "parse_vietnamese_number",
    "values_match",
    "verify_summary",
]

