"""Pydantic v2 schemas for the TV4 financial verification module."""

from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class UnitType(str, Enum):
    """Supported financial units."""

    VND = "VND"
    THOUSAND_VND = "thousand_VND"
    MILLION_VND = "million_VND"
    BILLION_VND = "billion_VND"
    PERCENT = "percent"
    PERCENTAGE_POINT = "percentage_point"


class ReportType(str, Enum):
    """Financial statement consolidation scope."""

    CONSOLIDATED = "consolidated"
    SEPARATE = "separate"


class VerificationStatus(str, Enum):
    """Verification outcome for a single numerical claim."""

    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    CONFLICT = "conflict"
    AMBIGUOUS_UNIT = "ambiguous_unit"
    WRONG_PERIOD = "wrong_period"


class OverallStatus(str, Enum):
    """Overall verification status for a summary draft."""

    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"


class FactItem(BaseModel):
    """A single normalized financial fact extracted from source documents."""

    fact_id: str = Field(..., min_length=1)
    metric: str = Field(..., min_length=1)
    value: Decimal
    unit: UnitType
    period: str = Field(..., min_length=1)
    report_type: ReportType
    evidence_ids: list[str] = Field(default_factory=list)
    formula: Optional[str] = None

    @field_validator("report_type", mode="before")
    @classmethod
    def coerce_tv1_report_type(cls, v: Any) -> Any:
        """Accept TV1 report_type values (e.g. quarterly_consolidated) alongside ReportType."""
        if isinstance(v, ReportType):
            return v
        if isinstance(v, str):
            lowered = v.strip().lower()
            if lowered in {"annual_consolidated", "quarterly_consolidated"}:
                return ReportType.CONSOLIDATED
            if lowered in {"annual_separate", "quarterly_separate"}:
                return ReportType.SEPARATE
        return v

    @field_validator("value", mode="before")
    @classmethod
    def validate_decimal_value(cls, v: Any) -> Decimal:
        """Ensure value is parsed as Decimal and never float."""
        if isinstance(v, float):
            raise ValueError("Float values are forbidden; use str or Decimal.")
        if isinstance(v, Decimal):
            return v
        if isinstance(v, (int, str)):
            try:
                return Decimal(str(v).strip())
            except InvalidOperation as exc:
                raise ValueError(f"Invalid Decimal value: {v!r}") from exc
        raise ValueError(f"Unsupported type for value: {type(v).__name__}")


class ClaimVerificationResult(BaseModel):
    """Verification result for a single numerical claim in a summary."""

    claim_text: str
    extracted_value: Optional[Decimal] = None
    extracted_unit: Optional[UnitType] = None
    extracted_metric: Optional[str] = None
    extracted_period: Optional[str] = None
    status: VerificationStatus
    matched_fact_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class SummaryDraftV1(BaseModel):
    """Structured 4-section summary draft with strict length and completeness rules."""

    business_results: str
    financial_position_and_cash_flow: str
    main_drivers: str
    risks_and_watch_items: str
    claims: Optional[list[str]] = None

    @model_validator(mode="after")
    def validate_sections_and_word_count(self) -> "SummaryDraftV1":
        """Enforce non-empty 4 sections and total word count between 250 and 400."""
        sections = {
            "business_results": self.business_results,
            "financial_position_and_cash_flow": self.financial_position_and_cash_flow,
            "main_drivers": self.main_drivers,
            "risks_and_watch_items": self.risks_and_watch_items,
        }
        empty_sections = [name for name, text in sections.items() if not text or not text.strip()]
        if empty_sections:
            raise ValueError(
                f"All 4 summary sections must be non-empty. Missing/empty: {empty_sections}"
            )

        total_words = sum(len(text.split()) for text in sections.values())
        if total_words < 250 or total_words > 400:
            raise ValueError(
                f"Total summary word count must be between 250 and 400 words, got {total_words}."
            )
        return self


class VerifiedSummaryV1(BaseModel):
    """Final verification output for a summary draft."""

    summary: SummaryDraftV1
    overall_status: OverallStatus
    claim_results: list[ClaimVerificationResult] = Field(default_factory=list)
    number_precision: Decimal = Decimal("0.01")
    audit_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("number_precision", mode="before")
    @classmethod
    def validate_precision_decimal(cls, v: Any) -> Decimal:
        """Ensure number_precision is Decimal and never float."""
        if isinstance(v, float):
            raise ValueError("Float values are forbidden; use str or Decimal.")
        return Decimal(str(v)) if not isinstance(v, Decimal) else v

