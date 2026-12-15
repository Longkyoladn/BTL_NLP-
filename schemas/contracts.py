"""Canonical V1 data contracts bridging TV1, TV2, TV3, TV4, and TV5.

Resolves the three schema mismatches found during cross-module review:
1. Unifies TV1 (dataclass), TV2 (dict), and TV4 (Pydantic v2) behind shared V1 Pydantic models.
2. Maps TV1 `report_type` (e.g. `quarterly_consolidated`) and `normalized_value`/`normalized_unit`
   cleanly into TV4's `ReportScope` (`consolidated`/`separate`) and `UnitType` + `Decimal`.
3. Preserves table `cell_id` facts from TV1 across TV2's `EvidenceBundleV1` rather than dropping
   them when evidence IDs reference table cells instead of sentence IDs.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1"
CONTRACT_STATUS = "approved_v1"

REQUIRED_SUMMARY_SECTIONS = (
    "business_results",
    "financial_position_and_cash_flow",
    "main_drivers",
    "risks_and_watch_items",
)


class ReportScope(str, Enum):
    """Consolidation scope used by TV4 verifier."""

    CONSOLIDATED = "consolidated"
    SEPARATE = "separate"


class ReportTypeV1(str, Enum):
    """Full report periodicity + scope used by TV1 document metadata."""

    ANNUAL_CONSOLIDATED = "annual_consolidated"
    ANNUAL_SEPARATE = "annual_separate"
    QUARTERLY_CONSOLIDATED = "quarterly_consolidated"
    QUARTERLY_SEPARATE = "quarterly_separate"


class UnitTypeV1(str, Enum):
    """Canonical financial units shared across TV1 and TV4."""

    VND = "VND"
    THOUSAND_VND = "thousand_VND"
    MILLION_VND = "million_VND"
    BILLION_VND = "billion_VND"
    PERCENT = "percent"
    PERCENTAGE_POINT = "percentage_point"
    USD = "USD"
    EUR = "EUR"


_UNIT_LOOKUP: dict[str, UnitTypeV1] = {
    "vnd": UnitTypeV1.VND,
    "đồng": UnitTypeV1.VND,
    "dong": UnitTypeV1.VND,
    "vnđ": UnitTypeV1.VND,
    "thousand_vnd": UnitTypeV1.THOUSAND_VND,
    "nghìn đồng": UnitTypeV1.THOUSAND_VND,
    "ngàn đồng": UnitTypeV1.THOUSAND_VND,
    "million_vnd": UnitTypeV1.MILLION_VND,
    "triệu đồng": UnitTypeV1.MILLION_VND,
    "billion_vnd": UnitTypeV1.BILLION_VND,
    "tỷ đồng": UnitTypeV1.BILLION_VND,
    "percent": UnitTypeV1.PERCENT,
    "%": UnitTypeV1.PERCENT,
    "phần trăm": UnitTypeV1.PERCENT,
    "percentage_point": UnitTypeV1.PERCENTAGE_POINT,
    "điểm phần trăm": UnitTypeV1.PERCENTAGE_POINT,
    "usd": UnitTypeV1.USD,
    "eur": UnitTypeV1.EUR,
}


def normalize_report_scope(report_type: Optional[str]) -> ReportScope:
    """Convert TV1 `report_type` or TV4 `ReportScope` string into canonical `ReportScope`."""
    if not report_type:
        return ReportScope.CONSOLIDATED
    lowered = report_type.strip().lower()
    if "separate" in lowered or "riêng" in lowered:
        return ReportScope.SEPARATE
    if "consolidated" in lowered or "hợp nhất" in lowered:
        return ReportScope.CONSOLIDATED
    raise ValueError(f"Unsupported report_type/scope: {report_type!r}")


def normalize_unit_v1(unit: Optional[str]) -> Optional[UnitTypeV1]:
    """Normalize TV1 or TV4 unit strings into `UnitTypeV1`."""
    if unit is None:
        return None
    if isinstance(unit, UnitTypeV1):
        return unit
    key = unit.strip().lower()
    if not key:
        return None
    if key in _UNIT_LOOKUP:
        return _UNIT_LOOKUP[key]
    for member in UnitTypeV1:
        if member.value.lower() == key:
            return member
    return None


def _parse_strict_decimal(value: Any) -> Decimal:
    """Parse Decimal strictly while rejecting floating-point inputs."""
    if isinstance(value, float):
        raise ValueError("Float values are forbidden in V1 financial contracts; use str/Decimal.")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Decimal value must be finite.")
        return value
    if isinstance(value, (int, str)):
        try:
            parsed = Decimal(str(value).strip())
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Decimal value: {value!r}") from exc
        if not parsed.is_finite():
            raise ValueError(f"Non-finite Decimal value: {value!r}")
        return parsed
    raise ValueError(f"Unsupported value type for Decimal: {type(value).__name__}")


class FactItemV1(BaseModel):
    """Unified V1 Fact schema compatible with TV1 candidates, TV2 bundles, and TV4 verifier."""

    model_config = ConfigDict(extra="allow")

    fact_id: str = Field(..., min_length=1)
    metric: str = Field(..., min_length=1)
    value: Decimal
    unit: UnitTypeV1 = UnitTypeV1.VND
    period: str = Field(..., min_length=1)
    report_type: ReportScope = ReportScope.CONSOLIDATED
    evidence_ids: list[str] = Field(default_factory=list)
    document_id: Optional[str] = None
    page: Optional[int] = None
    formula: Optional[str] = None
    status: str = "candidate_pending_review"

    @model_validator(mode="before")
    @classmethod
    def _coerce_tv1_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "value" not in payload and "normalized_value" in payload:
            payload["value"] = payload["normalized_value"]
        if "unit" not in payload and "normalized_unit" in payload:
            payload["unit"] = payload["normalized_unit"]
        if payload.get("unit") is not None:
            normalized = normalize_unit_v1(str(payload["unit"]))
            if normalized is not None:
                payload["unit"] = normalized
        if payload.get("report_type") is not None:
            payload["report_type"] = normalize_report_scope(str(payload["report_type"]))
        return payload

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, v: Any) -> Decimal:
        return _parse_strict_decimal(v)


def adapt_tv1_fact_to_v1(
    fact: dict[str, Any],
    *,
    default_report_type: Optional[str] = None,
    default_period: Optional[str] = None,
    metric_override: Optional[str] = None,
) -> Optional[FactItemV1]:
    """Adapt a raw TV1 fact candidate dict into a canonical `FactItemV1`.

    Returns None when the candidate lacks a finite decimal value or metric.
    """
    raw_value = fact.get("value", fact.get("normalized_value"))
    metric = metric_override or fact.get("metric")
    if raw_value is None or not metric:
        return None
    period = fact.get("period") or default_period or "unknown"
    raw_unit = fact.get("unit", fact.get("normalized_unit"))
    unit = normalize_unit_v1(str(raw_unit)) if raw_unit is not None else UnitTypeV1.VND
    if unit is None:
        unit = UnitTypeV1.VND
    scope = normalize_report_scope(fact.get("report_type") or default_report_type)
    return FactItemV1(
        fact_id=str(fact["fact_id"]),
        metric=str(metric),
        value=raw_value,
        unit=unit,
        period=str(period),
        report_type=scope,
        evidence_ids=list(fact.get("evidence_ids") or []),
        document_id=fact.get("document_id"),
        page=fact.get("page"),
        formula=fact.get("formula"),
        status=str(fact.get("status", "candidate_pending_review")),
    )


def normalize_period_v1(period: Optional[str]) -> str:
    """Normalize TV1/TV4 period labels into canonical YYYY-FY / YYYY-Qn strings."""
    if not period:
        return "unknown"
    text = period.strip()
    if len(text) == 4 and text.isdigit():
        return f"{text}-FY"
    return text


def to_verifier_fact_dict(fact: FactItemV1) -> dict[str, Any]:
    """Convert `FactItemV1` to a dict directly consumable by TV4 `FactItem`."""
    verifier_units = {
        UnitTypeV1.VND,
        UnitTypeV1.THOUSAND_VND,
        UnitTypeV1.MILLION_VND,
        UnitTypeV1.BILLION_VND,
        UnitTypeV1.PERCENT,
        UnitTypeV1.PERCENTAGE_POINT,
    }
    unit_val = fact.unit.value if fact.unit in verifier_units else UnitTypeV1.VND.value
    return {
        "fact_id": fact.fact_id,
        "metric": fact.metric,
        "value": str(fact.value),
        "unit": unit_val,
        "period": normalize_period_v1(fact.period),
        "report_type": fact.report_type.value,
        "evidence_ids": list(fact.evidence_ids),
        "formula": fact.formula,
    }


class DocumentRecordV1Contract(BaseModel):
    """Shared contract validating TV1 `DocumentRecordV1` outputs."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    contract_status: str = Field(default=CONTRACT_STATUS)
    document_id: str = Field(..., min_length=1)
    company_id: Optional[str] = None
    exchange: Optional[str] = None
    index_group: Optional[str] = None
    sector_type: Optional[str] = None
    report_type: Optional[str] = None
    period_end: Optional[str] = None
    source_url: Optional[str] = None
    pages: list[dict[str, Any]] = Field(default_factory=list)
    sentences: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    facts: list[dict[str, Any]] = Field(default_factory=list)
    gold_extractive_ids: list[str] = Field(default_factory=list)
    gold_summary: Optional[dict[str, Any]] = None
    annotation_status: str = "unlabeled"

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"Incompatible schema_version {v!r}; expected {SCHEMA_VERSION!r}")
        return v


class EvidenceSentenceV1(BaseModel):
    """A single extracted sentence with salience score and source order."""

    model_config = ConfigDict(extra="allow")

    document_id: str = Field(..., min_length=1)
    sentence_id: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    text: str
    salience_score: float
    source_order: int = Field(..., ge=0)


class EvidenceBundleV1Contract(BaseModel):
    """Shared contract validating TV2 `EvidenceBundleV1` outputs."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    contract_status: str = Field(default=CONTRACT_STATUS)
    document_id: str = Field(..., min_length=1)
    status: str = Field(..., pattern="^(OK|NO_EVIDENCE)$")
    method: str = Field(..., min_length=1)
    tokens_used: int = Field(..., ge=0)
    sentences: list[EvidenceSentenceV1] = Field(default_factory=list)
    facts: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"Incompatible schema_version {v!r}; expected {SCHEMA_VERSION!r}")
        return v


def select_bundle_facts(
    document: dict[str, Any],
    selected_sentences: list[dict[str, Any]],
    *,
    include_page_table_facts: bool = True,
) -> list[dict[str, Any]]:
    """Select facts for `EvidenceBundleV1` preserving both sentence facts and table cell facts.

    - Sentence-linked facts: included when all referenced sentence IDs are selected.
    - Table cell facts (`pN-tK-rR-cC` or any `cell_id` defined in `document['tables']`):
      included when `include_page_table_facts` is True and the fact resides on a page covered
      by at least one selected sentence (preventing TV2 from dropping TV1 table facts).
    """
    selected_ids = {s["sentence_id"] for s in selected_sentences}
    selected_pages = {s["page"] for s in selected_sentences}

    table_cell_pages: dict[str, int] = {}
    for table in document.get("tables", []):
        table_page = table.get("page")
        for cell in table.get("cells", []):
            cid = cell.get("cell_id")
            if cid:
                table_cell_pages[cid] = cell.get("page", table_page)

    kept: list[dict[str, Any]] = []
    for fact in document.get("facts", []):
        ev_ids = list(fact.get("evidence_ids") or [])
        if not ev_ids:
            continue
        if set(ev_ids) <= selected_ids:
            kept.append(fact)
            continue
        if include_page_table_facts and selected_pages:
            fact_page = fact.get("page")
            cell_ev = [eid for eid in ev_ids if eid in table_cell_pages]
            if cell_ev and len(cell_ev) == len(ev_ids):
                pages_of_cells = {table_cell_pages[eid] for eid in cell_ev}
                if pages_of_cells & selected_pages:
                    kept.append(fact)
            elif fact_page in selected_pages and all("-t" in eid for eid in ev_ids):
                kept.append(fact)
    return kept


class SummaryDraftV1Contract(BaseModel):
    """Shared contract validating TV3 `SummaryDraftV1` outputs (4 sections, 250-400 words)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    business_results: str
    financial_position_and_cash_flow: str
    main_drivers: str
    risks_and_watch_items: str
    claims: Optional[list[str]] = None

    @model_validator(mode="after")
    def _validate_structure_and_length(self) -> "SummaryDraftV1Contract":
        missing = [
            sec
            for sec in REQUIRED_SUMMARY_SECTIONS
            if not getattr(self, sec) or not getattr(self, sec).strip()
        ]
        if missing:
            raise ValueError(f"All 4 summary sections must be non-empty. Missing: {missing}")
        total_words = sum(len(getattr(self, sec).split()) for sec in REQUIRED_SUMMARY_SECTIONS)
        if not 250 <= total_words <= 400:
            raise ValueError(
                f"Total summary word count must be between 250 and 400 words, got {total_words}."
            )
        return self


class VerifiedSummaryV1Contract(BaseModel):
    """Shared contract validating TV4 `VerifiedSummaryV1` outputs."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    overall_status: str = Field(..., pattern="^(VERIFIED|REJECTED)$")
    summary: dict[str, Any]
    claim_results: list[dict[str, Any]] = Field(default_factory=list)
    audit_metadata: dict[str, Any] = Field(default_factory=dict)


class RunAuditMetadataV1(BaseModel):
    """Audit metadata required by §4.3 & §9.2 for every reproducible run."""

    run_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    code_commit: str = "unknown"
    data_version: str = "unknown"
    model_version: str = "mock"
    schema_version: str = SCHEMA_VERSION
    config_hash: str
    seed: int = 42
    warnings: list[str] = Field(default_factory=list)


class ErrorAttributionCategory(str, Enum):
    """Three-way error attribution categories for V2 Diagnostic Probe 2."""

    EXTRACTION_MISS = "extraction_miss"
    GENERATION_DISTORTION = "generation_distortion"
    CONTEXT_UNIT_SEVERANCE = "context_unit_severance"


class ErrorAttributionItemV1(BaseModel):
    """Attribution record tracing a failed verifier claim back to TV2/TV3."""

    model_config = ConfigDict(extra="allow")

    claim_text: str = Field(..., min_length=1)
    verifier_status: str = Field(..., min_length=1)
    category: ErrorAttributionCategory
    evidence_present_in_bundle: bool
    reason: str = ""


class DiagnosticProbeReportV1(BaseModel):
    """Shared contract for V2 intermediate Diagnostic Probes (P1–P4) between TV2 and TV3."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    system_name: str = Field(..., min_length=1)
    total_documents: int = Field(..., ge=1)
    gold_fact_recall_at_budget: float = Field(..., ge=0.0, le=1.0)
    section_coverage_rate: float = Field(..., ge=0.0, le=1.0)
    error_attributions: list[ErrorAttributionItemV1] = Field(default_factory=list)
    noise_precision_curve: dict[str, float] = Field(default_factory=dict)
    perturbation_faithfulness_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"Incompatible schema_version {v!r}; expected {SCHEMA_VERSION!r}")
        return v

    @field_validator("noise_precision_curve")
    @classmethod
    def _check_noise_curve_bounds(cls, v: dict[str, float]) -> dict[str, float]:
        for level, score in v.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Noise curve precision for {level!r} must be in [0.0, 1.0], got {score}."
                )
        return v


def compute_run_id(
    *,
    document_checksum: str,
    data_version: str,
    code_commit: str,
    model_version: str,
    config: dict[str, Any],
) -> tuple[str, str]:
    """Compute deterministic `(run_id, config_hash)` per §4.3."""
    config_payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    config_hash = hashlib.sha256(config_payload).hexdigest()
    key = "|".join([document_checksum, data_version, code_commit, model_version, config_hash])
    run_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return run_id, config_hash
