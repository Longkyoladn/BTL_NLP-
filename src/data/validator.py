"""Producer-level validation; no numerical claim verification or gold adjudication."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .dataset_importer import verify_raw

REPORT_TYPES = {
    "annual_consolidated",
    "annual_separate",
    "quarterly_consolidated",
    "quarterly_separate",
}


def validate_record(record: dict[str, Any], root: Path | None = None) -> list[str]:
    """Return field-specific errors, including malformed nested structures."""
    errors: list[str] = []
    for key in ("document_id", "company_id", "report_type", "period_end", "source_url"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            errors.append(f"{key}: required non-empty string")
    if record.get("schema_version") != "1":
        errors.append("schema_version: expected '1'")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(record.get("document_id", ""))):
        errors.append("document_id: invalid SHA-256 identity")
    if record.get("report_type") not in REPORT_TYPES:
        errors.append("report_type: unknown or pending")
    try:
        date.fromisoformat(record.get("period_end", ""))
    except (ValueError, TypeError):
        errors.append("period_end: invalid ISO date")
    if record.get("processing_status") not in {"success", "partial"}:
        errors.append("processing_status: expected success/partial")
    if (
        record.get("annotation_status") != "unlabeled"
        or record.get("gold_summary") is not None
        or record.get("gold_extractive_ids") != []
    ):
        errors.append("annotation_status: TV1 producer cannot assert gold/review")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
        errors.append("provenance: expected object")
    for key in ("sha256", "relative_path", "source_id", "approval_reference"):
        if not provenance.get(key):
            errors.append(f"provenance.{key}: required")
    if record.get("document_id") != f"sha256:{provenance.get('sha256')}":
        errors.append("provenance.sha256: identity mismatch")
    if root is not None:
        try:
            verify_raw(root, provenance)
        except (KeyError, OSError, ValueError) as error:
            errors.append(f"provenance.raw: {error}")
    page_map: dict[int, str] = {}
    references: set[str] = set()

    def sequence(key: str, parent: dict[str, Any] = record) -> list[dict[str, Any]]:
        value = parent.get(key)
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            errors.append(f"{key}: expected array of objects")
            return []
        return value

    def identity(item: dict[str, Any], key: str) -> None:
        identifier = item.get(key)
        if not isinstance(identifier, str) or not identifier or identifier in references:
            errors.append(f"{key}: missing or duplicate ID")
        else:
            references.add(identifier)
        if item.get("document_id") != record.get("document_id"):
            errors.append(f"{key}.document_id: wrong document")
        if item.get("page") not in page_map:
            errors.append(f"{key}.page: dangling page")

    pages = sequence("pages")
    for page in pages:
        if page.get("document_id") != record.get("document_id"):
            errors.append("pages.document_id: wrong document")
        number = page.get("page")
        if type(number) is not int or number < 1 or number in page_map:
            errors.append("pages.page: invalid or duplicate page index")
            continue
        if not isinstance(page.get("text"), str) or not isinstance(page.get("raw_text"), str):
            errors.append("pages.text: expected raw and normalized strings")
            continue
        page_map[number] = page["text"]
    if not any(text.strip() for text in page_map.values()):
        errors.append("pages: UNREADABLE empty document")
    order = []
    sentences = sequence("sentences")
    if not sentences:
        errors.append("sentences: non-empty source sentences required")
    for sentence in sentences:
        identity(sentence, "sentence_id")
        span = sentence.get("source_span")
        text = page_map.get(sentence.get("page", -1), "")
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(v) is not int for v in span)
            or not 0 <= span[0] < span[1] <= len(text)
            or text[span[0] : span[1]] != sentence.get("text")
        ):
            errors.append("sentences.source_span: inconsistent normalized page slice")
        order.append(sentence.get("source_order"))
    if order != list(range(len(order))):
        errors.append("sentences.source_order: expected contiguous source order")
    for table in sequence("tables"):
        identity(table, "table_id")
        for cell in sequence("cells", table):
            identity(cell, "cell_id")
            if cell.get("table_id") != table.get("table_id") or cell.get("page") != table.get(
                "page"
            ):
                errors.append("cells.table_id/page: wrong parent")
            for key in ("row_index", "column_index"):
                if type(cell.get(key)) is not int or cell[key] < 0:
                    errors.append(f"cells.{key}: invalid index")
    source_references = set(references)
    for fact in sequence("facts"):
        identity(fact, "fact_id")
        if not fact.get("evidence_ids") or any(
            e not in source_references for e in fact["evidence_ids"]
        ):
            errors.append("facts.evidence_ids: dangling evidence")

    def walk(value: Any, trail: str = "record") -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"value", "normalized_value"} and item is not None:
                    try:
                        if not isinstance(item, str) or not Decimal(item).is_finite():
                            raise ValueError("Expected finite decimal string")
                    except (InvalidOperation, ValueError):
                        errors.append(f"{trail}.{key}: expected finite decimal string")
                walk(item, f"{trail}.{key}")
        elif isinstance(value, list):
            for item in value:
                walk(item, trail)

    walk(record)
    if record.get("training_ready") and (
        record.get("corpus_status") != "main_eligible"
        or record.get("processing_status") != "success"
    ):
        errors.append("training_ready: inconsistent quality/corpus eligibility")
    return sorted(set(errors))
