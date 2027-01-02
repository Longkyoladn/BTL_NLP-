"""Document producer with explicit unreadable/partial/quarantine behavior."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.data.dataset_importer import verify_raw
from src.data.manifest import checksum, digest, read_json, safe_path

from .document_record import DocumentRecordV1
from .financial_tables import SECTION_NAMES, financial_headers, page_section
from .pdf_reader import read_pdf
from .section_detector import detect_section
from .sentence_splitter import split_sentences
from .table_extractor import structure_table
from .text_normalizer import normalize_text, quality_warnings
from .text_reader import read_ocr_text

PROCESSING_VERSION = "tv1-0.1.0"
OCR_CONTROL = re.compile(
    r"<\|(?:box_end|ref_start|vision_start|txt_contd_src)\|>|</txt_contd_src\|>"
)


class UnreadableError(ValueError):
    """No usable page text could be produced; never emit an empty training row."""

    def __init__(self, message: str, page_diagnostics: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.page_diagnostics = page_diagnostics or []


def corpus_eligibility(metadata: dict[str, Any], root: Path) -> list[str]:
    """Verify membership against an explicitly supplied effective-date snapshot."""
    reasons = []
    if metadata.get("exchange") != "HOSE":
        reasons.append("NOT_MAIN_HOSE")
    if metadata.get("sector_type") != "non_financial":
        reasons.append("SECTOR_PENDING_OR_EXCLUDED")
    if metadata.get("index_group") not in {"VN30", "VN100"}:
        reasons.append("INDEX_MEMBERSHIP_PENDING")
    snapshot = metadata.get("index_snapshot")
    if not isinstance(snapshot, dict):
        reasons.append("INDEX_SNAPSHOT_MISSING")
    else:
        try:
            path = safe_path(root, snapshot["relative_path"])
            if checksum(path) != snapshot["sha256"]:
                raise ValueError("Snapshot checksum mismatch")
            data = read_json(path)
            if not data.get("source_url") or data["index_group"] != metadata.get("index_group"):
                raise ValueError("Snapshot source or group mismatch")
            if not data["effective_from"] <= metadata["period_end"] <= data["effective_to"]:
                raise ValueError("Snapshot not effective at report period")
            if metadata["company_id"] not in data["company_ids"]:
                raise ValueError("Company not in snapshot")
        except (KeyError, OSError, ValueError, TypeError):
            reasons.append("INDEX_SNAPSHOT_INVALID")
    return reasons


def process_document(row: dict[str, Any], root: Path, config: dict[str, Any]) -> dict[str, Any]:
    path = verify_raw(root, row)
    v2 = bool(config.get("corpus_v2"))
    try:
        if row["format"] == "pdf":
            raw_pages = read_pdf(path, config)
        elif row["format"] == "text":
            raw_pages = read_ocr_text(
                path.read_text(encoding="utf-8-sig", errors="strict"), preserve_grid=v2
            )
        elif row["format"] == "extracted_json":
            raw_pages = read_json(path)["pages"]
        else:
            raise ValueError("Unsupported input format")
    except Exception as error:
        raise UnreadableError(f"UNREADABLE:{type(error).__name__}:{error}") from error
    return process_pages(raw_pages, row, root, config)


def process_pages(
    raw_pages: list[dict[str, Any]], row: dict[str, Any], root: Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Normalize decoded pages, including in-memory PDF uploads, with TV1's rules."""
    v2 = bool(config.get("corpus_v2"))
    pages: list[dict[str, Any]] = []
    sentences: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    for raw in raw_pages:
        raw_text = raw.get("raw_text", raw.get("text", ""))
        text = normalize_text(OCR_CONTROL.sub(" ", raw_text) if v2 else raw_text)
        warnings = list(raw.get("quality_warnings", []))
        current_quality = quality_warnings(
            text, config.get("min_text_chars", 30), config.get("max_bad_ratio", 0.02)
        )
        warnings.extend(current_quality)
        page_number = raw["page"]
        section = page_section(text) if v2 else detect_section(text[:1500])
        page = {k: v for k, v in raw.items() if k != "tables"}
        page.update(
            document_id=row["document_id"],
            raw_text=raw_text,
            text=text,
            section_type=section,
            quality_warnings=sorted(set(warnings)),
            status="needs_review"
            if raw.get("status") == "needs_review" or bool(current_quality)
            else "success",
        )
        pages.append(page)
        if text:
            page_sentences = split_sentences(
                text, row["document_id"], page_number, section, len(sentences)
            )
            if v2:
                for sentence in page_sentences:
                    sentence["section"] = SECTION_NAMES[section]
            sentences.extend(page_sentences)
        for index, table in enumerate(raw.get("tables", []), 1):
            if v2:
                table = financial_headers(table, text, section, int(row["period_end"][:4]))
            structured = structure_table(
                table, row["document_id"], page_number, index, row.get("number_locale")
            )
            for key in ("raw_html", "raw_page_span"):
                if key in table:
                    structured[key] = table[key]
            tables.append(structured)
    if not any(page["text"] and page["status"] == "success" for page in pages):
        raise UnreadableError(
            "UNREADABLE:NO_USABLE_PAGE_TEXT",
            [
                {
                    key: page.get(key)
                    for key in ("page", "status", "quality_warnings", "extraction_method")
                }
                for page in pages
            ],
        )
    eligibility = corpus_eligibility(row, root)
    if v2:
        eligibility.append("V2_MEMBERSHIP_POLICY_PENDING")
    partial = any(page["status"] != "success" for page in pages)
    if any(page.get("page_provenance") == "logical_page_not_verified" for page in pages):
        eligibility.append("PAGE_PROVENANCE_PENDING")
    record = DocumentRecordV1(
        document_id=row["document_id"],
        company_id=row.get("company_id"),
        exchange=row.get("exchange"),
        index_group=row.get("index_group"),
        sector_type=row.get("sector_type"),
        report_type=row.get("report_type"),
        period_end=row.get("period_end"),
        source_url=row.get("source_url"),
        provenance={
            key: row.get(key)
            for key in (
                "sha256",
                "relative_path",
                "source_id",
                "source_revision",
                "source_license",
                "approval_reference",
                "source_terms_url",
                "source_attribution",
                "source_url",
                "period_end_evidence",
                "source_path",
                "downloaded_at",
            )
        },
        pages=pages,
        sentences=sentences,
        tables=tables,
        processing_status="partial" if partial else "success",
        quality_warnings=sorted(set(eligibility + (["PARTIAL_DOCUMENT"] if partial else []))),
        corpus_status="external_hnx"
        if row.get("exchange") == "HNX"
        else "pending"
        if eligibility
        else "main_eligible",
        training_ready=not eligibility and not partial,
        metadata={
            key: row.get(key)
            for key in (
                "sector",
                "period_start",
                "period_duration",
                "report_scope",
                "parent_company_id",
                "related_document_ids",
                "report_revision_group",
                "leakage_group",
                "index_snapshot",
                "synthetic",
            )
        },
    ).to_dict()
    record["processing_version"] = "tv1-corpus-v2" if v2 else PROCESSING_VERSION
    record["config_hash"] = digest(config)
    record["normalized_checksum"] = digest([page["text"] for page in pages])
    # Cells remain candidates with source labels; no calculated or gold facts.
    record["facts"] = [
        {
            "fact_id": f"candidate-{cell['cell_id']}",
            "document_id": row["document_id"],
            "metric": cell["row_label"],
            "metric_status": "pending",
            "value": cell["normalized_value"],
            "raw_value": cell["raw_text"],
            "unit": cell["normalized_unit"],
            "period": cell["period"],
            "page": cell["page"],
            "evidence_ids": [cell["cell_id"]],
            "status": "candidate_pending_review",
        }
        for table in tables
        for cell in table["cells"]
        if cell["row_index"] > 0 and cell["column_index"] > 0 and cell["parsing_status"] == "parsed"
    ]
    return record
