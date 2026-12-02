"""Measured data quality/EDA, with input failures retained in denominators."""

from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Any


def describe(values: list[int]) -> dict[str, int | float | None]:
    values = sorted(values)
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "p90": values[min(len(values) - 1, int((len(values) - 1) * 0.9))] if values else None,
    }


def dataset_statistics(records: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    outcomes = manifest["outcomes"]
    valid = sum(row["status"] in {"success", "partial"} for row in outcomes)
    pages = [page for record in records for page in record["pages"]]
    tables = [table for record in records for table in record["tables"]]
    cells = [cell for table in tables for cell in table["cells"]]
    attempts = len(outcomes)

    def counter(key: str) -> dict[str, int]:
        return dict(Counter(str(record.get(key)) for record in records))

    section_lengths: dict[str, int] = {}
    for page in pages:
        section_lengths[page["section_type"]] = section_lengths.get(page["section_type"], 0) + len(
            page["text"].split()
        )
    return {
        "data_version": manifest["data_version"],
        "input_documents": manifest["input_count"],
        "attempted_documents": attempts,
        "records_created": len(records),
        "records_valid": valid,
        "records_invalid": sum(row["status"] == "invalid" for row in outcomes),
        "documents_without_record": sum(row["status"] == "failed" for row in outcomes),
        "unreadable_documents": sum("UNREADABLE" in row.get("error", "") for row in outcomes),
        "partial_documents": sum(record["processing_status"] == "partial" for record in records),
        "schema_pass_rate_created": valid / len(records) if records else None,
        "schema_success_rate_all_inputs": valid / manifest["input_count"]
        if manifest["input_count"]
        else None,
        "training_ready_documents": sum(row["training_ready"] for row in outcomes),
        "quarantined_documents": sum(not row["training_ready"] for row in outcomes),
        "companies": len({r["company_id"] for r in records if r["company_id"]}),
        "sources": counter("source_url"),
        "report_types": counter("report_type"),
        "years": dict(Counter(str(r["period_end"])[:4] for r in records)),
        "sectors": dict(Counter(str(r.get("metadata", {}).get("sector")) for r in records)),
        "pages_per_document": describe([len(r["pages"]) for r in records]),
        "sentences_per_document": describe([len(r["sentences"]) for r in records]),
        "words_per_document": describe(
            [sum(len(p["text"].split()) for p in r["pages"]) for r in records]
        ),
        "characters_per_document": describe(
            [sum(len(p["text"]) for p in r["pages"]) for r in records]
        ),
        "section_word_counts": section_lengths,
        "length_unit": "whitespace_words_not_model_tokens",
        "tables": len(tables),
        "cells": len(cells),
        "table_rows": sum(len(t["rows"]) for t in tables),
        "table_columns": describe(
            [max([len(row) for row in t["rows"]], default=0) for t in tables]
        ),
        "tables_per_document": describe([len(r["tables"]) for r in records]),
        "empty_cell_rate": sum(not c["raw_text"].strip() for c in cells) / len(cells)
        if cells
        else None,
        "number_parsing": dict(Counter(c["parsing_status"] for c in cells)),
        "pages_by_method": dict(Counter(p["extraction_method"] for p in pages)),
        "pages_needing_review": sum(p["status"] != "success" for p in pages),
        "ocr_attempted_pages": sum(
            p["extraction_method"] == "tesseract"
            or any(w.startswith("OCR_") for w in p["quality_warnings"])
            for p in pages
        ),
        "ocr_error_rate": None,
        "ocr_error_rate_note": "NOT MEASURED: no human gold OCR reference",
        "page_warnings": dict(Counter(w for p in pages for w in p["quality_warnings"])),
        "human_reviewed_samples": 0,
    }


def eda_svg(statistics: dict[str, Any]) -> str:
    """Small static bar chart; categories are actual measured report types."""
    import html

    counts = statistics["report_types"]
    maximum = max(counts.values(), default=1)
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{100 + 45 * len(counts)}" role="img" aria-label="Measured report types">',
        '<rect width="100%" height="100%" fill="white"/><text x="20" y="35" font-size="22">TV1: measured report types</text>',
    ]
    for index, (kind, count) in enumerate(sorted(counts.items())):
        y = 65 + index * 45
        pieces.append(
            f'<text x="20" y="{y + 17}" font-size="14">{html.escape(kind)}</text><rect x="260" y="{y}" width="{400 * count / maximum:.1f}" height="25" fill="#2563eb"/><text x="{275 + 400 * count / maximum:.1f}" y="{y + 17}">{count}</text>'
        )
    return "".join(pieces) + "</svg>"
