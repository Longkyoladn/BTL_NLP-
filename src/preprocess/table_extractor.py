"""Keep table structure and each cell's source coordinates without merging pages."""

from __future__ import annotations

from typing import Any

from .number_normalizer import normalize_number
from .text_normalizer import normalize_text


def structure_table(
    raw: dict[str, Any], document_id: str, page: int, ordinal: int, locale: str | None = None
) -> dict[str, Any]:
    table_id = f"p{page}-t{ordinal}"
    rows = raw.get("rows", [])
    if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
        raise ValueError("Table rows must be arrays")
    headers = raw.get("headers") or (rows[0] if rows else [])
    has_header_row = (
        bool(rows)
        and bool(raw.get("has_header", True))
        and (not raw.get("headers") or raw.get("headers") == rows[0])
    )
    cells = []
    for r, row in enumerate(rows):
        is_header_row = r < raw.get("header_rows", int(has_header_row))
        for c, value in enumerate(row):
            if value is not None and not isinstance(value, str):
                raise ValueError("Raw cell values must be strings or null")
            cell_raw = value or ""
            if is_header_row:
                number_fields: dict[str, Any] = {
                    "raw_value": cell_raw,
                    "raw_unit": raw.get("unit_raw"),
                    "normalized_value": None,
                    "scale_factor": "1",
                    "normalized_unit": None,
                    "currency": None,
                    "parsing_status": "header",
                    "warnings": [],
                }
            else:
                unit = (raw.get("column_units") or {}).get(str(c), raw.get("unit_raw"))
                number_fields = normalize_number(cell_raw, unit, locale)
            row_label = row[0] if row else None
            if raw.get("financial_grid"):
                row_label = next(
                    (s for s in row[: min(c, 3)] if any(ch.isalpha() for ch in s)), row_label
                )
            cell = {
                "cell_id": f"{table_id}-r{r}-c{c}",
                "table_id": table_id,
                "document_id": document_id,
                "page": page,
                "row_index": r,
                "column_index": c,
                "raw_text": cell_raw,
                "normalized_text": normalize_text(cell_raw),
                "row_label": row_label,
                "column_label": headers[c] if c < len(headers) else None,
                "period": (raw.get("column_periods") or {}).get(str(c)),
                "bbox": (raw.get("cell_bboxes") or {}).get(f"{r}:{c}"),
                "source_span": None,
                **number_fields,
            }
            cells.append(cell)
    return {
        "table_id": table_id,
        "document_id": document_id,
        "page": page,
        "table_title": raw.get("table_title"),
        "section_type": raw.get("section_type", "unknown"),
        "unit_raw": raw.get("unit_raw"),
        "currency": raw.get("currency"),
        "bbox": raw.get("bbox"),
        "headers": headers,
        "rows": rows,
        "cells": cells,
        "extraction_method": raw.get("extraction_method", "imported_structured"),
        "quality_warnings": raw.get("quality_warnings", []),
    }


def extract_tables(page: Any) -> list[dict[str, Any]]:
    """Line-based pdfplumber tables; scan/borderless tables require review/import."""
    result = []
    for table in page.find_tables():
        boxes = {}
        for r, row in enumerate(table.rows):
            for c, box in enumerate(row.cells):
                boxes[f"{r}:{c}"] = list(box) if box else None
        result.append(
            {
                "rows": table.extract(),
                "bbox": list(table.bbox),
                "cell_bboxes": boxes,
                "extraction_method": "pdfplumber_lines",
                "quality_warnings": ["HEADER_UNIT_PERIOD_REQUIRE_REVIEW"],
            }
        )
    return result
