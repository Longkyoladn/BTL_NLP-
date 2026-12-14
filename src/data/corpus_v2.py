"""Quality checks and grounded Fact Sheets for the existing corpus builder."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Any

from src.preprocess.financial_tables import PRIMARY, folded
from src.preprocess.number_normalizer import normalize_number

from .deduplication import find_duplicates
from .manifest import digest
from .splitter import leakage_report

METRICS = {
    "doanh thu thuan": "revenue",
    "loi nhuan gop": "gross_profit",
    "loi nhuan sau thue": "net_profit",
    "tong tai san": "total_assets",
    "tong cong tai san": "total_assets",
    "no phai tra": "total_liabilities",
    "von chu so huu": "equity",
    "hang ton kho": "inventory",
    "phai thu": "receivables",
    "chi phi lai vay": "interest_expense",
    "vay va no thue tai chinh": "financial_debt",
    "vay ngan han": "short_term_debt",
    "vay dai han": "long_term_debt",
}


def report_identity_errors(record: dict[str, Any]) -> list[str]:
    head = folded("\n".join(p["text"][:2200] for p in record["pages"][:9]))
    close = date.fromisoformat(record["period_end"])
    day, month, year = close.day, close.month, close.year
    english_month = close.strftime("%B").lower()
    # The cover or audit opinion must identify the consolidated scope and annual close.
    if not re.search(r"tai\s+chinh\s+hop\s+nhat|consolidated\s+financial", head):
        return ["CONSOLIDATED_SCOPE_NOT_FOUND"]
    date_patterns = (
        rf"0?{day}\s*[/.-]\s*0?{month}\s*[/.-]\s*{year}",
        rf"0?{day}\s+thang\s+0?{month}\s+nam\s+{year}",
        rf"0?{day}\s+{english_month}\s+{year}",
        rf"{english_month}\s+0?{day},?\s+{year}",
    )
    if not re.search(r"\b(?:" + "|".join(date_patterns) + r")\b", head):
        return ["ANNUAL_PERIOD_END_NOT_FOUND"]
    return []


def fact_sheet(record: dict[str, Any]) -> dict[str, Any]:
    facts: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    metric_counts: Counter[str] = Counter()
    sections: set[str] = set()
    seen: set[str] = set()
    for table in record["tables"]:
        if table["section_type"] not in PRIMARY:
            continue
        for cell in table["cells"]:
            value = cell["normalized_value"]
            if (
                value is None
                or not cell["row_label"]
                or not re.search(r"[a-z]", folded(cell["row_label"]))
            ):
                continue
            # Exclude accounting row codes and note references before the value columns.
            width = len(table["headers"])
            if cell["column_index"] < max(1, width - 2) and not cell["period"]:
                continue
            expected = normalize_number(cell["raw_text"], cell["raw_unit"], "vi")
            if (
                not isinstance(value, str)
                or not Decimal(value).is_finite()
                or value != expected["normalized_value"]
            ):
                raise ValueError("Fact value differs from normalized source cell")
            identifier = cell["cell_id"]
            if (
                identifier in seen
                or cell["document_id"] != record["document_id"]
                or cell["page"] != table["page"]
            ):
                raise ValueError("Invalid Fact Sheet cell evidence")
            seen.add(identifier)
            label = folded(cell["row_label"])
            metric = (
                "cfo"
                if "luu chuyen tien thuan" in label and "kinh doanh" in label
                else next((m for phrase, m in METRICS.items() if phrase in label), None)
            )
            if metric == "net_profit" and (
                "cong ty me" in label or "khong kiem soat" in label or "chua phan phoi" in label
            ):
                metric = None
            unit, period = cell["normalized_unit"], cell["period"]
            counts.update(
                total=1,
                unresolved_unit=int(unit is None),
                unresolved_period=int(period is None),
                resolved=int(unit is not None and period is not None),
            )
            if unit and period:
                sections.add(table["section_type"])
                if metric:
                    metric_counts[metric] += 1
            facts.append(
                {
                    "document_id": record["document_id"],
                    "cell_id": identifier,
                    "table_id": table["table_id"],
                    "page": cell["page"],
                    "metric": metric,
                    "row_label": cell["row_label"],
                    "raw_value": cell["raw_text"],
                    "normalized_value": value,
                    "unit": unit,
                    "raw_unit": cell["raw_unit"],
                    "scale_factor": cell["scale_factor"],
                    "period": period,
                    "report_scope": record["metadata"]["report_scope"],
                    "evidence_ids": [identifier],
                    "status": "normalized_candidate" if unit and period else "unresolved",
                }
            )
    notes = [
        s["sentence_id"]
        for s in record["sentences"]
        if s.get("section") == "Thuyết minh"
        and "<table" not in s["text"].lower()
        and re.search(r"doanh thu|loi nhuan|ton kho|lai vay|phai thu|rui ro", folded(s["text"]))
    ][:40]
    return {
        "document_id": record["document_id"],
        "source_url": record["source_url"],
        "source_sha256": record["provenance"]["sha256"],
        "facts": facts,
        "note_sentence_ids": notes,
        "counts": dict(counts),
        "resolved_primary_sections": sorted(sections),
        "resolved_metrics": dict(metric_counts),
    }


def summarize(
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    splits: dict[str, str],
    rows: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    fetched: int,
    reused: int,
) -> dict[str, Any]:
    duplicate_ids = {
        key for key, count in Counter(r["document_id"] for r in records).items() if count > 1
    }
    unique = list({r["document_id"]: r for r in records}.values())
    duplicates = find_duplicates(unique)
    leakage = leakage_report(unique, splits, duplicates)
    categories = Counter(s["section"] for r in records for s in r["sentences"])
    cells: Counter[str] = Counter()
    primary_coverage: Counter[str] = Counter()
    metric_coverage: Counter[str] = Counter()
    for row in rows:
        cells.update(row["fact_sheet"])
        primary_coverage.update(row["primary_sections"])
        metric_coverage.update(row["resolved_metrics"].keys())
    companies: dict[str, list[str]] = {
        split: sorted({r["company_id"] for r in rows if r["split"] == split})
        for split in ("train", "validation", "test")
    }
    overlap = sorted(
        c for c, n in Counter(c for group in companies.values() for c in group).items() if n > 1
    )
    built_keys = {r["sample_key"] for r in rows}
    return {
        "dataset_version": "tv1-v2-"
        + digest([(r["sample_key"], r["split"], r["sha256"]) for r in rows])[:16],
        "source_revisions": manifest["source_revisions"],
        "total_selected": len(rows) + len(failures),
        "downloaded_this_run": fetched,
        "reused_this_run": reused,
        "schema_validation_rate": len(rows) / (len(rows) + len(failures))
        if rows or failures
        else 0,
        "eligible_accepted_count": 0,
        "eligibility_pending_count": len(rows),
        "company_overlap": overlap,
        "company_counts": {k: len(v) for k, v in companies.items()},
        "duplicate_document_ids": sorted(duplicate_ids),
        "deduplication": duplicates,
        "leakage": leakage,
        "section_counts": dict(categories),
        "fact_sheet_count": len(rows),
        "fact_sheet_cells": dict(cells),
        "fact_sheet_validation": {
            "valid": len(rows),
            "with_resolved_cells": sum(bool(r["fact_sheet"].get("resolved")) for r in rows),
            "resolved_primary_sections_by_document": dict(primary_coverage),
            "resolved_metric_coverage_by_document": dict(metric_coverage),
        },
        "note_evidence_documents": sum(bool(r["note_sentence_count"]) for r in rows),
        "historical_explicit_interval_count": sum(
            i["index_evidence"]["interval_covers_report_year_end"]
            for i in manifest["items"]
            if i["sample_key"] in built_keys
        ),
        "annotation_packet_count": len(rows),
        "quality_limitations": [
            "Historical constituent evidence is assessed against report year; exact sampling policy is pending",
            "Source OCR text; physical HTML anchors only; unresolved units and periods retained",
            "Unlabeled preparation corpus",
        ],
        "leakage_status": "clean"
        if leakage["passed"] and not overlap and not duplicate_ids
        else "LEAKAGE_DETECTED",
    }
