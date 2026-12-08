"""Prepare unreviewed source evidence; TV4 owns guideline and adjudication."""

from __future__ import annotations

import random
import re
from typing import Any


def prepare_annotation(
    records: list[dict[str, Any]], sample_size: int = 100, seed: int = 42
) -> dict[str, Any]:
    if sample_size < 1:
        raise ValueError("Sample size must be positive")
    inputs, candidates = [], []
    for record in sorted(records, key=lambda row: row["document_id"]):
        inputs.append(
            {
                "document_id": record["document_id"],
                "company_id": record["company_id"],
                "period_end": record["period_end"],
                "report_type": record["report_type"],
                "provenance": record["provenance"],
                "pages": record["pages"],
                "sentences": record["sentences"],
                "tables": record["tables"],
                "facts": record["facts"],
                "gold_extractive_ids": [],
                "gold_summary": None,
                "summary_fields": [
                    "business_results",
                    "financial_position_and_cash_flow",
                    "main_drivers",
                    "risks_and_watch_items",
                ],
                "annotator": None,
                "reviewer": None,
                "annotation_status": "unlabeled",
                "guideline_status": "pending_tv4",
                "corpus_status": record["corpus_status"],
            }
        )
        for table in record["tables"]:
            for cell in table["cells"]:
                if (
                    cell["row_index"] < 1
                    or cell["column_index"] < 1
                    or cell["parsing_status"] == "missing"
                    or not re.search(r"\d", cell["raw_text"])
                ):
                    continue
                candidates.append(
                    {
                        "sample_id": record["document_id"] + ":" + cell["cell_id"],
                        "document_id": record["document_id"],
                        "company_id": record["company_id"],
                        "page": cell["page"],
                        "evidence_id": cell["cell_id"],
                        "raw_evidence": {
                            "row_label": cell["row_label"],
                            "column_label": cell["column_label"],
                            "raw_text": cell["raw_text"],
                        },
                        "raw_number": cell["raw_text"],
                        "parser_output_value": cell["normalized_value"],
                        "expected_value_human": None,
                        "unit": cell["normalized_unit"],
                        "period": cell["period"],
                        "metric_candidate": cell["row_label"],
                        "parsing_status": cell["parsing_status"],
                        "review_status": "pending",
                        "reviewer": None,
                        "error_notes": None,
                    }
                )
    # A deterministic shuffled sample never duplicates evidence to fill the quota.
    random.Random(seed).shuffle(candidates)
    manual = candidates[:sample_size]
    return {
        "annotation_inputs": inputs,
        "manual_number_samples": manual,
        "summary": {
            "requested": sample_size,
            "available": len(candidates),
            "selected": len(manual),
            "shortfall": max(0, sample_size - len(manual)),
            "human_reviewed": 0,
            "seed": seed,
            "guideline_status": "pending_tv4",
        },
    }
