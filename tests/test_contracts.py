"""Contract tests verifying shared V1 schemas across TV1, TV2, and TV4."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from schemas.contracts import (
    DocumentRecordV1Contract,
    EvidenceBundleV1Contract,
    FactItemV1,
    ReportScope,
    UnitTypeV1,
    adapt_tv1_fact_to_v1,
    normalize_report_scope,
    to_verifier_fact_dict,
)
from src.models.extractor.evidence import build_evidence_bundle
from src.preprocess.table_extractor import structure_table
from src.verifier.schemas import FactItem, ReportType


def test_table_header_years_are_not_scaled_as_currency():
    raw = {
        "rows": [
            ["Chỉ tiêu", "2024", "2023"],
            ["Doanh thu thuần", "1.234,56", "1.000,00"],
        ],
        "unit_raw": "triệu đồng",
        "column_periods": {"1": "2024", "2": "2023"},
    }
    table = structure_table(raw, "sha256:" + "a" * 64, page=1, ordinal=1, locale="vi")
    row0 = [c for c in table["cells"] if c["row_index"] == 0]
    for header_cell in row0:
        assert header_cell["parsing_status"] == "header"
        assert header_cell["normalized_value"] is None
        assert header_cell["scale_factor"] == "1"
        assert header_cell["normalized_unit"] is None

    rev_2024 = next(
        c for c in table["cells"] if c["row_index"] == 1 and c["column_index"] == 1
    )
    assert rev_2024["parsing_status"] == "parsed"
    assert rev_2024["normalized_value"] == "1234560000.00"


def test_table_without_header_still_parses_row_zero():
    raw = {
        "headers": ["Chỉ tiêu", "2024"],
        "rows": [["Doanh thu thuần", "100"]],
        "unit_raw": "tỷ đồng",
    }
    table = structure_table(raw, "sha256:" + "b" * 64, page=1, ordinal=1, locale="vi")
    val_cell = next(
        c for c in table["cells"] if c["row_index"] == 0 and c["column_index"] == 1
    )
    assert val_cell["parsing_status"] == "parsed"
    assert val_cell["normalized_value"] == "100000000000"


def test_tv1_fact_adapter_resolves_report_type_and_field_mismatches():
    tv1_fact = {
        "fact_id": "candidate-p1-t1-r1-c1",
        "document_id": "sha256:" + "c" * 64,
        "metric": "Doanh thu thuần",
        "normalized_value": "1234560000.00",
        "normalized_unit": "VND",
        "period": "2024",
        "page": 1,
        "evidence_ids": ["p1-t1-r1-c1"],
    }
    v1 = adapt_tv1_fact_to_v1(
        tv1_fact,
        default_report_type="quarterly_consolidated",
        metric_override="revenue",
    )
    assert v1 is not None
    assert v1.value == Decimal("1234560000.00")
    assert v1.unit == UnitTypeV1.VND
    assert v1.report_type == ReportScope.CONSOLIDATED

    verifier_fact = FactItem(**to_verifier_fact_dict(v1))
    assert verifier_fact.report_type == ReportType.CONSOLIDATED
    assert verifier_fact.value == Decimal("1234560000.00")


def test_tv4_fact_item_coerces_tv1_report_types():
    assert normalize_report_scope("annual_separate") == ReportScope.SEPARATE
    fact = FactItem(
        fact_id="f1",
        metric="revenue",
        value="1000",
        unit="billion_VND",
        period="2025-Q4",
        report_type="quarterly_consolidated",
    )
    assert fact.report_type == ReportType.CONSOLIDATED

    with pytest.raises(ValueError):
        FactItemV1(
            fact_id="f2",
            metric="revenue",
            value=1000.5,  # floats must remain forbidden
            unit="VND",
            period="2025",
        )


def test_tv1_fixture_flows_into_tv2_bundle_preserving_table_facts():
    fixture_path = Path("tests/tv1/fixtures/document_record_v1.json")
    doc = json.loads(fixture_path.read_text(encoding="utf-8"))
    DocumentRecordV1Contract.model_validate(doc)

    selected = [{**doc["sentences"][0], "salience_score": 1.0}]
    # Default TV2 behavior preserves existing unit test contract (empty cell-only facts)
    strict_bundle = build_evidence_bundle(doc, selected, method="lead-k", tokens_used=10)
    assert strict_bundle["facts"] == []

    # Pipeline integration flag preserves TV1 table cell facts on selected pages
    integrated_bundle = build_evidence_bundle(
        doc, selected, method="lead-k", tokens_used=10, include_page_table_facts=True
    )
    EvidenceBundleV1Contract.model_validate(integrated_bundle)
    assert len(integrated_bundle["facts"]) == 3
