"""Contract tests verifying shared V1/V2 schemas across TV1, TV2, TV3, TV4, and TV5."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from schemas.contracts import (
    REQUIRED_SUMMARY_SECTIONS,
    DiagnosticProbeReportV1,
    DocumentRecordV1Contract,
    ErrorAttributionCategory,
    ErrorAttributionItemV1,
    EvidenceBundleV1Contract,
    FactItemV1,
    ReportScope,
    SummaryDraftV1Contract,
    UnitTypeV1,
    adapt_tv1_fact_to_v1,
    compute_run_id,
    normalize_report_scope,
    to_verifier_fact_dict,
)
from src.models.extractor.evidence import build_evidence_bundle
from src.preprocess.table_extractor import structure_table
from src.verifier.schemas import FactItem, ReportType


def _make_sections_with_total_words(total_words: int) -> dict[str, str]:
    base, rem = divmod(total_words, len(REQUIRED_SUMMARY_SECTIONS))
    result: dict[str, str] = {}
    for idx, section in enumerate(REQUIRED_SUMMARY_SECTIONS):
        count = base + (1 if idx < rem else 0)
        result[section] = " ".join(["từ"] * count)
    return result


def test_table_without_header_still_parses_row_zero():
    raw = {
        "headers": ["Chỉ tiêu", "2024"],
        "rows": [["Doanh thu thuần", "100"]],
        "unit_raw": "tỷ đồng",
    }
    table = structure_table(raw, "sha256:" + "b" * 64, page=1, ordinal=1, locale="vi")
    val_cell = next(c for c in table["cells"] if c["row_index"] == 0 and c["column_index"] == 1)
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
    strict_bundle = build_evidence_bundle(doc, selected, method="lead-k", tokens_used=10)
    assert strict_bundle["facts"] == []

    integrated_bundle = build_evidence_bundle(
        doc, selected, method="lead-k", tokens_used=10, include_page_table_facts=True
    )
    EvidenceBundleV1Contract.model_validate(integrated_bundle)
    assert len(integrated_bundle["facts"]) == 3


@pytest.mark.parametrize("word_count", [250, 400])
def test_summary_draft_accepts_exact_word_boundaries(word_count: int):
    draft = SummaryDraftV1Contract(**_make_sections_with_total_words(word_count))
    total = sum(len(getattr(draft, sec).split()) for sec in REQUIRED_SUMMARY_SECTIONS)
    assert total == word_count


@pytest.mark.parametrize("word_count", [249, 401])
def test_summary_draft_rejects_out_of_range_word_counts(word_count: int):
    with pytest.raises(ValidationError, match="between 250 and 400 words"):
        SummaryDraftV1Contract(**_make_sections_with_total_words(word_count))


@pytest.mark.parametrize("missing_section", REQUIRED_SUMMARY_SECTIONS)
def test_summary_draft_rejects_blank_required_section(missing_section: str):
    sections = _make_sections_with_total_words(320)
    sections[missing_section] = "   "
    with pytest.raises(ValidationError, match="All 4 summary sections must be non-empty"):
        SummaryDraftV1Contract(**sections)


def test_schema_version_mismatch_fails_fast():
    with pytest.raises(ValidationError, match="Incompatible schema_version"):
        DocumentRecordV1Contract(schema_version="2", document_id="sha256:" + "0" * 64)

    with pytest.raises(ValidationError, match="Incompatible schema_version"):
        EvidenceBundleV1Contract(
            schema_version="2",
            document_id="sha256:" + "0" * 64,
            status="OK",
            method="lead-k",
            tokens_used=10,
        )


def test_compute_run_id_is_deterministic_and_config_sensitive():
    kwargs = {
        "document_checksum": "a" * 64,
        "data_version": "corpus-v2",
        "code_commit": "70bea15",
        "model_version": "M3b",
        "config": {"top_k": 8, "token_budget": 1024},
    }
    run_id_1, cfg_hash_1 = compute_run_id(**kwargs)
    run_id_2, cfg_hash_2 = compute_run_id(**kwargs)
    assert run_id_1 == run_id_2
    assert cfg_hash_1 == cfg_hash_2
    assert len(run_id_1) == 16

    changed_run_id, changed_cfg_hash = compute_run_id(
        **{**kwargs, "config": {"top_k": 12, "token_budget": 1024}}
    )
    assert changed_run_id != run_id_1
    assert changed_cfg_hash != cfg_hash_1


def test_diagnostic_probe_report_v1_validates_v2_probes_and_bounds():
    report = DiagnosticProbeReportV1(
        system_name="M3b",
        total_documents=30,
        gold_fact_recall_at_budget=0.91,
        section_coverage_rate=0.87,
        error_attributions=[
            ErrorAttributionItemV1(
                claim_text="Doanh thu đạt 1.200 tỷ đồng.",
                verifier_status="conflict",
                category=ErrorAttributionCategory.GENERATION_DISTORTION,
                evidence_present_in_bundle=True,
                reason="Source bundle states 1.000 tỷ đồng.",
            ),
            ErrorAttributionItemV1(
                claim_text="CFO đạt 50 tỷ đồng.",
                verifier_status="unsupported",
                category=ErrorAttributionCategory.EXTRACTION_MISS,
                evidence_present_in_bundle=False,
            ),
            ErrorAttributionItemV1(
                claim_text="Lợi nhuận đạt 120 tỷ đồng.",
                verifier_status="ambiguous_unit",
                category=ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE,
                evidence_present_in_bundle=True,
            ),
        ],
        noise_precision_curve={"0%": 0.96, "10%": 0.93, "25%": 0.88, "50%": 0.79},
        perturbation_faithfulness_rate=0.90,
    )
    assert len(report.error_attributions) == 3

    with pytest.raises(ValidationError, match="must be in \\[0.0, 1.0\\]"):
        DiagnosticProbeReportV1(
            system_name="M3b",
            total_documents=30,
            gold_fact_recall_at_budget=0.9,
            section_coverage_rate=0.8,
            noise_precision_curve={"10%": 1.25},
        )
