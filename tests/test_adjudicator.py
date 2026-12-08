"""Unit tests for dual-annotator diff, adjudication, and frozen test manifest."""

from pathlib import Path

import pytest

from src.evaluation import (
    diff_annotations,
    freeze_test_manifest,
    resolve_adjudication,
    verify_frozen_test,
)


def _valid_summary() -> dict[str, str]:
    return {
        "business_results": " ".join(["doanh"] * 70),
        "financial_position_and_cash_flow": " ".join(["tài"] * 65),
        "main_drivers": " ".join(["nguyên"] * 60),
        "risks_and_watch_items": " ".join(["rủi"] * 65),
    }


def test_diff_annotations_detects_extractive_and_fact_diffs() -> None:
    ann_a = {
        "gold_extractive_ids": ["s1", "s2"],
        "facts": [
            {"fact_id": "f1", "metric": "revenue", "value": "1000", "unit": "billion_VND", "period": "2025-Q4"},
            {"fact_id": "f2", "metric": "cfo", "value": "-45", "unit": "billion_VND", "period": "2025-Q4"},
        ],
        "gold_summary": _valid_summary(),
    }
    ann_b = {
        "gold_extractive_ids": ["s1", "s3"],
        "facts": [
            {"fact_id": "f1", "metric": "revenue", "value": "1200", "unit": "billion_VND", "period": "2025-Q4"},
        ],
        "gold_summary": _valid_summary(),
    }

    diff = diff_annotations(ann_a, ann_b)
    assert diff["extractive_diff"]["only_in_a"] == ["s2"]
    assert diff["extractive_diff"]["only_in_b"] == ["s3"]
    assert len(diff["fact_diff"]) == 2
    assert diff["summary_check_a"]["valid_length"] is True
    assert diff["summary_check_b"]["valid_length"] is True


def test_resolve_adjudication_sets_status_and_notes() -> None:
    merged = {"document_id": "doc_01", "gold_extractive_ids": ["s1", "s2"]}
    reviewed = resolve_adjudication(merged, "Chốt theo BCTC kiểm toán.", adjudicator_id="TV4", is_test=False)
    assert reviewed["annotation_status"] == "reviewed"
    assert reviewed["adjudicator_id"] == "TV4"
    assert reviewed["adjudication_notes"] == "Chốt theo BCTC kiểm toán."

    frozen = resolve_adjudication(merged, "Đóng băng tập test.", adjudicator_id="TV4", is_test=True)
    assert frozen["annotation_status"] == "frozen_test"


def test_freeze_and_verify_frozen_test(tmp_path: Path) -> None:
    samples = [
        {"document_id": "doc_1", "company_id": "HPG", "gold_summary": "Tóm tắt HPG 1000 tỷ."},
        {"document_id": "doc_2", "company_id": "VNM", "gold_summary": "Tóm tắt VNM 2000 tỷ."},
    ]
    manifest_path = tmp_path / "test_manifest.json"
    manifest = freeze_test_manifest(samples, manifest_path)
    assert manifest["total_samples"] == 2
    assert verify_frozen_test(samples, manifest_path) is True

    # Tamper 1 character -> must raise FROZEN_TEST_INTEGRITY_ERROR
    tampered = [
        {"document_id": "doc_1", "company_id": "HPG", "gold_summary": "Tóm tắt HPG 1001 tỷ."},
        {"document_id": "doc_2", "company_id": "VNM", "gold_summary": "Tóm tắt VNM 2000 tỷ."},
    ]
    with pytest.raises(RuntimeError, match="FROZEN_TEST_INTEGRITY_ERROR"):
        verify_frozen_test(tampered, manifest_path)
