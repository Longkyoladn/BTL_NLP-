"""Tests for corpus manifests, V2 Silver/Gold annotation validation, and TV2/TV3 exporters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.annotation.build_corpus_v2 import (
    build_annotation_template,
    build_reading_guide,
)
from scripts.annotation.export_model_datasets import export_model_datasets
from scripts.annotation.validate_annotations import (
    _load_source_record,
    validate_single_annotation,
)
from src.data.manifest import read_json, write_json


def _pad(prefix: str, target_words: int) -> str:
    words = prefix.split()
    if len(words) >= target_words:
        return prefix
    return prefix + " " + " ".join(["từ"] * (target_words - len(words)))


def _make_synthetic_sample(
    base_rec: dict[str, Any],
    tmp_path: Path,
    doc_hex: str,
    company: str,
    split: str,
    sample_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rec = json.loads(json.dumps(base_rec))
    doc_id = f"sha256:{doc_hex * 64}"
    rec["document_id"] = doc_id
    rec["company_id"] = company
    rec["training_ready"] = True
    rec["corpus_status"] = "main_eligible"
    rec["processing_status"] = "success"
    rec["metadata"]["synthetic"] = False
    rec["provenance"]["sha256"] = doc_hex * 64
    rec["normalized_checksum"] = doc_hex * 64
    for p in rec["pages"]:
        p["document_id"] = doc_id
        if p["page"] == 1:
            p["text"] = p["text"] + f" Công ty {company}."
    for s in rec["sentences"]:
        s["document_id"] = doc_id
    page1_text = next(p["text"] for p in rec["pages"] if p["page"] == 1)
    extra = f"Công ty {company}."
    start = page1_text.index(extra)
    rec["sentences"].append(
        {
            "document_id": doc_id,
            "sentence_id": "p1-s-extra",
            "page": 1,
            "text": extra,
            "source_order": len(rec["sentences"]),
            "source_span": [start, start + len(extra)],
            "span_coordinate": "normalized_page_unicode_codepoints",
        }
    )
    for t in rec["tables"]:
        t["document_id"] = doc_id
        for c in t["cells"]:
            c["document_id"] = doc_id
    for f in rec["facts"]:
        f["document_id"] = doc_id

    write_json(tmp_path / "processed" / split / f"{sample_key}.json", rec)
    ann = {
        "schema_version": "1",
        "sample_key": sample_key,
        "split": split,
        "document_id": doc_id,
        "company_id": company,
        "period": "2024-FY",
        "period_end": "2024-12-31",
        "report_type": "annual_consolidated",
        "report_scope": "consolidated",
        "annotation_status": "reviewed",
        "gold_extractive_ids": ["p1-s1", "p1-t1-r1-c1"],
        "facts": [
            {
                "fact_id": "f_rev_2024",
                "metric": "revenue",
                "value": "1234.56",
                "unit": "million_VND",
                "period": "2024-FY",
                "report_type": "consolidated",
                "evidence_ids": ["p1-t1-r1-c1"],
            }
        ],
        "gold_summary": {
            "business_results": _pad(
                "Doanh thu thuần năm 2024 đạt 1.234,56 triệu đồng theo báo cáo gốc.", 70
            ),
            "financial_position_and_cash_flow": _pad(
                "Tình hình tài chính và dòng tiền duy trì ổn định theo bảng cân đối kế toán.",
                65,
            ),
            "main_drivers": _pad("Chưa có giải trình trong tài liệu nguồn.", 60),
            "risks_and_watch_items": _pad(
                "Cần theo dõi khoản phải thu, tồn kho và chi phí lãi vay ở các kỳ tiếp theo.",
                65,
            ),
        },
    }
    return rec, ann


def test_corpus_v2_manifest_has_360_reports_and_zero_company_overlap() -> None:
    manifest = read_json(Path("configs/data/corpus_v2_manifest.json"))
    evidence = read_json(Path("configs/data/vn100_v2_evidence.json"))
    allowed_companies = set(evidence["company_ids"])

    assert manifest["corpus_major"] == 2
    items = manifest["items"]
    assert len(items) == 360

    by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    for item in items:
        sp = item["split"]
        counts[sp] += 1
        by_split[sp].add(item["company_id"])
        assert item["company_id"] in allowed_companies
        assert item["report_type"] == "annual_consolidated"
        assert item["sector_type"] == "non_financial"
        assert item["exchange"] == "HOSE"

    assert counts == {"train": 286, "validation": 32, "test": 42}
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["validation"].isdisjoint(by_split["test"])


def test_load_source_record_supports_v2_artifact_manifest(tmp_path: Path) -> None:
    base_rec = read_json(Path("tests/tv1/fixtures/document_record_v1.json"))
    rec, ann = _make_synthetic_sample(
        base_rec, tmp_path, "d", "COMP_D", "test", "COMP_D_2024_annual_consolidated"
    )
    write_json(
        tmp_path / "artifact_manifest.json",
        {
            "dataset_version": "tv1-v2-test",
            "documents": [
                {
                    "sample_key": "COMP_D_2024_annual_consolidated",
                    "document_id": rec["document_id"],
                    "record_path": "processed/test/COMP_D_2024_annual_consolidated.json",
                }
            ],
        },
    )
    loaded = _load_source_record(tmp_path, ann)
    assert loaded is not None
    assert loaded["document_id"] == rec["document_id"]


def test_reading_guide_and_template_from_tv1_fixture() -> None:
    record = read_json(Path("tests/tv1/fixtures/document_record_v1.json"))
    item = {
        "sample_key": "SYN_2024_annual_consolidated",
        "split": "train",
        "company_id": "SYN",
        "year": 2024,
        "period_end": "2024-12-31",
        "report_type": "annual_consolidated",
        "report_scope": "consolidated",
        "sector": "Synthetic",
        "annotation_mode": "single_plus_review",
        "annotator": "TV1",
        "reviewer": "TV2",
    }
    guide = build_reading_guide(record, item)
    assert "p1-s1" in guide
    assert "p1-t1" in guide

    template = build_annotation_template(record, item)
    assert template["document_id"] == record["document_id"]
    assert template["period"] == "2024-FY"
    assert template["annotation_status"] == "unlabeled"
    assert len(template["facts"]) >= 10


def test_v2_silver_gold_validation_gates_reject_invalid_samples(tmp_path: Path) -> None:
    base_rec = read_json(Path("tests/tv1/fixtures/document_record_v1.json"))
    rec, ann = _make_synthetic_sample(
        base_rec, tmp_path, "a", "COMP_A", "train", "COMP_A_2024_annual_consolidated"
    )

    # 1. Valid reviewed sample passes
    res_ok = validate_single_annotation(ann, rec, require_reviewed=True)
    assert res_ok["valid"] is True
    assert res_ok["verifier_status"] == "VERIFIED"

    # 2. Hallucinated number -> REJECTED
    bad_num = json.loads(json.dumps(ann))
    bad_num["gold_summary"]["business_results"] = _pad(
        "Doanh thu thuần năm 2024 đạt 9.999 triệu đồng theo báo cáo gốc.", 70
    )
    res_bad_num = validate_single_annotation(bad_num, rec, require_reviewed=True)
    assert res_bad_num["valid"] is False
    assert res_bad_num["verifier_status"] == "REJECTED"

    # 3. Summary shorter than 250 words -> rejected
    too_short = json.loads(json.dumps(ann))
    too_short["gold_summary"]["risks_and_watch_items"] = "Ngắn quá."
    res_short = validate_single_annotation(too_short, rec, require_reviewed=True)
    assert res_short["valid"] is False

    # 4. Unknown extractive evidence ID -> rejected
    bad_ev = json.loads(json.dumps(ann))
    bad_ev["gold_extractive_ids"] = ["p99-s999"]
    res_ev = validate_single_annotation(bad_ev, rec, require_reviewed=True)
    assert res_ev["valid"] is False

    # 5. Unlabeled sample blocked when require_reviewed=True
    unreviewed = json.loads(json.dumps(ann))
    unreviewed["annotation_status"] = "unlabeled"
    res_unrev = validate_single_annotation(unreviewed, rec, require_reviewed=True)
    assert res_unrev["valid"] is False

    # 6. Float value in facts forbidden (Decimal/str only)
    float_fact = json.loads(json.dumps(ann))
    float_fact["facts"][0]["value"] = 1234.56
    res_float = validate_single_annotation(float_fact, rec, require_reviewed=True)
    assert res_float["valid"] is False


def test_export_for_tv2_and_tv3_isolates_test_split_and_preserves_bundles(tmp_path: Path) -> None:
    base_rec = read_json(Path("tests/tv1/fixtures/document_record_v1.json"))
    _, ann_tr = _make_synthetic_sample(
        base_rec, tmp_path, "1", "COMP_A", "train", "COMP_A_2024_annual_consolidated"
    )
    _, ann_va = _make_synthetic_sample(
        base_rec, tmp_path, "2", "COMP_B", "validation", "COMP_B_2024_annual_consolidated"
    )
    _, ann_te = _make_synthetic_sample(
        base_rec, tmp_path, "3", "COMP_C", "test", "COMP_C_2024_annual_consolidated"
    )

    ann_dir = tmp_path / "annotations"
    write_json(ann_dir / "train_a.json", ann_tr)
    write_json(ann_dir / "val_b.json", ann_va)
    write_json(ann_dir / "test_c.json", ann_te)

    export_dir = tmp_path / "exports"
    summary = export_model_datasets(
        root=tmp_path,
        annotations_dir=ann_dir,
        output_dir=export_dir,
        require_reviewed=True,
        verify_tv2_loader=True,
    )
    assert summary["tv2_documents"] == 2
    assert summary["tv2_positive_labels"] == 2
    assert summary["tv2_fingerprint"] is not None
    assert summary["tv3_counts"] == {"train": 1, "validation": 1, "test": 1}

    # Strict V2 test-split isolation: TV2 training manifest must NEVER include test documents
    tv2_manifest = read_json(export_dir / "tv2_extractor_manifest.json")
    tv2_splits = {doc["split"] for doc in tv2_manifest["documents"]}
    assert tv2_splits == {"train", "validation"}
    assert "test" not in tv2_splits

    # TV3 JSONL exports must preserve both gold (M5) and baseline (M1) bundles + facts
    for split_name in ("train", "validation", "test"):
        lines = (
            (export_dir / f"tv3_generator_{split_name}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["gold_evidence_bundle"]["status"] == "OK"
        assert row["baseline_evidence_bundle"]["status"] == "OK"
        assert len(row["facts"]) == 1
        assert set(row["gold_summary"].keys()) == {
            "business_results",
            "financial_position_and_cash_flow",
            "main_drivers",
            "risks_and_watch_items",
        }
