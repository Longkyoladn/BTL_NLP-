"""Tests for the 24-report corpus manifest, annotation validator, and model dataset exporter."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.annotation.build_corpus_24 import (
    build_annotation_template,
    build_reading_guide,
)
from scripts.annotation.export_model_datasets import export_model_datasets
from scripts.annotation.validate_annotations import validate_single_annotation
from src.data.manifest import read_json, write_json


def _pad(prefix: str, target_words: int) -> str:
    words = prefix.split()
    if len(words) >= target_words:
        return prefix
    return prefix + " " + " ".join(["từ"] * (target_words - len(words)))


def test_corpus_24_manifest_has_16_4_4_and_zero_company_overlap() -> None:
    manifest = read_json(Path("configs/data/corpus_24_manifest.json"))
    snapshot = read_json(Path("configs/data/vn100_non_financial_snapshot.json"))
    allowed_companies = set(snapshot["company_ids"])

    items = manifest["items"]
    assert len(items) == 24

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

    assert counts == {"train": 16, "validation": 4, "test": 4}
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["validation"].isdisjoint(by_split["test"])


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


def test_validate_and_export_for_tv2_and_tv3(tmp_path: Path) -> None:
    base_rec = read_json(Path("tests/tv1/fixtures/document_record_v1.json"))

    def make_doc(
        doc_hex: str, company: str, split: str, sample_key: str, text_suffix: str
    ) -> tuple[dict, dict]:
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
        # Append one distinct sentence per document so TV2 leakage check sees distinct text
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

    rec_tr, ann_tr = make_doc("1", "COMP_A", "train", "COMP_A_2024_annual_consolidated", " A")
    rec_va, ann_va = make_doc("2", "COMP_B", "validation", "COMP_B_2024_annual_consolidated", " B")
    _, ann_te = make_doc("3", "COMP_C", "test", "COMP_C_2024_annual_consolidated", " C")

    # Validate single annotation passes
    res_ok = validate_single_annotation(ann_tr, rec_tr, require_reviewed=True)
    assert res_ok["valid"] is True
    assert res_ok["verifier_status"] == "VERIFIED"
    assert res_ok["extractive_sentence_ids"] == 1
    assert res_ok["extractive_cell_ids"] == 1

    # Hallucinated number must fail validation
    bad_ann = json.loads(json.dumps(ann_tr))
    bad_ann["gold_summary"]["business_results"] = _pad(
        "Doanh thu thuần năm 2024 đạt 9.999 triệu đồng theo báo cáo gốc.", 70
    )
    res_bad = validate_single_annotation(bad_ann, rec_tr, require_reviewed=True)
    assert res_bad["valid"] is False
    assert res_bad["verifier_status"] == "REJECTED"

    # Export TV2 + TV3 datasets and verify TV2 official load_training_data() accepts it
    ann_dir = tmp_path / "annotations"
    write_json(ann_dir / "train_a.json", ann_tr)
    write_json(ann_dir / "val_b.json", ann_va)
    write_json(ann_dir / "test_c.json", ann_te)

    summary = export_model_datasets(
        root=tmp_path,
        annotations_dir=ann_dir,
        output_dir=tmp_path / "exports",
        require_reviewed=True,
        verify_tv2_loader=True,
    )
    assert summary["tv2_documents"] == 2
    assert summary["tv2_positive_labels"] == 2
    assert summary["tv2_fingerprint"] is not None
    assert summary["tv3_counts"] == {"train": 1, "validation": 1, "test": 1}
