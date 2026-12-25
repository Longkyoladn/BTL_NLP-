import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.contracts import EvidenceBundleV1Contract
from src.data.manifest import checksum
from src.models.extractor.bartpho import BartphoCounter
from src.models.extractor.export import export_bundles
from src.models.generator.config import GeneratorConfig
from src.models.generator.inputs import render_evidence

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "artifact_manifest.synthetic.json"


@pytest.fixture
def export(tmp_path, monkeypatch):
    loaded = []

    def model(path, device):
        loaded.append(path.name)
        return SimpleNamespace(
            model=SimpleNamespace(use_structural_features=path.name == "m3b"),
            logits=lambda record, batch_size: {s["sentence_id"]: 0.0 for s in record["sentences"]},
        )

    monkeypatch.setattr("src.models.extractor.export.ExtractorInference", model)
    paths = [tmp_path / variant for variant in ("m3a", "m3b")]
    for path in paths:
        path.write_bytes(path.name.encode())
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [0, *text.split(), 1])
    counter = BartphoCounter("synthetic", tokenizer)
    out = tmp_path / "export"
    return (
        lambda manifest=MANIFEST: export_bundles(manifest, out, *paths, counter),
        out,
        loaded,
        tokenizer,
    )


def test_all_rows_round_trip_and_retry_preserves_output(export):
    run, out, loaded, tokenizer = export
    summary = run()
    assert loaded == ["m3a", "m3b"]
    assert summary["documents_per_split"] == {"train": 1, "validation": 2}
    assert summary["input_status_counts"] == {"OK": 8, "NO_EVIDENCE": 4}
    docs = json.loads(MANIFEST.read_text())["documents"]
    for split in ("train", "validation"):
        for method in ("lead-k", "textrank", "M3a", "M3b"):
            filename = f"{split}/{method}.jsonl"
            path = out / filename
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            assert summary["files"][filename] == {"sha256": checksum(path), "rows": len(rows)}
            assert [r["document_id"] for r in rows] == [
                d["document_id"] for d in docs if d["split"] == split
            ]
            for row in rows:
                EvidenceBundleV1Contract.model_validate(row)
                assert row["split"] == split and row["requested_method"] == method
                audit = row["input_audit"]
                if row["document_id"] == "synthetic-empty":
                    assert row["status"] == "NO_EVIDENCE" and audit["input_tokens"] == 0
                    continue
                rendered = render_evidence(row, tokenizer, GeneratorConfig())
                assert rendered.input_tokens == audit["input_tokens"] <= 1024
                assert rendered.sentence_ids == audit["input_sentence_ids"]
                assert rendered.fact_ids == audit["input_fact_ids"]
                if split == "train":
                    assert "p1-t1-r1-c1" in audit["input_cell_ids"]
    with pytest.raises(FileExistsError):
        run()
    assert json.loads((out / "export_summary.json").read_bytes()) == summary


@pytest.mark.parametrize("failure", ["duplicate", "checksum", "split", "path"])
def test_invalid_manifest_never_publishes_partial_files(export, tmp_path, failure):
    run, out, _, _ = export
    inventory = json.loads(MANIFEST.read_bytes())
    for row in inventory["documents"]:
        filename = row["record_path"]
        (tmp_path / filename).write_bytes((FIXTURES / filename).read_bytes())
    row = inventory["documents"][-1]
    if failure == "duplicate":
        inventory["documents"].append(row)
    elif failure == "checksum":
        row["sha256"] = "0" * 64
    elif failure == "split":
        row["split"] = "test"
    else:
        row["record_path"] = "../escape"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(inventory))
    with pytest.raises(ValueError):
        run(manifest)
    assert not out.exists()


def test_canonical_source_facts_derives_decimal_yoy_and_margin_with_provenance():
    from src.models.extractor.evidence import canonical_source_facts

    doc = {
        "document_id": "doc-fs-1",
        "source_url": "https://example.invalid/doc",
        "report_type": "annual_consolidated",
        "provenance": {"sha256": "a" * 64},
        "metadata": {"report_scope": "consolidated"},
        "sentences": [],
        "tables": [
            {
                "table_id": "p5-t1",
                "page": 5,
                "section_type": "income_statement",
                "headers": ["Chỉ tiêu", "2024", "2023"],
                "cells": [
                    {
                        "document_id": "doc-fs-1",
                        "cell_id": "p5-t1-r1-c1",
                        "page": 5,
                        "column_index": 1,
                        "row_label": "Doanh thu thuần",
                        "raw_text": "1.200",
                        "normalized_value": "1200",
                        "raw_unit": "VND",
                        "normalized_unit": "VND",
                        "scale_factor": "1",
                        "period": "2024-FY",
                    },
                    {
                        "document_id": "doc-fs-1",
                        "cell_id": "p5-t1-r1-c2",
                        "page": 5,
                        "column_index": 2,
                        "row_label": "Doanh thu thuần",
                        "raw_text": "1.000",
                        "normalized_value": "1000",
                        "raw_unit": "VND",
                        "normalized_unit": "VND",
                        "scale_factor": "1",
                        "period": "2023",
                    },
                    {
                        "document_id": "doc-fs-1",
                        "cell_id": "p5-t1-r2-c1",
                        "page": 5,
                        "column_index": 1,
                        "row_label": "Lợi nhuận gộp",
                        "raw_text": "300",
                        "normalized_value": "300",
                        "raw_unit": "VND",
                        "normalized_unit": "VND",
                        "scale_factor": "1",
                        "period": "2024",
                    },
                ],
            }
        ],
    }
    facts = {f["metric"] + ":" + f["period"]: f for f in canonical_source_facts(doc)}
    assert facts["revenue:2024-FY"]["value"] == "1200"
    assert facts["revenue_yoy:2024-FY"]["value"] == "20.00"
    assert facts["revenue_yoy:2024-FY"]["evidence_ids"] == ["p5-t1-r1-c1", "p5-t1-r1-c2"]
    assert facts["gross_margin:2024-FY"]["value"] == "25.00"
    assert facts["gross_margin:2024-FY"]["evidence_ids"] == ["p5-t1-r2-c1", "p5-t1-r1-c1"]
    assert canonical_source_facts({"document_id": "d", "tables": [{"cells": []}]}) == []


def test_export_bundles_accepts_official_manifest_and_canonical_fact_policy(export, tmp_path):
    _, out, _, _ = export
    official_root = tmp_path / "official_pkg"
    rec_rel = "official/records/validation/synthetic-cashflow.json"
    rec_path = official_root / rec_rel
    rec_path.parent.mkdir(parents=True)
    rec_bytes = (FIXTURES / "synthetic-cashflow.json").read_bytes()
    rec_path.write_bytes(rec_bytes)
    manifest = official_root / "official_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_version": "tv1-v2-test",
                "release_scope": "expanded_official_train_and_validation_only",
                "sha256": {rec_rel: checksum(rec_path)},
            }
        ),
        encoding="utf-8",
    )
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [0, *text.split(), 1])
    counter = BartphoCounter("synthetic", tokenizer)
    paths = [tmp_path / variant for variant in ("m3a", "m3b")]
    summary = export_bundles(
        manifest,
        out,
        *paths,
        counter,
        fact_policy="canonical_fact_sheet",
        m3b_section_bonus=0.1,
    )
    assert summary["fact_policy"] == "canonical_fact_sheet"
    assert summary["documents_per_split"] == {"validation": 1}


def test_export_bundles_filters_frozen_test_manifest_and_handles_null_record_split(
    export, tmp_path
):
    _, out, _, _ = export
    base_rec = json.loads((FIXTURES / "synthetic-cashflow.json").read_text(encoding="utf-8"))
    rows = []
    file_sha256 = {}
    for idx, (doc_id, company_id) in enumerate(
        [("doc-test-keep", "CRE"), ("doc-test-drop", "DGW")]
    ):
        rec = dict(base_rec, document_id=doc_id, company_id=company_id, split=None)
        for s in rec["sentences"]:
            s["document_id"] = doc_id
        rel = f"processed/test/{company_id}_{2023 + idx}.json"
        rec_path = tmp_path / rel
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        digest = checksum(rec_path)
        file_sha256[rel] = digest
        rows.append(
            {
                "document_id": doc_id,
                "company_id": company_id,
                "split": "test",
                "record_path": rel,
                "sha256": digest,
                "sample_key": f"{company_id}_{2023 + idx}",
            }
        )
    manifest = tmp_path / "artifact_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_version": "tv1-v2-test-inputs",
                "schema_version": "1",
                "status": "preparation_only_eligibility_pending",
                "splits": ["test"],
                "documents": rows,
                "file_sha256": file_sha256,
            }
        ),
        encoding="utf-8",
    )
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [0, *text.split(), 1])
    counter = BartphoCounter("synthetic", tokenizer)
    paths = [tmp_path / variant for variant in ("m3a", "m3b")]

    bad_frozen = tmp_path / "bad_frozen.json"
    bad_frozen.write_text(
        json.dumps(
            {
                "split": "test",
                "total_samples": 1,
                "samples": [{"document_id": "doc-test-keep", "company_id": "WRONG"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="company_id mismatch"):
        export_bundles(manifest, out, *paths, counter, frozen_test_manifest=bad_frozen)
    assert not out.exists()

    good_frozen = tmp_path / "good_frozen.json"
    good_frozen.write_text(
        json.dumps(
            {
                "split": "test",
                "total_samples": 1,
                "samples": [{"document_id": "doc-test-keep", "company_id": "CRE"}],
            }
        ),
        encoding="utf-8",
    )
    summary = export_bundles(
        manifest,
        out,
        *paths,
        counter,
        fact_policy="canonical_fact_sheet",
        m3b_section_bonus=0.1,
        frozen_test_manifest=good_frozen,
    )
    assert summary["documents_per_split"] == {"test": 1}
    assert summary["frozen_test_manifest_sha256"] == checksum(good_frozen)
    exported = [json.loads(line) for line in (out / "test/M3b.jsonl").read_bytes().splitlines()]
    assert [row["document_id"] for row in exported] == ["doc-test-keep"]
