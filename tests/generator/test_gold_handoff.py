"""Frozen input packaging and M4 handoff, using synthetic source records only."""

from __future__ import annotations

import copy
import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.tv3.build_gold_input import build_gold_input
from src.models.extractor.evidence import build_evidence_bundle
from src.models.extractor.records import source_fingerprint
from src.models.generator.config import GeneratorConfig
from src.models.generator.gold_inference import run, validate_inputs, write_m4_handoff
from src.pipeline.runner import build_golden_demo_document


def source_rows():
    doc = build_golden_demo_document()
    bundle = build_evidence_bundle(
        doc,
        [{**s, "salience_score": 1.0} for s in doc["sentences"]],
        method="bilstm",
        tokens_used=50,
        include_page_table_facts=True,
    )
    bundle["source_fingerprint"] = source_fingerprint(doc)
    row = {
        "document_id": doc["document_id"],
        "company_id": doc["company_id"],
        "split": "test",
        "evidence_bundles": {"M3": bundle},
    }
    frozen = {
        "split": "test",
        "total_samples": 1,
        "samples": [{"document_id": doc["document_id"], "company_id": doc["company_id"]}],
    }
    return row, frozen


@pytest.mark.parametrize(
    "mutation", ["duplicate", "company", "label", "fingerprint", "bundle_label"]
)
def test_source_only_frozen_inference_rejects_invalid_handoffs(mutation):
    row, frozen = source_rows()
    validate_inputs([row], "M3", frozen, development=True)
    rows = [copy.deepcopy(row)]
    if mutation == "duplicate":
        rows.append(row)
    elif mutation == "company":
        rows[0]["company_id"] = "OTHER"
    elif mutation == "label":
        rows[0]["gold_summary"] = {}
    elif mutation == "fingerprint":
        rows[0]["evidence_bundles"]["M3"].pop("source_fingerprint")
    else:
        rows[0]["evidence_bundles"]["M3"]["gold_summary"] = {}
    with pytest.raises(ValueError):
        validate_inputs(rows, "M3", frozen, development=True)


def test_gold_inference_uses_shared_generation_and_keeps_invalid_outputs(tmp_path, monkeypatch):
    row, frozen = source_rows()
    calls = []

    def generate(rows, config, experiment, metadata, *, split):
        calls.append((rows, config, experiment, metadata, split))
        return [
            {
                "document_id": row["document_id"],
                "status": "INVALID_FORMAT",
                "summary_draft": None,
                "raw_text": "invalid model output",
            }
        ], {"samples": 1}

    monkeypatch.setattr("src.models.generator.gold_inference.generate_predictions", generate)
    output = tmp_path / "M3.jsonl"
    results, metrics = run(
        [row],
        "M3",
        GeneratorConfig(num_beams=4),
        output,
        {"dataset_version": "synthetic"},
        frozen_manifest=frozen,
        development=True,
    )
    assert len(calls) == 1 and calls[0][-1] == "test" and metrics["samples"] == 1
    assert json.loads(output.read_text("utf-8"))["summary_draft"] is None
    write_m4_handoff(results, {row["document_id"]: row["evidence_bundles"]["M3"]}, tmp_path)
    [draft_file] = (tmp_path / "drafts").glob("*.json")
    assert json.loads(draft_file.read_text("utf-8"))["raw_text"] == "invalid model output"
    assert len(list((tmp_path / "bundles").glob("*.json"))) == 1


def test_gold_input_zip_contains_reviewable_code_and_no_reference_labels(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    entries = []
    for index in range(30):
        doc_id = "sha256:" + hashlib.sha256(str(index).encode()).hexdigest()
        doc = {
            "document_id": doc_id,
            "company_id": f"SYNTH_{index}",
            "pages": [{"page": 1, "text": "Synthetic source."}],
            "gold_summary": {"secret": "must stay out"},
            "facts": [{"secret": True}],
        }
        (docs_dir / f"{index}.json").write_text(json.dumps(doc), "utf-8")
        entries.append({"document_id": doc_id, "company_id": doc["company_id"]})
    manifest = tmp_path / "frozen.json"
    manifest.write_text(
        json.dumps({"split": "test", "total_samples": 30, "samples": entries}), "utf-8"
    )
    output = tmp_path / "input.zip"
    assert (
        build_gold_input(docs_dir, manifest, output)
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )
    with ZipFile(output) as archive:
        hashes = json.loads(archive.read("SOURCE_SHA256SUMS.json"))
        assert "src/models/generator/gold_inference.py" in hashes
        assert "src/models/generator/predict.py" in hashes
        assert all(
            hashlib.sha256(archive.read(name)).hexdigest() == digest
            for name, digest in hashes.items()
        )
        pages = archive.read("TV3_Gold30_pages.jsonl").decode()
        assert len(pages.splitlines()) == 30
        assert "gold_summary" not in pages and "secret" not in pages and '"facts"' not in pages
