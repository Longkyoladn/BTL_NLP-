"""End-to-end integration tests for src/pipeline (TV1 -> TV2 -> Generator -> TV4)."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from src.pipeline.__main__ import main as pipeline_cli_main
from src.pipeline.runner import (
    PipelineConfig,
    build_golden_demo_document,
    default_mock_generator,
    run_pipeline,
)


def test_golden_demo_pipeline_verifies_end_to_end():
    doc = build_golden_demo_document()
    config = PipelineConfig(extractor_method="lead-k", reference_period="2025-FY")
    result = run_pipeline(doc, config=config)

    assert result.overall_status == "VERIFIED"
    assert result.retries_used == 0
    assert result.evidence_bundle["status"] == "OK"
    assert len(result.evidence_bundle["facts"]) == 2
    assert len(result.verified_summary["claim_results"]) >= 1
    assert "## 1. Kết quả kinh doanh" in result.markdown_summary
    assert len(result.audit["run_id"]) == 16


def test_pipeline_runs_on_tv1_fixture_end_to_end():
    fixture_path = Path("tests/tv1/fixtures/document_record_v1.json")
    doc = json.loads(fixture_path.read_text(encoding="utf-8"))
    result = run_pipeline(doc, config=PipelineConfig(reference_period="2024"))

    assert result.overall_status == "VERIFIED"
    assert len(result.evidence_bundle["facts"]) == 3


def test_pipeline_retries_once_on_hallucinated_number_then_verifies():
    doc = build_golden_demo_document()
    calls = {"n": 0}

    def flaky_generator(bundle, feedback):
        calls["n"] += 1
        draft = default_mock_generator(bundle, feedback)
        if calls["n"] == 1:
            draft["business_results"] = (
                "Doanh thu thuần năm 2025 đạt 9.999 tỷ đồng. "
                "Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ nguồn."
            )
        return draft

    result = run_pipeline(
        doc,
        config=PipelineConfig(max_retries=1, reference_period="2025-FY"),
        generator=flaky_generator,
    )
    assert calls["n"] == 2
    assert result.retries_used == 1
    assert result.overall_status == "VERIFIED"


def test_pipeline_rejects_after_exhausting_retry():
    doc = build_golden_demo_document()
    calls = {"n": 0}

    def always_hallucinating_generator(bundle, feedback):
        calls["n"] += 1
        draft = default_mock_generator(bundle, feedback)
        draft["business_results"] = (
            "Doanh thu thuần năm 2025 đạt 9.999 tỷ đồng. "
            "Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ nguồn."
        )
        return draft

    result = run_pipeline(
        doc,
        config=PipelineConfig(max_retries=1, reference_period="2025-FY"),
        generator=always_hallucinating_generator,
    )
    assert calls["n"] == 2
    assert result.retries_used == 1
    assert result.overall_status == "REJECTED"


def test_pipeline_supports_textrank_and_deterministic_run_id():
    doc = build_golden_demo_document()
    cfg_tr = PipelineConfig(extractor_method="textrank", reference_period="2025-FY")
    res_1 = run_pipeline(doc, config=cfg_tr)
    res_2 = run_pipeline(doc, config=cfg_tr)

    assert res_1.overall_status == "VERIFIED"
    assert res_1.audit["run_id"] == res_2.audit["run_id"]

    res_lead = run_pipeline(
        doc, config=PipelineConfig(extractor_method="lead-k", reference_period="2025-FY")
    )
    assert res_lead.audit["run_id"] != res_1.audit["run_id"]


def test_pipeline_config_preserves_positional_arguments():
    config = PipelineConfig(
        "bilstm",
        "model.ckpt",
        "cpu",
        15,
        1024,
        0,
        23,
        "0.02",
        "2025-FY",
        "legacy",
        "mock",
        None,
        fact_policy="canonical_fact_sheet",
    )
    assert (config.top_k, config.token_budget, config.max_retries, config.seed) == (15, 1024, 0, 23)
    assert (config.tolerance_ratio, config.reference_period, config.model_version) == (
        "0.02",
        "2025-FY",
        "legacy",
    )
    assert config.fact_policy == "canonical_fact_sheet"


@pytest.mark.parametrize(
    ("target", "field", "value", "error"),
    [
        ("fact", "value", "9999", "facts"),
        ("fact", "evidence_ids", ["p1-t1-r99-c99"], "facts"),
        ("fact", "document_id", "another-doc", "facts"),
        ("sentence", "source_span", [0, 1], "provenance"),
        ("sentence", "document_id", "another-doc", "provenance"),
        ("bundle", "source_fingerprint", "0" * 64, "source_fingerprint"),
        ("bundle", "period_end", "2024-12-31", "provenance"),
    ],
)
def test_pipeline_rejects_tampered_reused_evidence(target, field, value, error):
    doc = build_golden_demo_document()
    bundle = deepcopy(run_pipeline(doc).evidence_bundle)
    entry = bundle if target == "bundle" else bundle[f"{target}s"][0]
    entry[field] = value
    with pytest.raises(ValueError, match=error):
        run_pipeline(doc, evidence_bundle=bundle, initial_draft=default_mock_generator(bundle))


def test_pipeline_rejects_reused_bundle_from_changed_source_or_without_fingerprint():
    doc = build_golden_demo_document()
    bundle = run_pipeline(doc).evidence_bundle
    doc["pages"][0]["raw_text"] += " revised"
    with pytest.raises(ValueError, match="source_fingerprint"):
        run_pipeline(doc, evidence_bundle=bundle)
    bundle.pop("source_fingerprint", None)
    with pytest.raises(ValueError, match="source_fingerprint"):
        run_pipeline(doc, evidence_bundle=bundle)


def test_pipeline_rejects_fact_with_foreign_source_cell():
    doc = build_golden_demo_document()
    doc["tables"][0]["cells"][0]["document_id"] = "another-doc"
    bundle = run_pipeline(doc).evidence_bundle
    with pytest.raises(ValueError, match="Source table cell provenance"):
        run_pipeline(doc, evidence_bundle=bundle)


def test_pipeline_does_not_fall_back_to_unselected_facts():
    doc = build_golden_demo_document()
    original = run_pipeline(doc)
    bundle = {**original.evidence_bundle, "facts": []}
    config = PipelineConfig(max_retries=0, reference_period="2025-FY")
    result = run_pipeline(
        doc,
        config,
        evidence_bundle=bundle,
        initial_draft=default_mock_generator(original.evidence_bundle),
    )
    assert result.overall_status == "REJECTED"


def test_pipeline_run_id_tracks_reused_bundle_and_initial_draft():
    doc = build_golden_demo_document()
    bundle = run_pipeline(doc).evidence_bundle
    draft = default_mock_generator(bundle)
    first = run_pipeline(doc, evidence_bundle=bundle, initial_draft=draft).audit["run_id"]
    reordered = dict(reversed(list(bundle.items())))
    assert (
        first == run_pipeline(doc, evidence_bundle=reordered, initial_draft=draft).audit["run_id"]
    )
    other_bundle = {**bundle, "sentences": bundle["sentences"][:-1]}
    assert (
        first
        != run_pipeline(doc, evidence_bundle=other_bundle, initial_draft=draft).audit["run_id"]
    )
    other_draft = {**draft, "main_drivers": draft["main_drivers"] + " Theo báo cáo."}
    assert (
        first
        != run_pipeline(doc, evidence_bundle=bundle, initial_draft=other_draft).audit["run_id"]
    )


def test_pipeline_handles_no_evidence_gracefully():
    doc = build_golden_demo_document()
    result = run_pipeline(
        doc,
        config=PipelineConfig(token_budget=1, reference_period="2025-FY"),
    )
    assert result.evidence_bundle["status"] == "NO_EVIDENCE"
    assert "EXTRACTOR_NO_EVIDENCE" in result.warnings


def test_pipeline_cli_demo_writes_artifacts(tmp_path: Path):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.pipeline",
            "--demo",
            "--strict-verified",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["overall_status"] == "VERIFIED"
    assert (tmp_path / "verified_summary.json").is_file()
    assert (tmp_path / "summary.md").is_file()


def test_pipeline_cli_strict_verified_exits_2_on_rejected(tmp_path: Path, monkeypatch, capsys):
    doc = build_golden_demo_document()
    doc_path = tmp_path / "demo_doc.json"
    doc_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    def bad_generator(bundle, feedback):
        draft = default_mock_generator(bundle, feedback)
        draft["business_results"] = (
            "Doanh thu thuần năm 2025 đạt 9.999 tỷ đồng. "
            "Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ nguồn."
        )
        return draft

    monkeypatch.setattr("src.pipeline.runner.default_mock_generator", bad_generator)

    exit_code = pipeline_cli_main(
        [
            "--input",
            str(doc_path),
            "--reference-period",
            "2025-FY",
            "--strict-verified",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 2
    assert payload["overall_status"] == "REJECTED"
    assert payload["retries_used"] == 1


def test_pipeline_bilstm_requires_checkpoint():
    doc = build_golden_demo_document()
    with pytest.raises(ValueError, match="extractor_checkpoint"):
        run_pipeline(
            doc,
            config=PipelineConfig(extractor_method="bilstm", reference_period="2025-FY"),
        )


def test_pipeline_runs_with_bilstm_checkpoint(tmp_path: Path):
    from src.models.extractor.checkpoint import CHECKPOINT_VERSION, save_checkpoint
    from src.models.extractor.model import BiLSTMAttention
    from src.models.extractor.tokenizer import Vocabulary

    doc = build_golden_demo_document()
    vocab = Vocabulary.from_training_records([doc], {doc["document_id"]: "train"})
    model = BiLSTMAttention(len(vocab.tokens), embedding_dim=16, hidden_size=8)
    ckpt_path = tmp_path / "bilstm_smoke.ckpt"
    save_checkpoint(
        ckpt_path,
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "architecture": "bilstm_attention_v1",
            "epoch": 1,
            "vocabulary": list(vocab.tokens),
            "config": {
                "embedding_dim": 16,
                "hidden_size": 8,
                "window_size": 8,
                "overlap": 2,
                "max_tokens": 32,
            },
            "model": model.state_dict(),
        },
    )

    result = run_pipeline(
        doc,
        config=PipelineConfig(
            extractor_method="bilstm",
            extractor_checkpoint=str(ckpt_path),
            reference_period="2025-FY",
        ),
    )
    assert result.overall_status == "VERIFIED"
    assert result.evidence_bundle["method"] == "bilstm"
    assert len(result.evidence_bundle["facts"]) == 2


def test_m3b_and_m4_share_identical_evidence_and_first_draft_before_verifier_retry(
    tmp_path: Path,
):
    from src.models.extractor.bartpho import BartphoCounter
    from src.models.extractor.checkpoint import CHECKPOINT_VERSION, save_checkpoint
    from src.models.extractor.infer import ExtractorInference
    from src.models.extractor.model import BiLSTMAttention
    from src.models.extractor.tokenizer import Vocabulary

    doc = build_golden_demo_document()
    doc["metadata"] = {"report_scope": "consolidated"}
    doc["provenance"] = {"sha256": "0" * 64}
    doc["sentences"][0]["section"] = "KQKD"
    doc["sentences"][2]["section"] = "LCTT"
    doc["tables"][0]["section_type"] = "income_statement"
    doc["tables"][0]["headers"] = ["Chỉ tiêu", "2025"]
    doc["tables"][0]["cells"][0].update(
        {
            "document_id": doc["document_id"],
            "row_label": "Doanh thu thuần",
            "raw_text": "1.000",
            "normalized_value": "1000000000000",
            "raw_unit": "tỷ đồng",
            "normalized_unit": "VND",
            "scale_factor": "1000000000",
            "period": "2025-FY",
        }
    )
    doc["tables"][0]["cells"][1].update(
        {
            "document_id": doc["document_id"],
            "row_label": "Lợi nhuận sau thuế",
            "raw_text": "120",
            "normalized_value": "120000000000",
            "raw_unit": "tỷ đồng",
            "normalized_unit": "VND",
            "scale_factor": "1000000000",
            "period": "2025-FY",
        }
    )
    vocab = Vocabulary.from_training_records([doc], {doc["document_id"]: "train"})
    model = BiLSTMAttention(
        len(vocab.tokens), embedding_dim=16, hidden_size=8, use_structural_features=True
    )
    ckpt_path = tmp_path / "m3b_smoke.ckpt"
    save_checkpoint(
        ckpt_path,
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "architecture": "bilstm_attention_v1",
            "epoch": 1,
            "vocabulary": list(vocab.tokens),
            "config": {
                "embedding_dim": 16,
                "hidden_size": 8,
                "window_size": 8,
                "overlap": 2,
                "max_tokens": 32,
                "use_structural_features": True,
                "selection_section_bonus": 0.10,
            },
            "model": model.state_dict(),
        },
    )

    class WordTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    counter = BartphoCounter("mock-bartpho", WordTokenizer())
    standalone_infer = ExtractorInference(ckpt_path, device="cpu")
    m3b_bundle = standalone_infer.extract(
        doc,
        top_k=15,
        token_budget=1024,
        counter=counter,
        section_bonus=0.10,
        fact_policy="canonical_fact_sheet",
    )

    seen_attempts: list[tuple[dict, list | None]] = []

    def tracking_generator(bundle, feedback):
        seen_attempts.append((bundle, feedback))
        draft = default_mock_generator(bundle, feedback)
        if feedback is None:
            draft["business_results"] = (
                "Doanh thu thuần năm 2025 đạt 9.999 tỷ đồng. "
                "Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ nguồn."
            )
        return draft

    m3b_first_draft = tracking_generator(m3b_bundle, None)
    seen_attempts.clear()

    # M4 reusing M3b bundle + first draft must verify identical first draft, then retry once with feedback
    res_m4 = run_pipeline(
        doc,
        config=PipelineConfig(
            extractor_method="bilstm",
            extractor_checkpoint=str(ckpt_path),
            section_bonus=0.10,
            fact_policy="canonical_fact_sheet",
            top_k=15,
            token_budget=1024,
            max_retries=1,
            reference_period="2025-FY",
        ),
        generator=tracking_generator,
        evidence_bundle=m3b_bundle,
        initial_draft=m3b_first_draft,
    )
    assert res_m4.evidence_bundle == m3b_bundle
    assert res_m4.retries_used == 1
    assert res_m4.overall_status == "VERIFIED"
    assert len(seen_attempts) == 1 and seen_attempts[0][1] is not None

    tampered = deepcopy(m3b_bundle)
    tampered["facts"][0]["value"] = "9999999999999"
    with pytest.raises(ValueError, match="facts"):
        run_pipeline(doc, evidence_bundle=tampered, initial_draft=default_mock_generator(tampered))

    with pytest.raises(ValueError, match="document_id"):
        run_pipeline(
            doc,
            evidence_bundle={**m3b_bundle, "document_id": "wrong-doc-id"},
        )


def test_n09_canonical_totals_replay_without_weakening_m4_source_checks():
    from src.models.extractor.evidence import extract_ranked
    from src.pipeline.runner import _validate_reused_bundle

    doc = build_golden_demo_document()
    doc["metadata"] = {"report_scope": "consolidated"}
    doc["provenance"] = {"sha256": "0" * 64}
    doc["facts"] = []
    rows = [
        ("Các khoản phải thu ngắn hạn", "100000000000"),
        ("Các khoản phải thu dài hạn", "40000000000"),
        ("Vay và nợ thuê tài chính ngắn hạn", "60000000000"),
        ("Vay và nợ thuê tài chính dài hạn", "70000000000"),
    ]
    doc["tables"] = [
        {
            "document_id": doc["document_id"],
            "table_id": "p1-t1",
            "page": 1,
            "section_type": "balance_sheet",
            "headers": ["Chỉ tiêu", "2025"],
            "cells": [
                {
                    "document_id": doc["document_id"],
                    "cell_id": f"p1-t1-r{i}-c1",
                    "page": 1,
                    "row_index": i,
                    "column_index": 1,
                    "row_label": label,
                    "raw_text": value,
                    "normalized_value": value,
                    "raw_unit": "VND",
                    "normalized_unit": "VND",
                    "scale_factor": "1",
                    "period": "2025",
                }
                for i, (label, value) in enumerate(rows)
            ],
        }
    ]
    bundle = extract_ranked(
        doc,
        {s["sentence_id"]: 1.0 for s in doc["sentences"]},
        method="bilstm",
        top_k=15,
        token_budget=1024,
        counter=None,
        include_page_table_facts=True,
        fact_policy="canonical_fact_sheet",
    )
    values = {fact["metric"]: fact["value"] for fact in bundle["facts"]}
    assert values["receivables"] == "140000000000"
    assert values["total_debt"] == "130000000000"
    _validate_reused_bundle(doc, bundle)
    tampered = deepcopy(bundle)
    tampered["facts"][0]["value"] = "1"
    with pytest.raises(ValueError, match="facts"):
        _validate_reused_bundle(doc, tampered)
    tampered = deepcopy(bundle)
    tampered["source_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="source_fingerprint"):
        _validate_reused_bundle(doc, tampered)
