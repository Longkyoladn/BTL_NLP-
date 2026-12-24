"""End-to-end integration tests for src/pipeline (TV1 -> TV2 -> Generator -> TV4)."""

from __future__ import annotations

import json
import subprocess
import sys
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
