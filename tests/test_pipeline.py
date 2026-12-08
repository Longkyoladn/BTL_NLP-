"""End-to-end integration tests for src/pipeline (TV1 -> TV2 -> Mock TV3 -> TV4)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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
            # First attempt hallucinates wrong revenue (9999 instead of 1000)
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
