"""Unit tests for scripts/tv4/run_tv4_experiments.py using lightweight fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.tv4.run_tv4_experiments import (
    audit_annotation_status,
    freeze_corpus_test_split,
    run_gold_30_benchmark,
    run_vn100_corpus_ablation,
)


def test_run_gold_30_benchmark() -> None:
    res = run_gold_30_benchmark(Path("tests/fixtures/gold_30_numerical_cases.json"))
    assert res["total_cases"] == 30
    assert res["passed"] == 30
    assert res["accuracy"] == 1.0


def test_freeze_and_vn100_ablation_with_synthetic_corpus(tmp_path: Path) -> None:
    test_dir = tmp_path / "processed" / "test"
    test_dir.mkdir(parents=True)
    for idx, company in enumerate(["VNM", "VIC", "VNM", "VIC"]):
        doc = {
            "document_id": f"sha256:doc_{idx}",
            "company_id": company,
            "period_end": "2024-12-31",
        }
        (test_dir / f"{company}_{idx}.json").write_text(json.dumps(doc), encoding="utf-8")

    pkt_dir = tmp_path / "annotation_packets" / "test" / "VNM_0"
    pkt_dir.mkdir(parents=True)
    (pkt_dir / "annotator_a.json").write_text(
        json.dumps({"gold_summary": {"business_results": ""}}),
        encoding="utf-8",
    )

    frozen = freeze_corpus_test_split(tmp_path, tmp_path / "frozen_test_manifest.json")
    assert frozen["frozen"] is True
    assert frozen["count"] == 4

    ann = audit_annotation_status(tmp_path)
    assert ann["total_packets"] == 1
    assert ann["unfilled_count"] == 1

    ablation = run_vn100_corpus_ablation(tmp_path)
    assert ablation["total_reports"] == 4
    assert ablation["verified_clean"] == 4
    assert ablation["rejected_corrupted"] == 4
    assert ablation["recovered_after_retry"] == 4
