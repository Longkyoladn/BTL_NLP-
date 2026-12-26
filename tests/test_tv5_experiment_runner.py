"""Unit and integration tests for the TV5 M0-M5 / M4 batch experiment runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.tv4.run_tv4_experiments import export_ablation_report
from scripts.tv5.run_experiment_matrix import (
    ExperimentRunSpec,
    load_aligned_test_dataset,
    main,
    run_experiment_matrix,
)
from src.evaluation.adjudicator import freeze_test_manifest
from src.models.extractor.baselines import score_baseline
from src.models.extractor.evidence import extract_ranked
from src.models.extractor.records import validate_document
from src.pipeline.runner import build_golden_demo_document, default_mock_generator


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_sample_pair(
    tmp_path: Path,
) -> tuple[Path, Path, Path, dict, dict]:
    doc = build_golden_demo_document()
    doc["metadata"] = {"report_scope": "consolidated"}
    doc["provenance"] = {"sha256": "0" * 64}
    gold = {
        "document_id": doc["document_id"],
        "company_id": doc["company_id"],
        "sample_key": "DEMO_2025_annual_consolidated",
        "period": "2025-FY",
        "gold_extractive_ids": ["p1-s1", "p1-s2"],
        "facts": doc["facts"],
        "gold_summary": {
            "business_results": "Doanh thu thuần năm 2025 đạt 1.000 tỷ đồng.",
            "financial_position_and_cash_flow": "Lợi nhuận sau thuế năm 2025 đạt 120 tỷ đồng.",
            "main_drivers": "Chưa có giải trình trong tài liệu nguồn.",
            "risks_and_watch_items": "Theo dõi biên lợi nhuận và dòng tiền hoạt động.",
        },
    }
    docs_dir = tmp_path / "docs"
    gold_dir = tmp_path / "gold"
    _write_json(docs_dir / "DEMO_2025_annual_consolidated.json", doc)
    _write_json(gold_dir / "DEMO_2025_annual_consolidated.json", gold)
    manifest_path = tmp_path / "frozen_manifest.json"
    freeze_test_manifest([gold], manifest_path)
    return docs_dir, gold_dir, manifest_path, doc, gold


def test_tv5_runner_demo_cli_and_tv4_ablation_compatibility(tmp_path: Path, capsys):
    out_dir = tmp_path / "demo_out"
    rc = main(["--demo", "--output-dir", str(out_dir)])
    assert rc == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["total_documents"] == 1
    assert stdout_payload["configs"] == ["M1_demo", "M4_demo"]

    ablation_json = out_dir / "ablation_metrics.json"
    assert ablation_json.is_file()
    assert (out_dir / "tv5_batch_summary.md").is_file()
    assert (out_dir / "M1_demo" / "predictions.json").is_file()
    assert (out_dir / "M4_demo" / "predictions.json").is_file()

    # Verify direct drop-in handoff to TV4 export_ablation_report()
    tv4_out = tmp_path / "tv4_report"
    tv4_report = export_ablation_report(ablation_json, tv4_out)
    assert len(tv4_report["table1_m0_m5"]) == 2
    assert (tv4_out / "tv4_v2_experiment_report.md").is_file()


def test_tv5_runner_enforces_frozen_manifest_integrity(tmp_path: Path):
    docs_dir, gold_dir, manifest_path, _, gold = _make_sample_pair(tmp_path)

    docs, loaded_gold = load_aligned_test_dataset(docs_dir, gold_dir, frozen_manifest=manifest_path)
    assert len(docs) == 1 and len(loaded_gold) == 1

    # Tampering a single character in Gold annotation must fail closed
    tampered = dict(gold)
    tampered["period"] = "2024-FY"
    _write_json(gold_dir / "DEMO_2025_annual_consolidated.json", tampered)
    with pytest.raises(RuntimeError, match="FROZEN_TEST_INTEGRITY_ERROR"):
        load_aligned_test_dataset(docs_dir, gold_dir, frozen_manifest=manifest_path)


def test_tv5_runner_m4_exact_replay_with_precomputed_bundle_and_draft(tmp_path: Path):
    docs_dir, gold_dir, manifest_path, doc, _ = _make_sample_pair(tmp_path)
    validated = validate_document(doc)
    method, scores = score_baseline("lead-k", validated["sentences"], neighbors=8)
    pre_bundle = extract_ranked(
        validated,
        scores,
        method=method,
        top_k=4,
        token_budget=300,
        counter=None,
        include_page_table_facts=True,
        fact_policy="raw",
    )

    # Precomputed M3b attempt-0 draft intentionally has a wrong number so M4 must trigger 1 retry
    bad_first_draft = default_mock_generator(pre_bundle, None)
    bad_first_draft["business_results"] = (
        "Doanh thu thuần năm 2025 đạt 9.999 tỷ đồng. "
        "Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ nguồn."
    )

    bundles_dir = tmp_path / "bundles"
    drafts_dir = tmp_path / "drafts"
    _write_json(bundles_dir / "demo_bundle.json", pre_bundle)
    _write_json(
        drafts_dir / "demo_draft.json",
        {"document_id": doc["document_id"], "draft": bad_first_draft},
    )

    docs, loaded_gold = load_aligned_test_dataset(docs_dir, gold_dir, frozen_manifest=manifest_path)
    specs = [
        ExperimentRunSpec(
            name="M3b_replay",
            extractor_method="lead-k",
            fact_policy="raw",
            max_retries=0,
            bundles_dir=str(bundles_dir),
            initial_drafts_dir=str(drafts_dir),
        ),
        ExperimentRunSpec(
            name="M4_replay",
            extractor_method="lead-k",
            fact_policy="raw",
            max_retries=1,
            bundles_dir=str(bundles_dir),
            initial_drafts_dir=str(drafts_dir),
        ),
    ]
    out_dir = tmp_path / "matrix_out"
    summary = run_experiment_matrix(
        specs,
        docs,
        loaded_gold,
        out_dir,
        frozen_manifest=manifest_path,
    )

    m3b_metrics = summary["ablation_metrics"]["M3b_replay"]
    m4_metrics = summary["ablation_metrics"]["M4_replay"]
    assert m3b_metrics["rejection_rate"] == 1.0
    assert m3b_metrics["retry_used_docs"] == 0
    assert m4_metrics["rejection_rate"] == 0.0
    assert m4_metrics["retry_used_docs"] == 1
    assert m4_metrics["retry_recovered_docs"] == 1
