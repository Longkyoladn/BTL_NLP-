"""Unit tests for the TV4 evaluation harness (src/evaluation)."""

import json
from pathlib import Path

from src.evaluation import (
    VERIFIER_LABELS,
    compute_cohens_kappa,
    evaluate_extractive_agreement,
    evaluate_extractor,
    evaluate_generator,
    evaluate_verifier,
)
from src.evaluation.runner import run_evaluation


def test_evaluate_extractor() -> None:
    res = evaluate_extractor(
        predicted_ids=["s1", "s2", "s3"],
        gold_extractive_ids=["s1", "s2", "s4"],
        fact_evidence_ids=["s1", "s4"],
        token_budget_ids=["s1", "s2"],
    )
    assert res["precision"] == 0.6667
    assert res["recall"] == 0.6667
    assert res["f1"] == 0.6667
    assert res["recall_at_token_budget"] == 0.6667
    assert res["fact_coverage"] == 0.5


def test_evaluate_generator_compliance_and_rouge() -> None:
    valid_pred = {
        "business_results": " ".join(["doanh"] * 70),
        "financial_position_and_cash_flow": " ".join(["tài"] * 65),
        "main_drivers": " ".join(["nguyên"] * 60),
        "risks_and_watch_items": " ".join(["rủi"] * 65),
    }
    invalid_pred = {
        "business_results": "ngắn quá",
        "financial_position_and_cash_flow": "thiếu từ",
        "main_drivers": "",
        "risks_and_watch_items": "ok",
    }
    ref = " ".join(["doanh"] * 70 + ["tài"] * 65 + ["nguyên"] * 60 + ["rủi"] * 65)

    res = evaluate_generator([valid_pred, invalid_pred], [ref, ref])
    assert res["format_compliance_rate"] == 0.5
    assert res["rouge1"] == 0.5
    assert res["rougeL"] == 0.5
    assert res["bertscore_f1"] > 0.0
    assert res["bertscore_mode"] in {"bert_score", "rouge1_fallback"}


def test_evaluate_verifier_and_confusion_matrix() -> None:
    expected = ["verified", "verified", "conflict", "unsupported", "wrong_period", "ambiguous_unit"]
    actual = ["verified", "conflict", "conflict", "unsupported", "wrong_period", "ambiguous_unit"]
    overall = ["VERIFIED", "REJECTED", "REJECTED", "REJECTED", "REJECTED", "REJECTED"]

    res = evaluate_verifier(expected, actual, overall_statuses=overall)
    assert res["number_precision"] == 1.0
    assert res["number_recall"] == 0.5
    assert res["number_f1"] == 0.6667
    assert res["unsupported_claim_rate"] == round(1 / 6, 4)
    assert res["rejection_rate"] == round(5 / 6, 4)

    cm = res["confusion_matrix"]
    assert set(cm.keys()) == set(VERIFIER_LABELS)
    assert cm["verified"]["verified"] == 1
    assert cm["verified"]["conflict"] == 1
    assert cm["conflict"]["conflict"] == 1


def test_cohens_kappa_and_extractive_agreement() -> None:
    perfect = compute_cohens_kappa(["verified", "conflict", "unsupported"], ["verified", "conflict", "unsupported"])
    assert perfect["observed_agreement"] == 1.0
    assert perfect["cohens_kappa"] == 1.0

    ext = evaluate_extractive_agreement(
        universe_ids=["s1", "s2", "s3", "s4"],
        annotator_a_ids=["s1", "s2"],
        annotator_b_ids=["s1", "s2", "s3"],
    )
    assert ext["observed_agreement"] == 0.75
    assert ext["cohens_kappa"] == 0.5


def test_runner_cli_outputs_json_and_markdown(tmp_path: Path) -> None:
    input_file = tmp_path / "eval_input.json"
    output_file = tmp_path / "eval_report.json"
    input_file.write_text(
        json.dumps(
            {
                "extractor": {
                    "predicted_ids": ["s1", "s2"],
                    "gold_extractive_ids": ["s1", "s3"],
                },
                "verifier": {
                    "expected_statuses": ["verified", "conflict"],
                    "actual_statuses": ["verified", "conflict"],
                },
            }
        ),
        encoding="utf-8",
    )

    report = run_evaluation(stage="all", input_path=input_file, output_path=output_file)
    assert output_file.exists()
    assert output_file.with_suffix(".md").exists()
    assert "run_id" in report["metadata"]
    assert report["results"]["verifier"]["number_f1"] == 1.0
