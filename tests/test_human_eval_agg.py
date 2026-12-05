"""Unit tests for blind human evaluation aggregator and regression gate."""

import pytest

from src.evaluation import (
    aggregate_blind_evaluations,
    check_regression_gate,
    format_human_eval_markdown,
)


def test_aggregate_blind_evaluations_unblinds_and_computes_stats() -> None:
    mapping_key = {
        "R1": {
            "System_A": "Baseline_BARTpho",
            "System_B": "Full_Pipeline_Verifier",
        },
        "R2": {
            "System_A": "Full_Pipeline_Verifier",
            "System_B": "Baseline_BARTpho",
        },
    }
    sheets = [
        {
            "evaluator_id": "E1",
            "scores": [
                {"report_id": "R1", "blind_id": "System_A", "factuality": 3, "completeness": 4, "coherence": 4, "analytical_utility": 3},
                {"report_id": "R1", "blind_id": "System_B", "factuality": 5, "completeness": 5, "coherence": 5, "analytical_utility": 5},
                {"report_id": "R2", "blind_id": "System_A", "factuality": 5, "completeness": 5, "coherence": 4, "analytical_utility": 5},
                {"report_id": "R2", "blind_id": "System_B", "factuality": 3, "completeness": 3, "coherence": 4, "analytical_utility": 3},
            ],
        }
    ]

    res = aggregate_blind_evaluations(sheets, mapping_key)
    full = res["systems"]["Full_Pipeline_Verifier"]
    base = res["systems"]["Baseline_BARTpho"]

    assert full["factuality"]["mean"] == 5.0
    assert base["factuality"]["mean"] == 3.0
    assert full["overall"]["mean"] > base["overall"]["mean"]

    md = format_human_eval_markdown(res)
    assert "| Full_Pipeline_Verifier |" in md

    # Out-of-range score -> ValueError
    bad_sheets = [
        {
            "evaluator_id": "E1",
            "scores": [
                {"report_id": "R1", "blind_id": "System_A", "factuality": 6, "completeness": 4, "coherence": 4, "analytical_utility": 3},
            ],
        }
    ]
    with pytest.raises(ValueError, match="must be in \\[1, 5\\]"):
        aggregate_blind_evaluations(bad_sheets, mapping_key)


def test_check_regression_gate_pass_and_fail() -> None:
    baseline = {
        "number_precision": 0.95,
        "format_compliance_rate": 1.0,
        "rougeL": 0.38,
        "bertscore_f1": 0.85,
    }
    good_current = {
        "number_precision": 0.96,
        "format_compliance_rate": 1.0,
        "rougeL": 0.39,
        "bertscore_f1": 0.86,
    }
    pass_res = check_regression_gate(good_current, baseline)
    assert pass_res["status"] == "PASSED"
    assert pass_res["violations"] == []

    bad_current = {
        "number_precision": 0.85,
        "format_compliance_rate": 1.0,
        "rougeL": 0.30,
        "bertscore_f1": 0.85,
    }
    fail_res = check_regression_gate(bad_current, baseline)
    assert fail_res["status"] == "FAILED"
    assert len(fail_res["violations"]) >= 2
