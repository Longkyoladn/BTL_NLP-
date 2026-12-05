"""Unit tests for verifier retry evaluation, ablation comparison, and error analysis."""

from src.evaluation import (
    analyze_error_breakdown,
    evaluate_with_retry,
    format_ablation_markdown,
    run_ablation_comparison,
)
from src.verifier import FactItem, ReportType, UnitType


def _pad(prefix: str, target: int) -> str:
    words = prefix.split()
    if len(words) >= target:
        return prefix
    return prefix + " " + " ".join(["từ"] * (target - len(words)))


def _make_draft(business: str) -> dict[str, str]:
    return {
        "business_results": _pad(business, 70),
        "financial_position_and_cash_flow": " ".join(["từ"] * 65),
        "main_drivers": " ".join(["từ"] * 60),
        "risks_and_watch_items": " ".join(["từ"] * 65),
    }


def test_evaluate_with_retry_recovers_and_keeps_failed() -> None:
    facts = [
        FactItem(
            fact_id="f1",
            metric="revenue",
            value="1000",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
        )
    ]
    reports = [
        # Case 1: initial fails (1200 != 1000), retry succeeds (1000) -> recovered
        {
            "evidence_facts": facts,
            "initial_draft": _make_draft("Doanh thu thuần đạt 1.200 tỷ đồng."),
            "retry_draft": _make_draft("Doanh thu thuần đạt 1.000 tỷ đồng."),
        },
        # Case 2: initial fails (1200), retry still fails (1300) -> stays REJECTED
        {
            "evidence_facts": facts,
            "initial_draft": _make_draft("Doanh thu thuần đạt 1.200 tỷ đồng."),
            "retry_draft": _make_draft("Doanh thu thuần đạt 1.300 tỷ đồng."),
        },
    ]

    res = evaluate_with_retry(reports, reference_period="2025-Q4")
    assert res["total_reports"] == 2
    assert res["initial_precision"] == 0.0
    assert res["final_precision"] == 0.5
    assert res["initial_rejection_rate"] == 1.0
    assert res["final_rejection_rate"] == 0.5
    assert res["recovered_count"] == 1

    breakdown = analyze_error_breakdown(res["final_results"])
    assert breakdown["total_errors"] == 1
    assert breakdown["by_status"]["conflict"] == 1
    assert breakdown["by_section"]["business_results"] == 1
    assert len(breakdown["top_examples"]) == 1


def test_run_ablation_comparison_and_markdown() -> None:
    configs = {
        "Baseline + BARTpho": {
            "rouge1": 0.35,
            "rouge2": 0.15,
            "rougeL": 0.30,
            "bertscore_f1": 0.80,
            "format_compliance_rate": 0.75,
            "number_precision": 0.70,
            "unsupported_claim_rate": 0.20,
            "rejection_rate": 0.50,
        },
        "Full Pipeline + Verifier_Retry": {
            "rouge1": 0.42,
            "rouge2": 0.21,
            "rougeL": 0.38,
            "bertscore_f1": 0.86,
            "format_compliance_rate": 1.0,
            "number_precision": 0.96,
            "unsupported_claim_rate": 0.02,
            "rejection_rate": 0.05,
        },
    }
    rows = run_ablation_comparison(configs)
    assert len(rows) == 2
    assert rows[1]["number_precision_pct"] == 96.0

    md = format_ablation_markdown(rows, {"by_status": {"conflict": 1}, "by_section": {"business_results": 1}})
    assert "| Full Pipeline + Verifier_Retry |" in md
    assert "| conflict | 1 |" in md
