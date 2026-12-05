"""Automated pytest runner for the 30-case gold numerical verification benchmark."""

import json
from pathlib import Path

import pytest

from src.verifier import FactItem, SummaryDraftV1, verify_summary

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "gold_30_numerical_cases.json"


def _load_cases() -> list[dict]:
    with FIXTURE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pad_words(prefix: str, target_words: int) -> str:
    current = len(prefix.split())
    if current >= target_words:
        return prefix
    return prefix + " " + " ".join(["từ"] * (target_words - current))


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["case_id"])
def test_gold_30_numerical_case(case: dict) -> None:
    """Verify each of the 30 gold numerical cases matches its expected status."""
    facts = [FactItem(**f) for f in case["facts"]]
    draft = SummaryDraftV1(
        business_results=_pad_words(case["claim_text"], 70),
        financial_position_and_cash_flow=" ".join(["từ"] * 65),
        main_drivers=" ".join(["từ"] * 60),
        risks_and_watch_items=" ".join(["từ"] * 65),
    )

    result = verify_summary(draft, facts, reference_period="2025-Q4")

    if case["expected_status"] == "no_claims":
        assert result.claim_results == [], f"{case['case_id']}: expected no claims"
    else:
        assert len(result.claim_results) >= 1, f"{case['case_id']}: no claim extracted"
        actual_status = result.claim_results[0].status.value
        assert actual_status == case["expected_status"], (
            f"{case['case_id']} ({case['category']}): "
            f"expected {case['expected_status']}, got {actual_status}. "
            f"Reason: {result.claim_results[0].reason}"
        )
