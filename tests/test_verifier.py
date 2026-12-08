"""Unit and mutation tests for the TV4 verifier module (src/verifier)."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.verifier import (
    FactItem,
    OverallStatus,
    ReportType,
    SummaryDraftV1,
    UnitType,
    VerificationStatus,
    extract_numerical_claims,
    normalize_period,
    parse_unit,
    parse_vietnamese_number,
    values_match,
    verify_summary,
)


def _pad_words(prefix: str, target_words: int) -> str:
    """Pad a prefix string with filler words to reach an exact word count."""
    current = len(prefix.split())
    if current >= target_words:
        return prefix
    return prefix + " " + " ".join(["từ"] * (target_words - current))


def _make_valid_draft(
    business: str = "Doanh thu thuần đạt 1.000 tỷ đồng.",
    financial: str = "Tổng tài sản đạt 5.200 tỷ đồng.",
    drivers: str = "chưa có giải trình trong tài liệu nguồn.",
    risks: str = "Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 50 tỷ đồng.",
) -> SummaryDraftV1:
    """Build a valid 260-word SummaryDraftV1 for mutation testing."""
    return SummaryDraftV1(
        business_results=_pad_words(business, 70),
        financial_position_and_cash_flow=_pad_words(financial, 65),
        main_drivers=_pad_words(drivers, 60),
        risks_and_watch_items=_pad_words(risks, 65),
    )


@pytest.fixture
def sample_facts() -> list[FactItem]:
    """Sample EvidenceBundle facts for mutation testing."""
    return [
        FactItem(
            fact_id="f_rev_cur",
            metric="revenue",
            value="1000",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r1_c1"],
        ),
        FactItem(
            fact_id="f_rev_prev",
            metric="revenue",
            value="800",
            unit=UnitType.BILLION_VND,
            period="2024-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r1_c2"],
        ),
        FactItem(
            fact_id="f_net_profit_cur",
            metric="net_profit",
            value="120",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r10_c1"],
        ),
        FactItem(
            fact_id="f_assets_cur",
            metric="total_assets",
            value="5200",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_bs_r1_c1"],
        ),
        FactItem(
            fact_id="f_liab_cur",
            metric="total_liabilities",
            value="3100",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_bs_r10_c1"],
        ),
        FactItem(
            fact_id="f_cfo_cur",
            metric="cfo",
            value="-50",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_cf_r5_c1"],
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Tests for schemas.py
# ---------------------------------------------------------------------------


def test_fact_item_accepts_decimal_and_str_rejects_float() -> None:
    f_str = FactItem(
        fact_id="f1",
        metric="revenue",
        value="1250.5",
        unit=UnitType.BILLION_VND,
        period="2025-Q4",
        report_type=ReportType.CONSOLIDATED,
    )
    f_dec = FactItem(
        fact_id="f2",
        metric="revenue",
        value=Decimal("1250.5"),
        unit=UnitType.BILLION_VND,
        period="2025-Q4",
        report_type=ReportType.CONSOLIDATED,
    )
    assert f_str.value == Decimal("1250.5")
    assert f_dec.value == Decimal("1250.5")

    with pytest.raises(ValidationError, match="Float values are forbidden"):
        FactItem(
            fact_id="f3",
            metric="revenue",
            value=1250.5,  # type: ignore[arg-type]
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
        )


def test_summary_draft_word_count_boundaries() -> None:
    # Exact 250 words -> pass
    draft_250 = SummaryDraftV1(
        business_results=" ".join(["từ"] * 70),
        financial_position_and_cash_flow=" ".join(["từ"] * 60),
        main_drivers=" ".join(["từ"] * 60),
        risks_and_watch_items=" ".join(["từ"] * 60),
    )
    assert draft_250 is not None

    # Exact 400 words -> pass
    draft_400 = SummaryDraftV1(
        business_results=" ".join(["từ"] * 100),
        financial_position_and_cash_flow=" ".join(["từ"] * 100),
        main_drivers=" ".join(["từ"] * 100),
        risks_and_watch_items=" ".join(["từ"] * 100),
    )
    assert draft_400 is not None

    # 249 words -> fail
    with pytest.raises(ValidationError, match="250 and 400"):
        SummaryDraftV1(
            business_results=" ".join(["từ"] * 70),
            financial_position_and_cash_flow=" ".join(["từ"] * 60),
            main_drivers=" ".join(["từ"] * 60),
            risks_and_watch_items=" ".join(["từ"] * 59),
        )

    # 401 words -> fail
    with pytest.raises(ValidationError, match="250 and 400"):
        SummaryDraftV1(
            business_results=" ".join(["từ"] * 101),
            financial_position_and_cash_flow=" ".join(["từ"] * 100),
            main_drivers=" ".join(["từ"] * 100),
            risks_and_watch_items=" ".join(["từ"] * 100),
        )

    # Empty section -> fail
    with pytest.raises(ValidationError, match="non-empty"):
        SummaryDraftV1(
            business_results=" ".join(["từ"] * 100),
            financial_position_and_cash_flow="   ",
            main_drivers=" ".join(["từ"] * 100),
            risks_and_watch_items=" ".join(["từ"] * 100),
        )


# ---------------------------------------------------------------------------
# 2. Tests for normalizer.py
# ---------------------------------------------------------------------------


def test_parse_vietnamese_number() -> None:
    assert parse_vietnamese_number("1.250,5") == Decimal("1250.5")
    assert parse_vietnamese_number("(45,2)") == Decimal("-45.2")
    assert parse_vietnamese_number("-45,2") == Decimal("-45.2")
    assert parse_vietnamese_number("1.500.000") == Decimal("1500000")


def test_unit_conversion_and_equivalence() -> None:
    assert parse_unit("1.500 tỷ đồng") == UnitType.BILLION_VND
    assert parse_unit("1.500.000 triệu đồng") == UnitType.MILLION_VND
    assert values_match(
        Decimal("1500"),
        UnitType.BILLION_VND,
        Decimal("1500000"),
        UnitType.MILLION_VND,
    )


def test_normalize_period() -> None:
    assert normalize_period("Quý 1/2025") == "2025-Q1"
    assert normalize_period("Q1/2025") == "2025-Q1"
    assert normalize_period("cả năm 2025") == "2025-FY"
    assert normalize_period("năm 2025") == "2025-FY"
    assert normalize_period("cùng kỳ", reference_period="2025-Q3") == "2024-Q3"


# ---------------------------------------------------------------------------
# 3. Tests for checker.py (Mutation scenarios + Edge cases)
# ---------------------------------------------------------------------------


def test_verify_summary_pass_case(sample_facts: list[FactItem]) -> None:
    draft = _make_valid_draft()
    result = verify_summary(draft, sample_facts, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.VERIFIED
    assert len(result.claim_results) == 3
    assert all(r.status == VerificationStatus.VERIFIED for r in result.claim_results)


def test_verify_summary_wrong_value_conflict(sample_facts: list[FactItem]) -> None:
    draft = _make_valid_draft(business="Doanh thu thuần đạt 1.200 tỷ đồng.")
    result = verify_summary(draft, sample_facts, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.REJECTED
    assert result.claim_results[0].status == VerificationStatus.CONFLICT


def test_verify_summary_sign_flip_conflict(sample_facts: list[FactItem]) -> None:
    draft = _make_valid_draft(
        risks="Lưu chuyển tiền thuần từ hoạt động kinh doanh đạt 50 tỷ đồng."
    )
    result = verify_summary(draft, sample_facts, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.REJECTED
    assert result.claim_results[-1].status == VerificationStatus.CONFLICT


def test_verify_summary_wrong_or_ambiguous_unit(sample_facts: list[FactItem]) -> None:
    # Wrong unit: triệu đồng instead of tỷ đồng (1.000 triệu != 1.000 tỷ)
    draft_wrong_unit = _make_valid_draft(business="Doanh thu thuần đạt 1.000 triệu đồng.")
    res_wrong = verify_summary(draft_wrong_unit, sample_facts, reference_period="2025-Q3")
    assert res_wrong.overall_status == OverallStatus.REJECTED
    assert res_wrong.claim_results[0].status == VerificationStatus.CONFLICT

    # Missing unit -> ambiguous_unit
    draft_no_unit = _make_valid_draft(business="Doanh thu thuần đạt 1.000.")
    res_no_unit = verify_summary(draft_no_unit, sample_facts, reference_period="2025-Q3")
    assert res_no_unit.overall_status == OverallStatus.REJECTED
    assert res_no_unit.claim_results[0].status == VerificationStatus.AMBIGUOUS_UNIT


def test_verify_summary_wrong_period(sample_facts: list[FactItem]) -> None:
    draft = _make_valid_draft(
        business="Trong Quý 4/2025, doanh thu thuần đạt 1.000 tỷ đồng."
    )
    result = verify_summary(draft, sample_facts, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.REJECTED
    assert result.claim_results[0].status == VerificationStatus.WRONG_PERIOD


def test_verify_summary_unsupported_metric(sample_facts: list[FactItem]) -> None:
    draft = _make_valid_draft(
        risks="Hàng tồn kho cuối kỳ đạt 999 tỷ đồng."
    )
    result = verify_summary(draft, sample_facts, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.REJECTED
    assert result.claim_results[-1].status == VerificationStatus.UNSUPPORTED


def test_verify_summary_wrong_yoy_conflict(sample_facts: list[FactItem]) -> None:
    facts_with_yoy = sample_facts + [
        FactItem(
            fact_id="f_rev_yoy",
            metric="revenue_yoy",
            value="25.0",
            unit=UnitType.PERCENT,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            formula="(f_rev_cur - f_rev_prev) / |f_rev_prev| * 100",
        )
    ]
    draft = _make_valid_draft(
        business="Doanh thu thuần đạt 1.000 tỷ đồng. Tăng trưởng doanh thu thuần đạt 40,0%."
    )
    # Note: 'tăng trưởng doanh thu thuần' matches 'revenue' in current alias dict -> conflict
    result = verify_summary(draft, facts_with_yoy, reference_period="2025-Q3")
    assert result.overall_status == OverallStatus.REJECTED
    assert any(r.status == VerificationStatus.CONFLICT for r in result.claim_results)


def test_edge_cases_no_crash(sample_facts: list[FactItem]) -> None:
    # No numbers at all in summary
    draft_no_nums = _make_valid_draft(
        business="Doanh thu thuần tăng trưởng tốt trong kỳ.",
        financial="Tổng tài sản duy trì ổn định.",
        drivers="chưa có giải trình trong tài liệu nguồn.",
        risks="Không có rủi ro đáng kể.",
    )
    res_no_nums = verify_summary(draft_no_nums, sample_facts, reference_period="2025-Q3")
    assert res_no_nums.overall_status == OverallStatus.REJECTED
    assert res_no_nums.claim_results == []

    # Noisy OCR text
    draft_ocr = _make_valid_draft(business="Doanh thu thuần đạt 1.0O0 tỷ đồng.")
    res_ocr = verify_summary(draft_ocr, sample_facts, reference_period="2025-Q3")
    assert res_ocr.overall_status == OverallStatus.REJECTED

    # Empty string in extract_numerical_claims
    assert extract_numerical_claims(draft_no_nums) == []


def test_values_match_zero_vs_negative_no_name_error() -> None:
    assert values_match(Decimal("0"), UnitType.VND, Decimal("-5"), UnitType.VND) is False
    assert values_match(Decimal("0"), UnitType.VND, Decimal("0"), UnitType.VND) is True


def test_multi_number_sentence_verifies_all_numbers_and_catches_second_conflict(
    sample_facts: list[FactItem],
) -> None:
    facts = sample_facts + [
        FactItem(
            fact_id="f_np_cur",
            metric="net_profit",
            value="120",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r10_c1"],
        )
    ]

    # Both numbers valid in a single sentence
    draft_ok = _make_valid_draft(
        business="Doanh thu thuần đạt 1.000 tỷ đồng, lợi nhuận sau thuế đạt 120 tỷ đồng.",
        financial="Tổng tài sản đạt 5.200 tỷ đồng.",
        risks="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 50 tỷ đồng.",
    )
    res_ok = verify_summary(draft_ok, facts, reference_period="2025-Q3")
    assert res_ok.overall_status == OverallStatus.VERIFIED
    assert len(res_ok.claim_results) == 4
    assert all(r.status == VerificationStatus.VERIFIED for r in res_ok.claim_results)

    # First number valid, second number hallucinated -> must NOT be skipped
    draft_bad = _make_valid_draft(
        business="Doanh thu thuần đạt 1.000 tỷ đồng, lợi nhuận sau thuế đạt 999 tỷ đồng.",
        financial="Tổng tài sản đạt 5.200 tỷ đồng.",
        risks="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 50 tỷ đồng.",
    )
    res_bad = verify_summary(draft_bad, facts, reference_period="2025-Q3")
    assert res_bad.overall_status == OverallStatus.REJECTED
    assert res_bad.claim_results[0].status == VerificationStatus.VERIFIED
    assert res_bad.claim_results[1].status == VerificationStatus.CONFLICT


def test_computed_yoy_from_base_facts_without_precomputed_yoy(
    sample_facts: list[FactItem],
) -> None:
    # sample_facts has revenue 2025-Q3=1000 and 2024-Q3=800 -> YoY = 25%
    draft_ok = _make_valid_draft(
        business="Doanh thu thuần đạt 1.000 tỷ đồng, tăng 25% so với cùng kỳ.",
        financial="Tổng tài sản đạt 5.200 tỷ đồng.",
        risks="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 50 tỷ đồng.",
    )
    res_ok = verify_summary(draft_ok, sample_facts, reference_period="2025-Q3")
    assert res_ok.overall_status == OverallStatus.VERIFIED
    yoy_res = res_ok.claim_results[1]
    assert yoy_res.extracted_metric == "revenue_yoy"
    assert yoy_res.status == VerificationStatus.VERIFIED
    assert set(yoy_res.matched_fact_ids) == {"f_rev_cur", "f_rev_prev"}

    # Wrong YoY percentage -> CONFLICT against computed 25%
    draft_wrong_yoy = _make_valid_draft(
        business="Doanh thu thuần đạt 1.000 tỷ đồng, tăng 50% so với cùng kỳ.",
        financial="Tổng tài sản đạt 5.200 tỷ đồng.",
        risks="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 50 tỷ đồng.",
    )
    res_wrong = verify_summary(draft_wrong_yoy, sample_facts, reference_period="2025-Q3")
    assert res_wrong.overall_status == OverallStatus.REJECTED
    assert res_wrong.claim_results[1].status == VerificationStatus.CONFLICT


def test_computed_yoy_blocks_cross_scope_consolidated_vs_separate() -> None:
    mixed_scope_facts = [
        FactItem(
            fact_id="f_cur",
            metric="revenue",
            value="1000",
            unit=UnitType.BILLION_VND,
            period="2025-Q3",
            report_type=ReportType.CONSOLIDATED,
        ),
        FactItem(
            fact_id="f_prev_sep",
            metric="revenue",
            value="800",
            unit=UnitType.BILLION_VND,
            period="2024-Q3",
            report_type=ReportType.SEPARATE,
        ),
    ]
    draft = _make_valid_draft(
        business="Tăng trưởng doanh thu thuần đạt 25%.",
        financial="Tình hình tài chính duy trì ổn định trong kỳ báo cáo.",
        risks="Không có biến động bất thường ngoài thuyết minh.",
    )
    res = verify_summary(draft, mixed_scope_facts, reference_period="2025-Q3")
    assert res.overall_status == OverallStatus.REJECTED
    assert res.claim_results[0].status == VerificationStatus.UNSUPPORTED
