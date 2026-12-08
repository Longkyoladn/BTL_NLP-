"""Numerical claim extraction and fact verification against source BCTC facts."""

import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from src.verifier.normalizer import (
    normalize_period,
    parse_unit,
    parse_vietnamese_number,
    values_match,
)
from src.verifier.schemas import (
    ClaimVerificationResult,
    FactItem,
    OverallStatus,
    SummaryDraftV1,
    VerificationStatus,
    VerifiedSummaryV1,
)

METRIC_ALIASES: dict[str, list[str]] = {
    "revenue_yoy": ["tăng trưởng doanh thu thuần", "tăng trưởng doanh thu"],
    "gross_profit_yoy": ["tăng trưởng lợi nhuận gộp", "tăng trưởng lãi gộp"],
    "net_profit_yoy": ["tăng trưởng lợi nhuận sau thuế", "tăng trưởng lnst"],
    "revenue": ["doanh thu thuần", "doanh thu bán hàng", "doanh thu"],
    "gross_profit": ["lợi nhuận gộp", "lãi gộp"],
    "net_profit": ["lợi nhuận sau thuế", "lnst", "lãi ròng", "lợi nhuận ròng", "lỗ sau thuế", "lỗ ròng"],
    "gross_margin": ["biên lợi nhuận gộp", "biên lãi gộp"],
    "net_margin": ["biên lợi nhuận ròng", "biên lợi nhuận sau thuế", "biên lãi ròng"],
    "total_assets": ["tổng tài sản"],
    "total_liabilities": ["tổng nợ phải trả", "nợ phải trả"],
    "total_debt": ["tổng nợ vay", "nợ vay tài chính", "nợ vay"],
    "equity": ["vốn chủ sở hữu", "vcsh"],
    "cfo": ["lưu chuyển tiền thuần từ hoạt động kinh doanh", "dòng tiền kinh doanh", "cfo"],
    "inventory": ["hàng tồn kho", "htk"],
    "receivables": ["khoản phải thu", "phải thu"],
    "interest_expense": ["chi phí lãi vay"],
}

_NUMBER_UNIT_PATTERN = re.compile(
    r"(?P<num>\(?[-+]?\d[\d.,]*\)?)\s*"
    r"(?P<unit>điểm\s+phần\s+trăm|%|phần\s+trăm|tỷ\s*(?:đồng|vnđ|vnd)?|"
    r"triệu\s*(?:đồng|vnđ|vnd)?|(?:nghìn|ngàn)\s*(?:đồng|vnđ|vnd)?|"
    r"(?:đồng|vnđ|vnd))?",
    re.IGNORECASE,
)


def _detect_metric(text: str) -> Optional[str]:
    """Identify standardized metric name from Vietnamese text using alias dictionary."""
    lowered = text.lower()
    candidates: list[tuple[int, str]] = []
    for metric, aliases in METRIC_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                candidates.append((len(alias), metric))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def extract_numerical_claims(summary: SummaryDraftV1) -> list[str]:
    """Extract sentences/clauses containing numerical claims from all 4 summary sections."""
    sections = [
        summary.business_results,
        summary.financial_position_and_cash_flow,
        summary.main_drivers,
        summary.risks_and_watch_items,
    ]
    claims: list[str] = []
    for section in sections:
        if not section or not isinstance(section, str):
            continue
        sentences = re.split(r"(?<=[.!?;])\s+", section.strip())
        for sent in sentences:
            cleaned = sent.strip()
            if cleaned and re.search(r"\d", cleaned):
                claims.append(cleaned)
    return claims


def _compute_yoy(current: Decimal, previous: Decimal) -> Optional[Decimal]:
    """Compute YoY growth (%) using Decimal: (current - prev) / |prev| * 100."""
    if previous == 0:
        return None
    try:
        return ((current - previous) / abs(previous)) * Decimal("100")
    except InvalidOperation:
        return None


def verify_summary(
    summary: SummaryDraftV1,
    facts: list[FactItem],
    reference_period: Optional[str] = None,
    tolerance_ratio: Decimal = Decimal("0.01"),
) -> VerifiedSummaryV1:
    """Verify all numerical claims in a SummaryDraftV1 against source FactItems."""
    claims = extract_numerical_claims(summary)
    claim_results: list[ClaimVerificationResult] = []

    for claim_text in claims:
        metric = _detect_metric(claim_text)
        period = normalize_period(claim_text, reference_period=reference_period)

        # Remove period/date expressions before extracting financial numbers
        text_for_num = re.sub(
            r"(?:quý|q)\s*[1-4]\s*(?:/|-|\s+năm\s+|\s+)\d{4}|"
            r"(?:cả\s+năm|năm|fy)\s*\d{4}|"
            r"\b\d{1,2}/\d{1,2}/\d{4}\b",
            " ",
            claim_text,
            flags=re.IGNORECASE,
        )
        match = _NUMBER_UNIT_PATTERN.search(text_for_num)
        if not match:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.UNSUPPORTED,
                    reason="Không trích xuất được giá trị số hợp lệ từ mệnh đề.",
                )
            )
            continue

        raw_num = match.group("num")
        raw_unit = match.group("unit") or ""
        value = parse_vietnamese_number(raw_num)
        unit = parse_unit(raw_unit)

        if value is not None and value > 0 and re.search(r"\b(?:âm|lỗ)\b", claim_text.lower()):
            value = -value

        if value is None:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.UNSUPPORTED,
                    reason=f"Không thể parse số '{raw_num}' sang Decimal.",
                )
            )
            continue

        if unit is None:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.AMBIGUOUS_UNIT,
                    reason=f"Giá trị '{raw_num}' thiếu hoặc mơ hồ đơn vị.",
                )
            )
            continue

        if metric is None:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_unit=unit,
                    extracted_period=period,
                    status=VerificationStatus.UNSUPPORTED,
                    reason="Không xác định được chỉ tiêu tài chính tương ứng trong mệnh đề.",
                )
            )
            continue

        metric_facts = [f for f in facts if f.metric == metric]
        if not metric_facts:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_unit=unit,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.UNSUPPORTED,
                    reason=f"Không tìm thấy fact nào cho chỉ tiêu '{metric}'.",
                )
            )
            continue

        period_facts = (
            [f for f in metric_facts if f.period == period] if period else metric_facts
        )
        if not period_facts:
            available_periods = sorted({f.period for f in metric_facts})
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_unit=unit,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.WRONG_PERIOD,
                    reason=(
                        f"Lệch kỳ báo cáo cho '{metric}': claim nêu '{period}', "
                        f"nhưng dữ liệu gốc chỉ có {available_periods}."
                    ),
                )
            )
            continue

        matched_ids = [
            f.fact_id
            for f in period_facts
            if values_match(value, unit, f.value, f.unit, tolerance_ratio=tolerance_ratio)
        ]

        if matched_ids:
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_unit=unit,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.VERIFIED,
                    matched_fact_ids=matched_ids,
                    reason="",
                )
            )
        else:
            expected = ", ".join(f"{f.value} {f.unit.value}" for f in period_facts)
            claim_results.append(
                ClaimVerificationResult(
                    claim_text=claim_text,
                    extracted_value=value,
                    extracted_unit=unit,
                    extracted_metric=metric,
                    extracted_period=period,
                    status=VerificationStatus.CONFLICT,
                    matched_fact_ids=[f.fact_id for f in period_facts],
                    reason=(
                        f"Sai lệch giá trị hoặc dấu cho '{metric}' kỳ '{period}': "
                        f"claim nêu {value} {unit.value}, gốc ghi [{expected}]."
                    ),
                )
            )

    all_verified = bool(claim_results) and all(
        r.status == VerificationStatus.VERIFIED for r in claim_results
    )
    overall_status = OverallStatus.VERIFIED if all_verified else OverallStatus.REJECTED

    return VerifiedSummaryV1(
        summary=summary,
        overall_status=overall_status,
        claim_results=claim_results,
        number_precision=tolerance_ratio,
        audit_metadata={
            "total_claims": len(claim_results),
            "verified_claims": sum(
                1 for r in claim_results if r.status == VerificationStatus.VERIFIED
            ),
            "reference_period": reference_period,
        },
    )
