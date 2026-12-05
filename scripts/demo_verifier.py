"""End-to-end demonstration script for the TV4 Verifier safety gate & retry loop."""

import argparse
import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path when executed as `python scripts/demo_verifier.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.verifier import (  # noqa: E402
    FactItem,
    ReportType,
    SummaryDraftV1,
    UnitType,
    verify_summary,
)


def _pad(text: str, target_words: int) -> str:
    words = text.split()
    if len(words) >= target_words:
        return text
    return text + " " + " ".join(["từ"] * (target_words - len(words)))


def _build_sample_facts() -> list[FactItem]:
    return [
        FactItem(
            fact_id="f_rev_cur",
            metric="revenue",
            value="1000",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r1_c1"],
        ),
        FactItem(
            fact_id="f_rev_prev",
            metric="revenue",
            value="800",
            unit=UnitType.BILLION_VND,
            period="2024-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r1_c2"],
        ),
        FactItem(
            fact_id="f_rev_yoy",
            metric="revenue_yoy",
            value="25.0",
            unit=UnitType.PERCENT,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            formula="(f_rev_cur - f_rev_prev) / |f_rev_prev| * 100",
        ),
        FactItem(
            fact_id="f_gp_cur",
            metric="gross_profit",
            value="250",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r3_c1"],
        ),
        FactItem(
            fact_id="f_np_cur",
            metric="net_profit",
            value="120",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_is_r10_c1"],
        ),
        FactItem(
            fact_id="f_assets_cur",
            metric="total_assets",
            value="5200",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_bs_r1_c1"],
        ),
        FactItem(
            fact_id="f_liab_cur",
            metric="total_liabilities",
            value="3100",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_bs_r10_c1"],
        ),
        FactItem(
            fact_id="f_cfo_cur",
            metric="cfo",
            value="-45",
            unit=UnitType.BILLION_VND,
            period="2025-Q4",
            report_type=ReportType.CONSOLIDATED,
            evidence_ids=["tbl_cf_r5_c1"],
        ),
    ]


def _make_draft(business: str, financial: str, drivers: str, risks: str) -> SummaryDraftV1:
    return SummaryDraftV1(
        business_results=_pad(business, 70),
        financial_position_and_cash_flow=_pad(financial, 65),
        main_drivers=_pad(drivers, 60),
        risks_and_watch_items=_pad(risks, 65),
    )


def run_demo(as_json: bool = False) -> None:
    facts = _build_sample_facts()

    scenarios = [
        (
            "Kịch bản 1 — Bản nháp chuẩn (VERIFIED)",
            _make_draft(
                "Trong Quý 4/2025, doanh thu thuần đạt 1.000 tỷ đồng. Tăng trưởng doanh thu thuần đạt 25,0%. Lợi nhuận sau thuế đạt 120 tỷ đồng.",
                "Tổng tài sản đạt 5.200 tỷ đồng. Tổng nợ phải trả đạt 3.100 tỷ đồng. Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
                "chưa có giải trình trong tài liệu nguồn.",
                "Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
            ),
        ),
        (
            "Kịch bản 2 — Generator bịa/sai số & lệch kỳ (REJECTED)",
            _make_draft(
                "Trong Quý 4/2025, doanh thu thuần đạt 1.250 tỷ đồng. Trong Quý 3/2025, lợi nhuận sau thuế đạt 120 tỷ đồng.",
                "Tổng tài sản đạt 5.200 tỷ đồng. Hàng tồn kho cuối kỳ đạt 999 tỷ đồng.",
                "chưa có giải trình trong tài liệu nguồn.",
                "Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
            ),
        ),
        (
            "Kịch bản 3 — Vòng lặp Retry thành công (VERIFIED sau Retry)",
            _make_draft(
                "Trong Quý 4/2025, doanh thu thuần đạt 1.000 tỷ đồng. Lợi nhuận sau thuế đạt 120 tỷ đồng.",
                "Tổng tài sản đạt 5.200 tỷ đồng.",
                "chưa có giải trình trong tài liệu nguồn.",
                "Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
            ),
        ),
        (
            "Kịch bản 4 — Chốt chặn cuối cùng sau Retry thất bại (REJECTED vĩnh viễn)",
            _make_draft(
                "Trong Quý 4/2025, doanh thu thuần đạt 1.500 tỷ đồng.",
                "Tổng tài sản đạt 5.200 tỷ đồng.",
                "chưa có giải trình trong tài liệu nguồn.",
                "Lưu chuyển tiền thuần từ hoạt động kinh doanh đạt 45 tỷ đồng.",
            ),
        ),
    ]

    artifacts = []
    for title, draft in scenarios:
        res = verify_summary(draft, facts, reference_period="2025-Q4")
        if as_json:
            artifacts.append({"scenario": title, "result": res.model_dump(mode="json")})
        else:
            print("=" * 72)
            print(title)
            print(f"Overall Status: {res.overall_status.value} | Audit: {res.audit_metadata}")
            for c in res.claim_results:
                tag = c.status.value.upper()
                print(f"  - [{tag}] {c.claim_text}")
                if c.reason:
                    print(f"      Feedback: {c.reason}")

    if as_json:
        print(json.dumps(artifacts, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4 Verifier Safety Gate Demo")
    parser.add_argument("--json", action="store_true", help="Output VerifiedSummaryV1 JSON")
    args = parser.parse_args()
    run_demo(as_json=args.json)


if __name__ == "__main__":
    main()
