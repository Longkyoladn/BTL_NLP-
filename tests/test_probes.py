"""Unit tests for TV4 Diagnostic Probes (P1-P4) in src/evaluation/probes.py."""

from decimal import Decimal

from schemas.contracts import EvidenceBundleV1Contract, EvidenceSentenceV1
from src.evaluation import (
    attribute_verification_errors,
    build_noisy_bundles,
    build_perturbed_bundles,
    evaluate_information_bottleneck,
    evaluate_perturbation_faithfulness,
    summarize_noise_sensitivity,
)
from src.verifier import (
    ClaimVerificationResult,
    OverallStatus,
    SummaryDraftV1,
    UnitType,
    VerificationStatus,
    VerifiedSummaryV1,
)


def _pad(text: str, target: int) -> str:
    words = text.split()
    if len(words) >= target:
        return text
    return text + " " + " ".join(["từ"] * (target - len(words)))


def _make_summary(biz: str, fin: str = "Tổng tài sản 5000 tỷ đồng.", drv: str = "chưa có giải trình trong tài liệu nguồn.", rsk: str = "CFO âm 45 tỷ đồng.") -> SummaryDraftV1:
    return SummaryDraftV1(
        business_results=_pad(biz, 70),
        financial_position_and_cash_flow=_pad(fin, 65),
        main_drivers=_pad(drv, 60),
        risks_and_watch_items=_pad(rsk, 65),
    )


def _make_bundle(doc_id: str = "doc_1") -> EvidenceBundleV1Contract:
    return EvidenceBundleV1Contract(
        document_id=doc_id,
        status="OK",
        method="bilstm_attention",
        tokens_used=50,
        sentences=[
            EvidenceSentenceV1(
                document_id=doc_id,
                sentence_id="s1",
                page=1,
                text="Doanh thu thuần đạt 1000 tỷ đồng trong kỳ.",
                salience_score=0.9,
                source_order=0,
            ),
            EvidenceSentenceV1(
                document_id=doc_id,
                sentence_id="s2",
                page=2,
                text="Tổng tài sản và lưu chuyển tiền thuần đạt -45 tỷ đồng.",
                salience_score=0.8,
                source_order=1,
            ),
            EvidenceSentenceV1(
                document_id=doc_id,
                sentence_id="s3",
                page=3,
                text="Nguyên nhân biến động do sản lượng tăng; rủi ro hàng tồn kho.",
                salience_score=0.7,
                source_order=2,
            ),
        ],
        facts=[
            {"fact_id": "f1", "metric": "revenue", "value": "1000", "unit": "billion_VND", "period": "2025-Q4"},
            {"fact_id": "f2", "metric": "cfo", "value": "-45", "unit": "billion_VND", "period": "2025-Q4"},
        ],
    )


def test_probe1_information_bottleneck() -> None:
    bundle_full = _make_bundle("doc_1")
    gold = [
        {
            "gold_extractive_ids": ["s1", "s2", "s3"],
            "facts": [
                {"metric": "revenue", "value": "1000", "unit": "billion_VND"},
                {"metric": "cfo", "value": "-45", "unit": "billion_VND"},
            ],
        }
    ]
    res = evaluate_information_bottleneck([bundle_full], gold)
    assert res["gold_fact_recall_1024"] == 1.0
    assert res["sentence_recall_1024"] == 1.0
    assert res["sentence_f1_1024"] == 1.0
    assert res["section_coverage_rate"] == 1.0


def test_probe2_error_attribution_types_a_b_c() -> None:
    bundle = _make_bundle("doc_1")
    # Type A: inventory not in bundle
    # Type B: revenue in bundle (1000) but distorted (1200)
    # Type C: ambiguous_unit
    vs = VerifiedSummaryV1(
        summary=_make_summary("Doanh thu thuần 1200 tỷ đồng."),
        overall_status=OverallStatus.REJECTED,
        claim_results=[
            ClaimVerificationResult(
                claim_text="Hàng tồn kho 999 tỷ đồng.",
                extracted_value=Decimal("999"),
                extracted_unit=UnitType.BILLION_VND,
                extracted_metric="inventory",
                status=VerificationStatus.UNSUPPORTED,
                reason="Missing fact",
            ),
            ClaimVerificationResult(
                claim_text="Doanh thu thuần 1200 tỷ đồng.",
                extracted_value=Decimal("1200"),
                extracted_unit=UnitType.BILLION_VND,
                extracted_metric="revenue",
                status=VerificationStatus.CONFLICT,
                reason="Conflict",
            ),
            ClaimVerificationResult(
                claim_text="Doanh thu thuần 1000.",
                extracted_value=Decimal("1000"),
                extracted_metric="revenue",
                status=VerificationStatus.AMBIGUOUS_UNIT,
                reason="Missing unit",
            ),
        ],
    )
    res = attribute_verification_errors([vs], [bundle])
    assert res["total_error_claims"] == 3
    assert res["extraction_miss_count"] == 1
    assert res["generation_distortion_count"] == 1
    assert res["context_unit_severance_count"] == 1
    total_pct = (
        res["extraction_miss_pct"]
        + res["generation_distortion_pct"]
        + res["context_unit_severance_pct"]
    )
    assert round(total_pct, 1) == 100.0


def test_probe3_noisy_bundles_reproducibility_and_budget() -> None:
    oracle = [_make_bundle("doc_1")]
    noise_pool = [
        [
            "Thuyết minh phụ năm 2022 ghi nhận chi phí khác 12 tỷ đồng.",
            "Khoản mục ngoài bảng cân đối năm 2021 là 5 tỷ đồng.",
            "Ghi chú phụ lục số 8 nêu tỷ giá 24.500 đồng.",
            "Thông tin tham khảo thêm 100 tỷ đồng.",
        ]
    ]
    b1 = build_noisy_bundles(oracle, noise_pool, noise_ratio=0.5, seed=42, max_tokens=1024)
    b2 = build_noisy_bundles(oracle, noise_pool, noise_ratio=0.5, seed=42, max_tokens=1024)
    assert [s.text for s in b1[0].sentences] == [s.text for s in b2[0].sentences]
    assert len(b1[0].sentences) > len(oracle[0].sentences)
    assert b1[0].tokens_used <= 1024

    curve = summarize_noise_sensitivity({0.0: {"number_precision": 0.95, "unsupported_claim_rate": 0.02}})
    assert curve[0]["noise_ratio"] == 0.0


def test_probe4_perturbation_and_faithfulness() -> None:
    bundles = [_make_bundle("doc_1")]
    perturbed, specs = build_perturbed_bundles(bundles)
    # revenue: 1000 -> 2000; cfo: -45 -> 45
    assert perturbed[0].facts[0]["value"] == "2000"
    assert perturbed[0].facts[1]["value"] == "45"

    faithful_summary = _make_summary(
        biz="Doanh thu thuần đạt 2000 tỷ đồng.",
        rsk="Lưu chuyển tiền thuần từ hoạt động kinh doanh đạt 45 tỷ đồng.",
    )
    res_pass = evaluate_perturbation_faithfulness([faithful_summary], specs, threshold=0.85)
    assert res_pass["evidence_faithfulness_rate"] == 1.0
    assert res_pass["passed_threshold"] is True

    unfaithful_summary = _make_summary(
        biz="Doanh thu thuần đạt 1000 tỷ đồng.",
        rsk="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
    )
    res_fail = evaluate_perturbation_faithfulness([unfaithful_summary], specs, threshold=0.85)
    assert res_fail["evidence_faithfulness_rate"] == 0.0
    assert res_fail["passed_threshold"] is False
