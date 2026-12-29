"""Unit and regression tests for TV4 Diagnostic Probes (P1-P4) and TV4 v2 runner."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from schemas.contracts import (
    DiagnosticProbeReportV1,
    ErrorAttributionCategory,
    ErrorAttributionItemV1,
    EvidenceBundleV1Contract,
    EvidenceSentenceV1,
)
from scripts.tv4.run_tv4_experiments import filter_verified_silver, freeze_gold_test_v2
from src.evaluation import (
    attribute_verification_errors,
    build_diagnostic_probe_report,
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


def _make_summary(
    biz: str,
    fin: str = "Tổng tài sản 5000 tỷ đồng.",
    drv: str = "chưa có giải trình trong tài liệu nguồn.",
    rsk: str = "CFO âm 45 tỷ đồng.",
) -> SummaryDraftV1:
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
            {
                "fact_id": "f1",
                "metric": "revenue",
                "value": "1000",
                "unit": "billion_VND",
                "period": "2025-Q4",
            },
            {
                "fact_id": "f2",
                "metric": "cfo",
                "value": "-45",
                "unit": "billion_VND",
                "period": "2025-Q4",
            },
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
    assert res["gold_fact_recall_at_budget"] == 1.0
    assert res["sentence_recall_1024"] == 1.0
    assert res["sentence_f1_1024"] == 1.0
    assert res["section_coverage_rate"] == 1.0


@pytest.mark.parametrize(
    "gold_labels",
    [
        {},
        {"gold_extractive_ids": []},
        {"gold_extractive_ids": "s1"},
        {"gold_extractive_ids": ["p1-t1-r1-c1"]},
        {"gold_extractive_ids": ["unlisted"]},
        {"gold_extractive_ids": ["s1", "s2", "s3", "unlisted"]},
    ],
)
def test_probe1_rejects_missing_or_invalid_sentence_labels(gold_labels: dict) -> None:
    bundle = _make_bundle()
    source = {"document_id": "doc_1", "sentences": [{"sentence_id": f"s{i}"} for i in range(1, 4)]}
    with pytest.raises(ValueError, match="gold_extractive_ids"):
        evaluate_information_bottleneck(
            [bundle], [{"document_id": "doc_1", **gold_labels}], source_records={"doc_1": source}
        )


def test_probe1_validates_document_ids_inside_source_mapping_and_bundle() -> None:
    bundle = _make_bundle()
    gold = {"document_id": "doc_1", "gold_extractive_ids": ["s1", "s2", "s3"]}
    source = {"document_id": "other", "sentences": [{"sentence_id": f"s{i}"} for i in range(1, 4)]}
    with pytest.raises(ValueError, match="Document ID mismatch"):
        evaluate_information_bottleneck([bundle], [gold], source_records={"doc_1": source})

    bundle.sentences[0].document_id = "other"
    with pytest.raises(ValueError, match="Document ID mismatch"):
        evaluate_information_bottleneck([bundle], [gold])


def test_probe1_rejects_metric_keyword_without_number_and_handles_decimal_and_tv1_fields() -> None:
    # Text mentions "cfo" without any number -> must NOT count as fact recall!
    bundle_no_num = EvidenceBundleV1Contract(
        document_id="doc_x",
        status="OK",
        method="bilstm",
        tokens_used=20,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_x",
                sentence_id="s1",
                page=1,
                text="Chỉ tiêu cfo chưa được công bố trong kỳ.",
                salience_score=0.9,
                source_order=0,
            )
        ],
        facts=[],
    )
    res_miss = evaluate_information_bottleneck(
        [bundle_no_num],
        [
            {
                "gold_extractive_ids": ["s1"],
                "facts": [{"metric": "cfo", "value": "999", "unit": "billion_VND"}],
            }
        ],
    )
    assert res_miss["gold_fact_recall_1024"] == 0.0

    # Canonical Decimal "1.250" (1.25 billion, NOT 1250!) with TV1 normalized_value/normalized_unit
    bundle_tv1 = EvidenceBundleV1Contract(
        document_id="doc_tv1",
        status="OK",
        method="bilstm",
        tokens_used=30,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_tv1",
                sentence_id="s1",
                page=1,
                text="Số liệu doanh thu.",
                salience_score=0.9,
                source_order=0,
                section="KQKD",
            ),
            EvidenceSentenceV1(
                document_id="doc_tv1",
                sentence_id="s2",
                page=2,
                text="Bảng cân đối.",
                salience_score=0.8,
                source_order=1,
                section="CĐKT",
            ),
            EvidenceSentenceV1(
                document_id="doc_tv1",
                sentence_id="s3",
                page=3,
                text="Giải trình nguyên nhân và rủi ro tồn kho.",
                salience_score=0.7,
                source_order=2,
                section="Thuyết minh",
            ),
        ],
        facts=[
            {
                "fact_id": "f1",
                "metric": "revenue",
                "normalized_value": "1250000000",
                "normalized_unit": "VND",
                "period": "2024-FY",
            }
        ],
    )
    res_tv1 = evaluate_information_bottleneck(
        [bundle_tv1],
        [
            {
                "gold_extractive_ids": ["s1", "s2", "s3"],
                "facts": [
                    {
                        "metric": "revenue",
                        "value": "1.250",
                        "unit": "billion_VND",
                        "period": "2024",
                    }
                ],
            }
        ],
    )
    assert res_tv1["gold_fact_recall_1024"] == 1.0
    assert res_tv1["section_coverage_rate"] == 1.0


def test_probe2_error_attribution_types_a_b_c_and_contract() -> None:
    # Bundle has revenue (1000 billion_VND) AND bare sentence with "888" missing unit/fact
    bundle = _make_bundle("doc_1")
    bundle.sentences.append(
        EvidenceSentenceV1(
            document_id="doc_1",
            sentence_id="s4",
            page=4,
            text="Khoản mục chi phí quản lý ghi nhận 888.",
            salience_score=0.5,
            source_order=3,
        )
    )
    vs = VerifiedSummaryV1(
        summary=_make_summary("Doanh thu thuần 1200 tỷ đồng."),
        overall_status=OverallStatus.REJECTED,
        claim_results=[
            # Type A: inventory completely missing from bundle
            ClaimVerificationResult(
                claim_text="Hàng tồn kho 999 tỷ đồng.",
                extracted_value=Decimal("999"),
                extracted_unit=UnitType.BILLION_VND,
                extracted_metric="inventory",
                status=VerificationStatus.UNSUPPORTED,
                reason="Missing fact",
            ),
            # Type B: revenue present in bundle with full unit/period, distorted by generator
            ClaimVerificationResult(
                claim_text="Doanh thu thuần 1200 tỷ đồng.",
                extracted_value=Decimal("1200"),
                extracted_unit=UnitType.BILLION_VND,
                extracted_metric="revenue",
                status=VerificationStatus.CONFLICT,
                reason="Conflict",
            ),
            # Type C: ambiguous unit AND bundle lacks unit for that number (888)
            ClaimVerificationResult(
                claim_text="Chi phí quản lý 888.",
                extracted_value=Decimal("888"),
                extracted_metric="operating_expense",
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
    # Every attributed claim must validate against V2 ErrorAttributionItemV1 contract
    items = [ErrorAttributionItemV1.model_validate(c) for c in res["attributed_claims"]]
    assert [i.category for i in items] == [
        ErrorAttributionCategory.EXTRACTION_MISS,
        ErrorAttributionCategory.GENERATION_DISTORTION,
        ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE,
    ]


def test_probe2_ambiguous_unit_blames_generator_when_bundle_has_unit() -> None:
    bundle = _make_bundle("doc_1")
    vs = VerifiedSummaryV1(
        summary=_make_summary("Doanh thu thuần 1000."),
        overall_status=OverallStatus.REJECTED,
        claim_results=[
            ClaimVerificationResult(
                claim_text="Doanh thu thuần 1000.",
                extracted_value=Decimal("1000"),
                extracted_metric="revenue",
                status=VerificationStatus.AMBIGUOUS_UNIT,
                reason="Generator omitted unit despite unit present in bundle",
            )
        ],
    )
    res = attribute_verification_errors([vs], [bundle])
    assert res["generation_distortion_count"] == 1
    assert res["context_unit_severance_count"] == 0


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

    curve = summarize_noise_sensitivity(
        {0.0: {"number_precision": 0.95, "unsupported_claim_rate": 0.02}}
    )
    assert curve[0]["noise_ratio"] == 0.0


def test_probe4_perturbation_and_faithfulness_including_vn_format_and_sign_checks() -> None:
    bundles = [_make_bundle("doc_1")]
    perturbed, specs = build_perturbed_bundles(bundles)
    # revenue: 1000 -> 2000; cfo: -45 -> 45
    assert perturbed[0].facts[0]["value"] == "2000"
    assert perturbed[0].facts[1]["value"] == "45"
    assert "2000" in perturbed[0].sentences[0].text
    assert "45" in perturbed[0].sentences[1].text and "-45" not in perturbed[0].sentences[1].text

    # Faithful summary using Vietnamese thousand separator "2.000" and positive "45"
    faithful_vn = _make_summary(
        biz="Doanh thu thuần đạt 2.000 tỷ đồng.",
        rsk="Lưu chuyển tiền thuần từ hoạt động kinh doanh đạt 45 tỷ đồng.",
    )
    res_pass = evaluate_perturbation_faithfulness([faithful_vn], specs, threshold=0.85)
    assert res_pass["evidence_faithfulness_rate"] == 1.0
    assert res_pass["passed_threshold"] is True

    # Unfaithful summary that failed to flip negative sign ("âm 45" instead of "+45")
    unfaithful_sign = _make_summary(
        biz="Doanh thu thuần đạt 2.000 tỷ đồng.",
        rsk="Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng.",
    )
    res_sign_fail = evaluate_perturbation_faithfulness([unfaithful_sign], specs, threshold=0.85)
    assert res_sign_fail["evidence_faithfulness_rate"] == 0.0
    assert res_sign_fail["passed_threshold"] is False


def test_probe4_faithfulness_converts_currency_units_vnd_to_billion() -> None:
    bundle = EvidenceBundleV1Contract(
        document_id="doc_vnd",
        status="OK",
        method="bilstm",
        tokens_used=40,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_vnd",
                sentence_id="s1",
                page=1,
                text="Doanh thu thuần đạt 2.117,49 tỷ đồng.",
                salience_score=0.9,
                source_order=0,
            ),
            EvidenceSentenceV1(
                document_id="doc_vnd",
                sentence_id="s2",
                page=2,
                text="Dòng tiền kinh doanh đạt -461,21 tỷ đồng.",
                salience_score=0.8,
                source_order=1,
            ),
        ],
        facts=[
            {
                "fact_id": "f1",
                "metric": "revenue",
                "value": "2117494600817",
                "unit": "VND",
                "period": "2021-FY",
            },
            {
                "fact_id": "f2",
                "metric": "cfo",
                "value": "-461205911648",
                "unit": "VND",
                "period": "2021-FY",
            },
        ],
    )
    _, specs = build_perturbed_bundles([bundle])
    # revenue doubled -> 4234.99 tỷ đồng; cfo sign-flipped -> 461.21 tỷ đồng
    faithful_billion = _make_summary(
        biz="Doanh thu thuần đạt 4.234,99 tỷ đồng.",
        rsk="Dòng tiền kinh doanh đạt 461,21 tỷ đồng.",
    )
    res_pass = evaluate_perturbation_faithfulness([faithful_billion], specs, threshold=0.85)
    assert res_pass["evidence_faithfulness_rate"] == 1.0
    assert res_pass["passed_threshold"] is True

    # Wrong unit magnitude (triệu đồng instead of tỷ đồng) must fail
    wrong_unit = _make_summary(
        biz="Doanh thu thuần đạt 4.234,99 triệu đồng.",
        rsk="Dòng tiền kinh doanh đạt 461,21 tỷ đồng.",
    )
    res_unit_fail = evaluate_perturbation_faithfulness([wrong_unit], specs, threshold=0.85)
    assert res_unit_fail["evidence_faithfulness_rate"] == 0.0
    assert res_unit_fail["passed_threshold"] is False


def test_probe4_preserves_canonical_decimal_and_sentence_number_boundaries() -> None:
    bundle = EvidenceBundleV1Contract(
        document_id="doc_dec",
        status="OK",
        method="bilstm",
        tokens_used=30,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_dec",
                sentence_id="s1",
                page=1,
                text="Năm 2045 dự kiến khác; doanh thu thuần đạt 1.000 tỷ đồng và CFO âm 45 tỷ đồng.",
                salience_score=0.9,
                source_order=0,
            ),
        ],
        facts=[
            {
                "fact_id": "f1",
                "metric": "revenue",
                "value": "1.250",
                "unit": "billion_VND",
                "period": "2024-FY",
            },
            {
                "fact_id": "f2",
                "metric": "cfo",
                "value": "-45",
                "unit": "billion_VND",
                "period": "2024-FY",
            },
        ],
    )
    perturbed, specs = build_perturbed_bundles([bundle])
    # "1.250" doubled MUST be "2.500", NOT "2500"!
    assert perturbed[0].facts[0]["value"] == "2.500"
    assert perturbed[0].facts[1]["value"] == "45"
    # "2045" must NOT be corrupted when flipping "-45" -> "45"
    assert "2045" in perturbed[0].sentences[0].text
    assert "âm 45" not in perturbed[0].sentences[0].text

    # Also test Vietnamese thousand-grouped "1.000" gets updated to "2.000"
    bundle_grouped = EvidenceBundleV1Contract(
        document_id="doc_grp",
        status="OK",
        method="bilstm",
        tokens_used=20,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_grp",
                sentence_id="s1",
                page=1,
                text="Doanh thu thuần đạt 1.000 tỷ đồng.",
                salience_score=0.9,
                source_order=0,
            )
        ],
        facts=[
            {
                "fact_id": "f1",
                "metric": "revenue",
                "value": "1000",
                "unit": "billion_VND",
                "period": "2024-FY",
            }
        ],
    )
    pert_grp, _ = build_perturbed_bundles([bundle_grouped])
    assert "2.000" in pert_grp[0].sentences[0].text


def test_build_diagnostic_probe_report_validates_v2_contract() -> None:
    bundle = _make_bundle("doc_1")
    p1 = evaluate_information_bottleneck(
        [bundle],
        [
            {
                "gold_extractive_ids": ["s1", "s2", "s3"],
                "facts": [{"metric": "revenue", "value": "1000", "unit": "billion_VND"}],
            }
        ],
    )
    p2 = attribute_verification_errors([], [])
    report = build_diagnostic_probe_report(
        system_name="M3b",
        total_documents=1,
        probe1=p1,
        probe2=p2,
        noise_results={0.0: {"number_precision": 0.96}, 0.25: {"number_precision": 0.9}},
        probe4={"evidence_faithfulness_rate": 0.92},
    )
    assert isinstance(report, DiagnosticProbeReportV1)
    assert report.gold_fact_recall_at_budget == 1.0
    assert report.noise_precision_curve == {"0%": 0.96, "25%": 0.9}
    assert report.perturbation_faithfulness_rate == 0.92


def test_tv4_v2_runner_silver_filter_and_min_gold_freeze_guard(tmp_path: Path) -> None:
    # Silver filter accepts verified candidate and rejects bad numbers
    good = _make_summary(
        "Doanh thu thuần đạt 1.000 tỷ đồng.",
        fin="Tổng tài sản 5.000 tỷ đồng.",
        rsk="Không có rủi ro nổi bật.",
    )
    bad = _make_summary(
        "Doanh thu thuần đạt 9.999 tỷ đồng.",
        fin="Tổng tài sản 5.000 tỷ đồng.",
        rsk="Không có rủi ro nổi bật.",
    )
    facts = [
        {
            "fact_id": "f1",
            "metric": "revenue",
            "value": "1000",
            "unit": "billion_VND",
            "period": "2025-Q4",
            "report_type": "consolidated",
        },
        {
            "fact_id": "f2",
            "metric": "total_assets",
            "value": "5000",
            "unit": "billion_VND",
            "period": "2025-Q4",
            "report_type": "consolidated",
        },
    ]
    res = filter_verified_silver(
        [
            {
                "document_id": "ok_1",
                "period": "2025-Q4",
                "facts": facts,
                "gold_summary": good.model_dump(),
            },
            {
                "document_id": "bad_1",
                "period": "2025-Q4",
                "facts": facts,
                "gold_summary": bad.model_dump(),
            },
        ]
    )
    assert res["accepted_count"] == 1
    assert res["rejected_count"] == 1
    assert res["audit_sample_ids"] == ["ok_1"]

    # Freeze guard refuses under-sized Gold Test manifests (< 30 samples)
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "only_one.json").write_text(
        '{"document_id": "d1", "company_id": "VNM"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="minimum required: 30"):
        freeze_gold_test_v2(test_dir, tmp_path / "frozen.json", min_samples=30)


def test_probe1_filters_mixed_cell_ids_checks_doc_alignment_and_decomposes_fact_recall() -> None:
    bundle = EvidenceBundleV1Contract(
        document_id="doc_mix",
        status="OK",
        method="bilstm",
        tokens_used=60,
        sentences=[
            EvidenceSentenceV1(
                document_id="doc_mix",
                sentence_id="p1-s1",
                page=1,
                text="Doanh thu thuần đạt 1.000 tỷ đồng.",
                salience_score=0.95,
                source_order=0,
                section="KQKD",
            ),
            EvidenceSentenceV1(
                document_id="doc_mix",
                sentence_id="p2-s1",
                page=2,
                text="Bảng cân đối kế toán ổn định.",
                salience_score=0.90,
                source_order=1,
                section="CĐKT",
            ),
            EvidenceSentenceV1(
                document_id="doc_mix",
                sentence_id="p3-s1",
                page=3,
                text="Báo cáo lưu chuyển tiền tệ.",
                salience_score=0.85,
                source_order=2,
                section="LCTT",
            ),
            EvidenceSentenceV1(
                document_id="doc_mix",
                sentence_id="p4-s1",
                page=4,
                text="Thuyết minh chung của doanh nghiệp.",
                salience_score=0.80,
                source_order=3,
                section="Thuyết minh",
            ),
        ],
        facts=[
            {
                "fact_id": "f_cfo",
                "metric": "cfo",
                "value": "250",
                "unit": "billion_VND",
                "period": "2024-FY",
            }
        ],
    )
    gold_mixed = [
        {
            "document_id": "doc_mix",
            "gold_extractive_ids": [
                "p1-s1",
                "p2-s1",
                "p3-s1",
                "p4-s1",
                "p1-t1-r1-c1",
                "p2-t1-r5-c2",
                "custom_cell_99",
            ],
            "facts": [
                {"metric": "revenue", "value": "1000", "unit": "billion_VND", "period": "2024-FY"},
                {"metric": "cfo", "value": "250", "unit": "billion_VND", "period": "2024-FY"},
            ],
        }
    ]
    source_docs = [
        {
            "document_id": "doc_mix",
            "sentences": [
                {"sentence_id": "p1-s1"},
                {"sentence_id": "p2-s1"},
                {"sentence_id": "p3-s1"},
                {"sentence_id": "p4-s1"},
            ],
            "tables": [{"table_id": "t1", "cells": [{"cell_id": "custom_cell_99"}]}],
        }
    ]
    res = evaluate_information_bottleneck([bundle], gold_mixed, source_records=source_docs)
    assert res["sentence_precision_1024"] == 1.0
    assert res["sentence_recall_1024"] == 1.0
    assert res["sentence_f1_1024"] == 1.0
    # Revenue is only in sentences (0.5), CFO is only in canonical facts (0.5), combined = 1.0
    assert res["fact_recall_sentences_only"] == 0.5
    assert res["fact_recall_facts_only"] == 0.5
    assert res["gold_fact_recall_1024"] == 1.0
    # All 4 TV1 BCTC sections covered (1.0), whereas TV4 drivers/risks keywords are absent (0.0)
    assert res["tv1_section_coverage_rate"] == 1.0
    assert res["tv4_section_coverage_rate"] == 0.0
    assert res["section_coverage_rate"] == 0.0

    # Document-ID alignment and length mismatch must fail closed
    with pytest.raises(ValueError, match="Document ID mismatch"):
        evaluate_information_bottleneck([bundle], [{**gold_mixed[0], "document_id": "other_doc"}])
    with pytest.raises(ValueError, match="must match"):
        evaluate_information_bottleneck([bundle], [])
