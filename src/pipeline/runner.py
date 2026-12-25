"""End-to-end pipeline runner (DocumentRecordV1 -> Extractor -> Generator -> Verifier).

Provides:
- Real integration with TV2 extractor baselines/model and TV4 numerical verifier.
- A deterministic mock generator and an opt-in TV3 BARTpho adapter.
- Automatic 1-retry safety gate with verifier feedback (§4.2).
- Deterministic `run_id` and audit metadata (§4.3, §9.2).
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from schemas.contracts import (
    SCHEMA_VERSION,
    DocumentRecordV1Contract,
    EvidenceBundleV1Contract,
    RunAuditMetadataV1,
    SummaryDraftV1Contract,
    adapt_tv1_fact_to_v1,
    compute_run_id,
    to_verifier_fact_dict,
)


@dataclass(frozen=True)
class PipelineConfig:
    extractor_method: str = "lead-k"
    extractor_checkpoint: Optional[str] = None
    extractor_device: str = "cpu"
    extractor_tokenizer: Optional[str] = None
    section_bonus: Optional[float] = None
    fact_policy: Literal["raw", "canonical_fact_sheet"] = "raw"
    top_k: int = 8
    token_budget: int = 300
    max_retries: int = 1
    seed: int = 42
    tolerance_ratio: str = "0.01"
    reference_period: Optional[str] = None
    model_version: str = "extractor:lead-k+generator:mock-v1+verifier:v1"
    generator_backend: Literal["mock", "bartpho"] = "mock"
    generator_config: Optional[str] = None


@dataclass
class PipelineResult:
    document_id: str
    overall_status: str
    retries_used: int
    evidence_bundle: dict[str, Any]
    verified_summary: dict[str, Any]
    audit: dict[str, Any]
    markdown_summary: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "document_id": self.document_id,
            "overall_status": self.overall_status,
            "retries_used": self.retries_used,
            "evidence_bundle": self.evidence_bundle,
            "verified_summary": self.verified_summary,
            "audit": self.audit,
            "warnings": self.warnings,
        }


GeneratorFn = Callable[[dict[str, Any], Optional[list[dict[str, Any]]]], dict[str, Any]]


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _pad_to_word_range(sections: dict[str, str], min_words: int = 260) -> dict[str, str]:
    """Pad mock narrative prose without introducing extra numbers so length hits 250-400 words."""
    filler = (
        "Nội dung được tổng hợp trực tiếp từ bằng chứng đã trích xuất trong báo cáo tài chính "
        "của doanh nghiệp theo đúng quy tắc kiểm soát số liệu và cấu trúc bốn mục bắt buộc. "
        "Tất cả nhận định định tính đều bám sát ngữ cảnh báo cáo gốc và không đưa ra khuyến nghị "
        "đầu tư hay suy diễn số liệu ngoài tài liệu nguồn."
    )
    result = dict(sections)
    while sum(len(result[k].split()) for k in result) < min_words:
        result["risks_and_watch_items"] = f"{result['risks_and_watch_items']} {filler}".strip()
    return result


def default_mock_generator(
    evidence_bundle: dict[str, Any],
    verifier_feedback: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Deterministic fallback generator (TV3 placeholder per §6.1).

    Uses verified-format wording grounded strictly in `evidence_bundle['facts']`.
    """
    facts = evidence_bundle.get("facts") or []
    period = evidence_bundle.get("period_end") or "kỳ báo cáo"

    revenue_fact = next(
        (f for f in facts if str(f.get("metric", "")).lower() in {"revenue", "doanh thu thuần"}),
        None,
    )
    if revenue_fact:
        val = revenue_fact.get("value", revenue_fact.get("normalized_value"))
        unit = revenue_fact.get("unit", revenue_fact.get("normalized_unit")) or "VND"
        fact_period = revenue_fact.get("period") or period
        unit_label = {
            "VND": "đồng",
            "thousand_VND": "nghìn đồng",
            "million_VND": "triệu đồng",
            "billion_VND": "tỷ đồng",
            "percent": "%",
        }.get(str(unit), "đồng")
        period_str = str(fact_period)
        if period_str.endswith("-FY"):
            period_phrase = f"năm {period_str[:-3]}"
        elif len(period_str) == 4 and period_str.isdigit():
            period_phrase = f"năm {period_str}"
        else:
            period_phrase = period_str
        biz_line = f"Doanh thu thuần {period_phrase} đạt {val} {unit_label}."
    else:
        biz_line = "Báo cáo ghi nhận hoạt động kinh doanh ổn định theo dữ liệu nguồn đã cung cấp."

    if verifier_feedback:
        # On retry, keep only strictly factual prose grounded in bundle facts.
        fin_line = "Tình hình tài chính và dòng tiền được theo dõi theo bảng cân đối kế toán gốc."
    else:
        fin_line = "Tình hình tài chính và dòng tiền được phản ánh qua bảng cân đối kế toán gốc."

    sections = _pad_to_word_range(
        {
            "business_results": (
                f"{biz_line} Các chỉ tiêu doanh thu và kết quả kinh doanh được tổng hợp từ "
                "báo cáo kết quả hoạt động kinh doanh đã đối chiếu nguồn."
            ),
            "financial_position_and_cash_flow": (
                f"{fin_line} Quy mô tài sản, cơ cấu nợ phải trả và lưu chuyển tiền thuần từ "
                "hoạt động kinh doanh cần được theo dõi song song theo từng kỳ báo cáo."
            ),
            "main_drivers": (
                "Chưa có giải trình trong tài liệu nguồn cho các biến động lợi nhuận chi tiết; "
                "cần bổ sung thuyết minh trọng yếu khi tích hợp đầy đủ bộ dữ liệu."
            ),
            "risks_and_watch_items": (
                "Điểm lưu ý tập trung vào tính đầy đủ của thuyết minh, kiểm soát phải thu, "
                "hàng tồn kho và biến động dòng tiền hoạt động kinh doanh theo báo cáo gốc."
            ),
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        **sections,
    }


def _run_extractor(document: dict[str, Any], config: PipelineConfig) -> dict[str, Any]:
    """Run TV2 extractor (lead-k, textrank, or BiLSTM-Attention checkpoint)."""
    from src.models.extractor.bartpho import BartphoCounter
    from src.models.extractor.baselines import score_baseline
    from src.models.extractor.evidence import extract_ranked
    from src.models.extractor.records import validate_document

    validated = validate_document(document)
    if config.extractor_method == "bilstm":
        if not config.extractor_checkpoint:
            raise ValueError("extractor_checkpoint is required when extractor_method='bilstm'")
        from src.models.extractor.infer import ExtractorInference, salience_scores

        infer = ExtractorInference(
            Path(config.extractor_checkpoint), device=config.extractor_device
        )
        scores = salience_scores(infer.logits(validated))
        actual_method = "bilstm"
        bonus = (
            float(infer.config.get("selection_section_bonus", 0.0))
            if config.section_bonus is None
            else config.section_bonus
        )
    else:
        actual_method, scores = score_baseline(
            config.extractor_method, validated["sentences"], neighbors=8
        )
        bonus = 0.0 if config.section_bonus is None else config.section_bonus
    counter = (
        BartphoCounter.load(config.extractor_tokenizer) if config.extractor_tokenizer else None
    )
    return extract_ranked(
        validated,
        scores,
        method=actual_method,
        top_k=config.top_k,
        token_budget=config.token_budget,
        counter=counter,
        include_page_table_facts=True,
        section_bonus=bonus,
        fact_policy=config.fact_policy,
    )


def _adapt_bundle_facts_for_verifier(
    document: dict[str, Any],
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    """Map canonical/TV1 facts into TV4 `FactItem` dicts with standardized metric aliases."""
    metric_map = {
        "doanh thu thuần": "revenue",
        "doanh thu": "revenue",
        "lợi nhuận gộp": "gross_profit",
        "lợi nhuận sau thuế": "net_profit",
        "lợi nhuận": "net_profit",
        "tổng tài sản": "total_assets",
        "nợ phải trả": "total_liabilities",
        "tổng nợ vay": "total_debt",
        "vốn chủ sở hữu": "equity",
        "hàng tồn kho": "inventory",
        "khoản phải thu": "receivables",
        "chi phí lãi vay": "interest_expense",
    }
    default_rt = document.get("report_type")
    default_period = (document.get("period_end") or "")[:4] or "unknown"
    raw_facts = bundle.get("facts") or document.get("facts") or []
    adapted: list[dict[str, Any]] = []
    for raw in raw_facts:
        raw_metric = str(raw.get("metric", "")).strip()
        std_metric = metric_map.get(raw_metric.lower(), raw_metric)
        fact_v1 = adapt_tv1_fact_to_v1(
            raw,
            default_report_type=default_rt,
            default_period=default_period,
            metric_override=std_metric,
        )
        if fact_v1 is not None:
            adapted.append(to_verifier_fact_dict(fact_v1))
    return adapted


def _run_verifier(
    draft_dict: dict[str, Any],
    fact_dicts: list[dict[str, Any]],
    config: PipelineConfig,
) -> dict[str, Any]:
    """Run TV4 numerical verifier safety gate."""
    from src.verifier import FactItem, SummaryDraftV1, verify_summary

    SummaryDraftV1Contract.model_validate(draft_dict)
    summary_obj = SummaryDraftV1(
        business_results=draft_dict["business_results"],
        financial_position_and_cash_flow=draft_dict["financial_position_and_cash_flow"],
        main_drivers=draft_dict["main_drivers"],
        risks_and_watch_items=draft_dict["risks_and_watch_items"],
        claims=draft_dict.get("claims"),
    )
    facts = [FactItem(**f) for f in fact_dicts]
    verified = verify_summary(
        summary_obj,
        facts,
        reference_period=config.reference_period,
        tolerance_ratio=Decimal(config.tolerance_ratio),
    )
    return verified.model_dump(mode="json")


def render_markdown_summary(result: PipelineResult) -> str:
    """Render a human-readable Executive Summary Markdown report."""
    summary = result.verified_summary.get("summary", {})
    claims = result.verified_summary.get("claim_results", [])
    lines = [
        f"# Executive Summary — `{result.document_id}`",
        "",
        f"- **Trạng thái kiểm chứng:** `{result.overall_status}`",
        f"- **Run ID:** `{result.audit.get('run_id')}`",
        f"- **Số lần retry:** `{result.retries_used}`",
        f"- **Số claim kiểm chứng:** `{len(claims)}`",
        "",
        "## 1. Kết quả kinh doanh",
        summary.get("business_results", ""),
        "",
        "## 2. Tình hình tài chính & Dòng tiền",
        summary.get("financial_position_and_cash_flow", ""),
        "",
        "## 3. Nguyên nhân biến động chính",
        summary.get("main_drivers", ""),
        "",
        "## 4. Điểm lưu ý / Rủi ro",
        summary.get("risks_and_watch_items", ""),
        "",
    ]
    return "\n".join(lines)


def run_pipeline(
    document: dict[str, Any],
    config: Optional[PipelineConfig] = None,
    generator: Optional[GeneratorFn] = None,
    *,
    evidence_bundle: Optional[dict[str, Any]] = None,
    initial_draft: Optional[dict[str, Any]] = None,
) -> PipelineResult:
    """Execute DocumentRecordV1 -> EvidenceBundleV1 -> SummaryDraftV1 -> VerifiedSummaryV1."""
    from src.models.generator import BartphoGenerator, GenerationError, GeneratorConfig

    cfg = config or PipelineConfig()
    gen_fn: GeneratorFn
    if generator is not None:
        gen_fn = generator
    elif cfg.generator_backend == "bartpho":
        try:
            generator_config = (
                GeneratorConfig.from_json(Path(cfg.generator_config))
                if cfg.generator_config
                else GeneratorConfig()
            )
        except (ValueError, OSError) as exc:
            raise GenerationError(str(exc)) from exc
        gen_fn = BartphoGenerator(generator_config)
    elif cfg.generator_backend == "mock":
        gen_fn = default_mock_generator
    else:
        raise ValueError(f"Unknown generator backend: {cfg.generator_backend}")
    bartpho = gen_fn if isinstance(gen_fn, BartphoGenerator) else None
    model_version = (
        f"extractor:{cfg.extractor_method}+{bartpho.model_version}+verifier:v1"
        if bartpho is not None
        else cfg.model_version
    )

    # 1. Fail-fast contract validation on input DocumentRecordV1
    doc_contract = DocumentRecordV1Contract.model_validate(document)
    warnings: list[str] = []

    # 2. Extractor stage (TV2) — reuse precomputed M3b bundle when provided for exact M3b/M4 parity
    if evidence_bundle is not None:
        validated_bundle = EvidenceBundleV1Contract.model_validate(evidence_bundle)
        if validated_bundle.document_id != doc_contract.document_id:
            raise ValueError("Provided evidence_bundle document_id does not match input document")
        bundle = copy.deepcopy(evidence_bundle)
    else:
        bundle = _run_extractor(document, cfg)
        EvidenceBundleV1Contract.model_validate(bundle)
    if bundle.get("status") == "NO_EVIDENCE":
        warnings.append("EXTRACTOR_NO_EVIDENCE")

    # 3. Generator (TV3 / mock) + Verifier (TV4) with max 1 retry (§4.2)
    fact_dicts = _adapt_bundle_facts_for_verifier(document, bundle)
    retries_used = 0
    feedback: Optional[list[dict[str, Any]]] = None
    verified_dict: dict[str, Any] = {}

    for attempt in range(cfg.max_retries + 1):
        if attempt == 0 and initial_draft is not None:
            draft_dict = copy.deepcopy(initial_draft)
        else:
            draft_dict = gen_fn(bundle, feedback)
        verified_dict = _run_verifier(draft_dict, fact_dicts, cfg)
        if verified_dict.get("overall_status") == "VERIFIED":
            break
        failed_claims = [
            c for c in verified_dict.get("claim_results", []) if c.get("status") != "verified"
        ]
        if attempt < cfg.max_retries and failed_claims:
            retries_used += 1
            feedback = failed_claims
        else:
            break

    # 4. Reproducible audit metadata (§4.3, §9.2)
    doc_checksum = hashlib.sha256(
        json.dumps(document, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    run_id, config_hash = compute_run_id(
        document_checksum=doc_checksum,
        data_version=str(document.get("data_version", "unversioned")),
        code_commit=_git_commit_short(),
        model_version=model_version,
        config={
            "extractor_method": cfg.extractor_method,
            "extractor_checkpoint": cfg.extractor_checkpoint,
            "extractor_device": cfg.extractor_device,
            "extractor_tokenizer": cfg.extractor_tokenizer,
            "section_bonus": cfg.section_bonus,
            "fact_policy": cfg.fact_policy,
            "top_k": cfg.top_k,
            "token_budget": cfg.token_budget,
            "max_retries": cfg.max_retries,
            "seed": cfg.seed,
            "tolerance_ratio": cfg.tolerance_ratio,
            "reference_period": cfg.reference_period,
            "generator_backend": "bartpho" if bartpho is not None else cfg.generator_backend,
            "generator_config": bartpho.audit_config() if bartpho is not None else None,
        },
    )
    audit = RunAuditMetadataV1(
        run_id=run_id,
        code_commit=_git_commit_short(),
        data_version=str(document.get("data_version", "unversioned")),
        model_version=model_version,
        config_hash=config_hash,
        seed=cfg.seed,
        warnings=warnings,
    ).model_dump(mode="json")
    if bartpho is not None:
        audit["generator"] = bartpho.last_run

    result = PipelineResult(
        document_id=doc_contract.document_id,
        overall_status=str(verified_dict.get("overall_status", "REJECTED")),
        retries_used=retries_used,
        evidence_bundle=bundle,
        verified_summary=verified_dict,
        audit=audit,
        markdown_summary="",
        warnings=warnings,
    )
    result.markdown_summary = render_markdown_summary(result)
    return result


def build_golden_demo_document() -> dict[str, Any]:
    """Built-in minimal golden `DocumentRecordV1` sample for CPU CI smoke runs."""
    page_text = (
        "Doanh thu thuần năm 2025 đạt 1.000 tỷ đồng, tăng so với năm trước. "
        "Lợi nhuận sau thuế năm 2025 đạt 120 tỷ đồng. "
        "Lưu chuyển tiền thuần từ hoạt động kinh doanh duy trì ổn định."
    )
    s1 = "Doanh thu thuần năm 2025 đạt 1.000 tỷ đồng, tăng so với năm trước."
    s2 = "Lợi nhuận sau thuế năm 2025 đạt 120 tỷ đồng."
    s3 = "Lưu chuyển tiền thuần từ hoạt động kinh doanh duy trì ổn định."
    i1 = page_text.index(s1)
    i2 = page_text.index(s2)
    i3 = page_text.index(s3)
    doc_id = "sha256:" + "0" * 64
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_status": "approved_v1",
        "document_id": doc_id,
        "company_id": "DEMO_VN30",
        "exchange": "HOSE",
        "index_group": "VN30",
        "sector_type": "non_financial",
        "report_type": "annual_consolidated",
        "period_end": "2025-12-31",
        "source_url": "https://example.local/demo-bctc-2025",
        "pages": [{"document_id": doc_id, "page": 1, "raw_text": page_text, "text": page_text}],
        "sentences": [
            {
                "document_id": doc_id,
                "sentence_id": "p1-s1",
                "page": 1,
                "text": s1,
                "source_order": 0,
                "source_span": [i1, i1 + len(s1)],
                "span_coordinate": "normalized_page_unicode_codepoints",
            },
            {
                "document_id": doc_id,
                "sentence_id": "p1-s2",
                "page": 1,
                "text": s2,
                "source_order": 1,
                "source_span": [i2, i2 + len(s2)],
                "span_coordinate": "normalized_page_unicode_codepoints",
            },
            {
                "document_id": doc_id,
                "sentence_id": "p1-s3",
                "page": 1,
                "text": s3,
                "source_order": 2,
                "source_span": [i3, i3 + len(s3)],
                "span_coordinate": "normalized_page_unicode_codepoints",
            },
        ],
        "tables": [
            {
                "table_id": "p1-t1",
                "document_id": doc_id,
                "page": 1,
                "cells": [
                    {"cell_id": "p1-t1-r1-c1", "page": 1, "row_index": 1, "column_index": 1},
                    {"cell_id": "p1-t1-r2-c1", "page": 1, "row_index": 2, "column_index": 1},
                ],
            }
        ],
        "facts": [
            {
                "fact_id": "f_rev_2025",
                "document_id": doc_id,
                "metric": "revenue",
                "value": "1000",
                "unit": "billion_VND",
                "period": "2025-FY",
                "report_type": "annual_consolidated",
                "page": 1,
                "evidence_ids": ["p1-t1-r1-c1"],
            },
            {
                "fact_id": "f_np_2025",
                "document_id": doc_id,
                "metric": "net_profit",
                "value": "120",
                "unit": "billion_VND",
                "period": "2025-FY",
                "report_type": "annual_consolidated",
                "page": 1,
                "evidence_ids": ["p1-t1-r2-c1"],
            },
        ],
    }


def load_document_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
