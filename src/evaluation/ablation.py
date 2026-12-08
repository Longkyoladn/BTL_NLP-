"""Verifier retry evaluation, ablation comparison, and error analysis for TV4."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from src.evaluation.adjudicator import verify_frozen_test
from src.verifier import (
    FactItem,
    OverallStatus,
    SummaryDraftV1,
    VerificationStatus,
    VerifiedSummaryV1,
    verify_summary,
)


def _precision_from_verified(results: list[VerifiedSummaryV1]) -> float:
    total = sum(len(r.claim_results) for r in results)
    if total == 0:
        return 0.0
    verified = sum(
        1
        for r in results
        for c in r.claim_results
        if c.status == VerificationStatus.VERIFIED
    )
    return round(verified / total, 4)


def _rejection_rate(results: list[VerifiedSummaryV1]) -> float:
    if not results:
        return 0.0
    rejected = sum(1 for r in results if r.overall_status == OverallStatus.REJECTED)
    return round(rejected / len(results), 4)


def evaluate_with_retry(
    reports: list[dict[str, Any]],
    reference_period: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate initial drafts and 1-step retry drafts after verifier feedback."""
    initial_results: list[VerifiedSummaryV1] = []
    final_results: list[VerifiedSummaryV1] = []
    recovered_count = 0

    for item in reports:
        facts = [
            f if isinstance(f, FactItem) else FactItem(**f)
            for f in item["evidence_facts"]
        ]
        init_draft = (
            item["initial_draft"]
            if isinstance(item["initial_draft"], SummaryDraftV1)
            else SummaryDraftV1(**item["initial_draft"])
        )
        init_res = verify_summary(init_draft, facts, reference_period=reference_period)
        initial_results.append(init_res)

        if (
            init_res.overall_status == OverallStatus.REJECTED
            and item.get("retry_draft") is not None
        ):
            retry_draft = (
                item["retry_draft"]
                if isinstance(item["retry_draft"], SummaryDraftV1)
                else SummaryDraftV1(**item["retry_draft"])
            )
            retry_res = verify_summary(retry_draft, facts, reference_period=reference_period)
            final_results.append(retry_res)
            if retry_res.overall_status == OverallStatus.VERIFIED:
                recovered_count += 1
        else:
            final_results.append(init_res)

    return {
        "total_reports": len(reports),
        "initial_precision": _precision_from_verified(initial_results),
        "final_precision": _precision_from_verified(final_results),
        "initial_rejection_rate": _rejection_rate(initial_results),
        "final_rejection_rate": _rejection_rate(final_results),
        "recovered_count": recovered_count,
        "final_results": final_results,
    }


def run_ablation_comparison(
    configs: dict[str, dict[str, Any]],
    test_samples: Optional[list[dict[str, Any]]] = None,
    manifest_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Aggregate ablation metrics across system configurations after verifying frozen test."""
    if test_samples is not None and manifest_path is not None:
        verify_frozen_test(test_samples, manifest_path)

    rows: list[dict[str, Any]] = []
    for name, metrics in configs.items():
        rows.append(
            {
                "config": name,
                "rouge1": round(float(metrics.get("rouge1", 0.0)), 4),
                "rouge2": round(float(metrics.get("rouge2", 0.0)), 4),
                "rougeL": round(float(metrics.get("rougeL", 0.0)), 4),
                "bertscore_f1": round(float(metrics.get("bertscore_f1", 0.0)), 4),
                "format_compliance_pct": round(float(metrics.get("format_compliance_rate", 0.0)) * 100, 2),
                "number_precision_pct": round(float(metrics.get("number_precision", 0.0)) * 100, 2),
                "unsupported_rate_pct": round(float(metrics.get("unsupported_claim_rate", 0.0)) * 100, 2),
                "rejection_rate_pct": round(float(metrics.get("rejection_rate", 0.0)) * 100, 2),
            }
        )
    return rows


def analyze_error_breakdown(
    verified_results: list[VerifiedSummaryV1],
    top_k: int = 5,
) -> dict[str, Any]:
    """Group non-verified claims by status and summary section, with top examples."""
    by_status: Counter[str] = Counter()
    by_section: Counter[str] = Counter()
    examples: list[dict[str, str]] = []

    for res in verified_results:
        summary = res.summary
        section_texts = {
            "business_results": summary.business_results,
            "financial_position_and_cash_flow": summary.financial_position_and_cash_flow,
            "main_drivers": summary.main_drivers,
            "risks_and_watch_items": summary.risks_and_watch_items,
        }
        for claim in res.claim_results:
            if claim.status == VerificationStatus.VERIFIED:
                continue
            by_status[claim.status.value] += 1

            matched_sec = "unknown"
            for sec_name, sec_text in section_texts.items():
                if claim.claim_text in sec_text:
                    matched_sec = sec_name
                    break
            by_section[matched_sec] += 1

            if len(examples) < top_k:
                examples.append(
                    {
                        "section": matched_sec,
                        "status": claim.status.value,
                        "claim_text": claim.claim_text,
                        "reason": claim.reason,
                    }
                )

    return {
        "total_errors": sum(by_status.values()),
        "by_status": dict(by_status),
        "by_section": dict(by_section),
        "top_examples": examples,
    }


def format_ablation_markdown(
    ablation_rows: list[dict[str, Any]],
    error_breakdown: dict[str, Any],
) -> str:
    """Format ablation comparison and error breakdown as clean Markdown tables."""
    lines = [
        "# Báo cáo Ablation & Phân tích Lỗi (TV4)",
        "",
        "## 1. Bảng so sánh cấu hình Ablation",
        "",
        "| Cấu hình | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | Format (%) | Number Prec (%) | Unsupported (%) | Rejection (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ablation_rows:
        lines.append(
            f"| {r['config']} | {r['rouge1']} | {r['rouge2']} | {r['rougeL']} | "
            f"{r['bertscore_f1']} | {r['format_compliance_pct']} | {r['number_precision_pct']} | "
            f"{r['unsupported_rate_pct']} | {r['rejection_rate_pct']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Phân bổ lỗi theo loại (`status`)",
            "",
            "| Loại lỗi | Số lượng |",
            "|---|---|",
        ]
    )
    for status, count in error_breakdown.get("by_status", {}).items():
        lines.append(f"| {status} | {count} |")

    lines.extend(
        [
            "",
            "## 3. Phân bổ lỗi theo mục tóm tắt",
            "",
            "| Mục | Số lượng |",
            "|---|---|",
        ]
    )
    for sec, count in error_breakdown.get("by_section", {}).items():
        lines.append(f"| {sec} | {count} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4 Ablation & Error Analysis CLI")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    rows = run_ablation_comparison(cfg.get("configs", {}))
    md = format_ablation_markdown(rows, cfg.get("error_breakdown", {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
