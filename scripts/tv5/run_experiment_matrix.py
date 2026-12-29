"""TV5 batch experiment runner for M0-M5 & M4 Verifier+Retry on the 30 Frozen Gold Test.

Orchestrates end-to-end execution of ``src.pipeline.run_pipeline`` across a directory of
processed ``DocumentRecordV1`` files and official adjudicated Gold Test annotations:
- Verifies SHA-256 integrity against ``reports/tv4/frozen_test_v2_manifest.json`` before scoring.
- Supports both live extraction/generation and exact M3b/M4 replay via precomputed
  ``evidence_bundle`` and ``initial_draft`` directories.
- Computes Generator (ROUGE-1/2/L, BERTScore, Format Compliance), Verifier (Number Precision,
  Unsupported Rate, Rejection Rate, Retry Recovery), Probe 1 (Fact/Sentence Recall & Section
  Coverage), and Probe 2 (Type A/B/C Error Attribution) metrics.
- Exports ``ablation_metrics.json`` directly consumable by
  ``python -m scripts.tv4.run_tv4_experiments --ablation-json ...``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from schemas.contracts import EvidenceBundleV1Contract
from src.evaluation import (
    analyze_error_breakdown,
    attribute_verification_errors,
    evaluate_generator,
    evaluate_information_bottleneck,
    format_ablation_markdown,
    run_ablation_comparison,
    verify_frozen_test,
)
from src.evaluation.metrics import REQUIRED_SECTIONS
from src.models.generator import GenerationError
from src.pipeline import PipelineConfig, run_pipeline
from src.pipeline.runner import build_golden_demo_document
from src.verifier import OverallStatus, VerificationStatus, VerifiedSummaryV1

ExtractorMethod = Literal["lead-k", "textrank", "bilstm"]
GeneratorBackend = Literal["mock", "bartpho"]
FactPolicy = Literal["raw", "canonical_fact_sheet"]


@dataclass(frozen=True)
class ExperimentRunSpec:
    """Configuration for one system row in the M0-M5 experiment matrix."""

    name: str
    extractor_method: ExtractorMethod = "lead-k"
    extractor_checkpoint: str | None = None
    extractor_device: str = "cpu"
    extractor_tokenizer: str | None = None
    section_bonus: float | None = None
    fact_policy: FactPolicy = "canonical_fact_sheet"
    top_k: int = 15
    token_budget: int = 1024
    generator_backend: GeneratorBackend = "mock"
    generator_config: str | None = None
    max_retries: int = 0
    bundles_dir: str | None = None
    initial_drafts_dir: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentRunSpec:
        return cls(
            name=str(raw["name"]),
            extractor_method=cast(ExtractorMethod, raw.get("extractor_method", "lead-k")),
            extractor_checkpoint=raw.get("extractor_checkpoint"),
            extractor_device=str(raw.get("extractor_device", "cpu")),
            extractor_tokenizer=raw.get("extractor_tokenizer"),
            section_bonus=(
                float(raw["section_bonus"]) if raw.get("section_bonus") is not None else None
            ),
            fact_policy=cast(FactPolicy, raw.get("fact_policy", "canonical_fact_sheet")),
            top_k=int(raw.get("top_k", 15)),
            token_budget=int(raw.get("token_budget", 1024)),
            generator_backend=cast(GeneratorBackend, raw.get("generator_backend", "mock")),
            generator_config=raw.get("generator_config"),
            max_retries=int(raw.get("max_retries", 0)),
            bundles_dir=raw.get("bundles_dir"),
            initial_drafts_dir=raw.get("initial_drafts_dir"),
        )


def _load_json_dir_by_doc_id(directory: Path) -> dict[str, dict[str, Any]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload.get("document_id"):
            continue
        doc_id = str(payload["document_id"])
        if doc_id in records:
            raise ValueError(f"Duplicate document_id {doc_id!r} in {directory}")
        records[doc_id] = payload
    return records


def _load_optional_map_by_doc_id(
    directory: Path | None,
) -> dict[str, dict[str, Any]]:
    if directory is None:
        return {}
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    mapping: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("document_id"):
            doc_id = str(payload["document_id"])
            mapping[doc_id] = payload
    return mapping


def load_aligned_test_dataset(
    docs_dir: Path,
    gold_dir: Path,
    frozen_manifest: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load source documents and Gold Test annotations aligned in frozen manifest order."""
    docs_by_id = _load_json_dir_by_doc_id(docs_dir)
    gold_by_id = _load_json_dir_by_doc_id(gold_dir)

    if frozen_manifest is not None:
        manifest = json.loads(frozen_manifest.read_text(encoding="utf-8"))
        expected_ids = [str(entry["document_id"]) for entry in manifest.get("samples", [])]
        missing_gold = [doc_id for doc_id in expected_ids if doc_id not in gold_by_id]
        if missing_gold:
            raise RuntimeError(
                f"FROZEN_TEST_INTEGRITY_ERROR: missing {len(missing_gold)} gold annotations "
                f"(first missing: {missing_gold[0]})."
            )
        gold_samples = [gold_by_id[doc_id] for doc_id in expected_ids]
        verify_frozen_test(gold_samples, frozen_manifest)
        ordered_ids = expected_ids
    else:
        ordered_ids = sorted(gold_by_id.keys())
        gold_samples = [gold_by_id[doc_id] for doc_id in ordered_ids]

    missing_docs = [doc_id for doc_id in ordered_ids if doc_id not in docs_by_id]
    if missing_docs:
        raise FileNotFoundError(
            f"Missing {len(missing_docs)} source DocumentRecordV1 files in {docs_dir} "
            f"(first missing: {missing_docs[0]})."
        )
    docs = [docs_by_id[doc_id] for doc_id in ordered_ids]
    return docs, gold_samples


def _gold_summary_text(gold_record: dict[str, Any]) -> str:
    summary = gold_record.get("gold_summary", {})
    if isinstance(summary, dict):
        return " ".join(
            str(summary.get(section, "")).strip() for section in REQUIRED_SECTIONS
        ).strip()
    return str(summary).strip()


def _infer_reference_period(doc: dict[str, Any], gold: dict[str, Any]) -> str | None:
    if isinstance(gold.get("period"), str) and gold["period"].strip():
        return str(gold["period"]).strip()
    period_end = str(doc.get("period_end") or "").strip()
    if len(period_end) >= 4 and period_end[:4].isdigit():
        return f"{period_end[:4]}-FY"
    return None


def _extract_draft_payload(raw_entry: dict[str, Any]) -> dict[str, Any]:
    """Accept either a bare SummaryDraftV1 dict or a wrapper with ``draft``/``summary`` key."""
    if all(sec in raw_entry for sec in REQUIRED_SECTIONS):
        return raw_entry
    for key in ("draft", "summary", "initial_draft", "summary_draft"):
        nested = raw_entry.get(key)
        if isinstance(nested, dict) and all(sec in nested for sec in REQUIRED_SECTIONS):
            return nested
    raise ValueError("Precomputed draft payload does not contain required 4 summary sections")


def evaluate_experiment_spec(
    spec: ExperimentRunSpec,
    docs: list[dict[str, Any]],
    gold_samples: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Run one M0-M5 configuration over all aligned documents and compute full metrics."""
    bundles_map = _load_optional_map_by_doc_id(Path(spec.bundles_dir) if spec.bundles_dir else None)
    drafts_map = _load_optional_map_by_doc_id(
        Path(spec.initial_drafts_dir) if spec.initial_drafts_dir else None
    )

    per_doc_outputs: list[dict[str, Any]] = []
    verified_objs: list[VerifiedSummaryV1] = []
    bundle_contracts: list[EvidenceBundleV1Contract] = []
    verified_bundle_contracts: list[EvidenceBundleV1Contract] = []
    pred_summaries: list[dict[str, Any]] = []
    ref_texts: list[str] = []
    latencies: list[float] = []
    retry_used_docs = 0
    retry_recovered_docs = 0
    generation_error_docs = 0

    for doc, gold in zip(docs, gold_samples, strict=True):
        doc_id = str(doc["document_id"])
        ref_period = _infer_reference_period(doc, gold)
        pre_bundle = bundles_map.get(doc_id)
        pre_draft_raw = drafts_map.get(doc_id)
        pre_error = (
            pre_draft_raw
            if pre_draft_raw is not None
            and pre_draft_raw.get("status") in {"INVALID_FORMAT", "GENERATION_ERROR"}
            and pre_draft_raw.get("summary_draft") is None
            and pre_draft_raw.get("draft") is None
            else None
        )
        pre_draft = (
            _extract_draft_payload(pre_draft_raw)
            if pre_draft_raw is not None and pre_error is None
            else None
        )

        if spec.bundles_dir and pre_bundle is None:
            raise FileNotFoundError(
                f"Config {spec.name!r}: missing precomputed bundle for {doc_id}"
            )
        if spec.initial_drafts_dir and pre_draft_raw is None:
            raise FileNotFoundError(
                f"Config {spec.name!r}: missing precomputed initial draft for {doc_id}"
            )

        cfg = PipelineConfig(
            extractor_method=spec.extractor_method,
            extractor_checkpoint=spec.extractor_checkpoint,
            extractor_device=spec.extractor_device,
            top_k=spec.top_k,
            token_budget=spec.token_budget,
            max_retries=spec.max_retries,
            reference_period=ref_period,
            model_version=(
                f"config:{spec.name}+extractor:{spec.extractor_method}"
                f"+generator:{spec.generator_backend}+verifier:v1"
            ),
            generator_backend=spec.generator_backend,
            generator_config=spec.generator_config,
            extractor_tokenizer=spec.extractor_tokenizer,
            section_bonus=spec.section_bonus,
            fact_policy=spec.fact_policy,
        )

        started = time.perf_counter()
        try:
            res = run_pipeline(
                doc,
                config=cfg,
                evidence_bundle=pre_bundle,
                initial_draft=pre_draft,
                initial_generation_error=pre_error,
            )
        except GenerationError as exc:
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            failed_bundle = exc.details.get("evidence_bundle")
            if failed_bundle is None:
                # Invalid checkpoint/configuration is a run error, not a generated sample.
                raise
            bundle_contracts.append(EvidenceBundleV1Contract.model_validate(failed_bundle))
            pred_summaries.append({})
            ref_texts.append(_gold_summary_text(gold))
            generation_error_docs += 1
            retries = int(exc.details.get("retries_used", 0))
            retry_used_docs += int(retries > 0)
            per_doc_outputs.append(
                {
                    "document_id": doc_id,
                    "sample_key": gold.get("sample_key"),
                    "overall_status": "REJECTED",
                    "generation_status": exc.details.get("status", "GENERATION_ERROR"),
                    "retries_used": retries,
                    "latency_sec": round(elapsed, 4),
                    "claims_checked": 0,
                    "evidence_bundle": failed_bundle,
                    "verified_summary": None,
                    "generation_error": exc.to_dict(),
                    "initial_generation_error": pre_error,
                }
            )
            continue
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)

        if res.retries_used > 0:
            retry_used_docs += 1
            if res.overall_status == "VERIFIED":
                retry_recovered_docs += 1

        verified_obj = VerifiedSummaryV1.model_validate(res.verified_summary)
        bundle_contract = EvidenceBundleV1Contract.model_validate(res.evidence_bundle)
        verified_objs.append(verified_obj)
        bundle_contracts.append(bundle_contract)
        verified_bundle_contracts.append(bundle_contract)
        pred_summaries.append(res.verified_summary["summary"])
        ref_texts.append(_gold_summary_text(gold))

        per_doc_outputs.append(
            {
                "document_id": doc_id,
                "sample_key": gold.get("sample_key"),
                "run_id": res.audit.get("run_id"),
                "overall_status": res.overall_status,
                "retries_used": res.retries_used,
                "latency_sec": round(elapsed, 4),
                "claims_checked": len(verified_obj.claim_results),
                "warnings": res.warnings,
                "audit": res.audit,
                "evidence_bundle": res.evidence_bundle,
                "verified_summary": res.verified_summary,
                "initial_generation_error": pre_error,
            }
        )

    total_claims = sum(len(v.claim_results) for v in verified_objs)
    verified_claims = sum(
        1 for v in verified_objs for c in v.claim_results if c.status == VerificationStatus.VERIFIED
    )
    unsupported_claims = sum(
        1
        for v in verified_objs
        for c in v.claim_results
        if c.status == VerificationStatus.UNSUPPORTED
    )
    rejected_docs = generation_error_docs + sum(
        1 for v in verified_objs if v.overall_status == OverallStatus.REJECTED
    )
    n_docs = len(docs)

    gen_metrics = evaluate_generator(pred_summaries, ref_texts)
    probe1 = evaluate_information_bottleneck(bundle_contracts, gold_samples, source_records=docs)
    probe2 = attribute_verification_errors(verified_objs, verified_bundle_contracts)
    error_breakdown = analyze_error_breakdown(verified_objs)

    ablation_entry = {
        "rouge1": gen_metrics["rouge1"],
        "rouge2": gen_metrics["rouge2"],
        "rougeL": gen_metrics["rougeL"],
        "bertscore_f1": gen_metrics["bertscore_f1"],
        "bertscore_mode": gen_metrics["bertscore_mode"],
        "format_compliance_rate": gen_metrics["format_compliance_rate"],
        "number_precision": round(verified_claims / total_claims, 4) if total_claims else 0.0,
        "unsupported_claim_rate": (
            round(unsupported_claims / total_claims, 4) if total_claims else 0.0
        ),
        "rejection_rate": round(rejected_docs / n_docs, 4) if n_docs else 0.0,
        "verified_rate": round((n_docs - rejected_docs) / n_docs, 4) if n_docs else 0.0,
        "avg_latency_sec": round(sum(latencies) / n_docs, 4) if n_docs else 0.0,
        "retry_used_docs": retry_used_docs,
        "retry_recovered_docs": retry_recovered_docs,
        "generation_error_docs": generation_error_docs,
        "total_claims": total_claims,
        "probe1": probe1,
        "probe2": {
            "total_error_claims": probe2["total_error_claims"],
            "extraction_miss_pct": probe2["extraction_miss_pct"],
            "generation_distortion_pct": probe2["generation_distortion_pct"],
            "context_unit_severance_pct": probe2["context_unit_severance_pct"],
        },
    }

    cfg_dir = output_dir / spec.name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "predictions.json").write_text(
        json.dumps(per_doc_outputs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (cfg_dir / "metrics.json").write_text(
        json.dumps(
            {
                "config": spec.name,
                "total_documents": n_docs,
                "metrics": ablation_entry,
                "error_breakdown": error_breakdown,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "name": spec.name,
        "ablation_metrics": ablation_entry,
        "error_breakdown": error_breakdown,
    }


def _merge_error_breakdowns(breakdowns: list[dict[str, Any]]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    by_section: dict[str, int] = {}
    examples: list[dict[str, str]] = []
    total_errors = 0
    for item in breakdowns:
        total_errors += int(item.get("total_errors", 0))
        for k, v in item.get("by_status", {}).items():
            by_status[k] = by_status.get(k, 0) + int(v)
        for k, v in item.get("by_section", {}).items():
            by_section[k] = by_section.get(k, 0) + int(v)
        for ex in item.get("top_examples", []):
            if len(examples) < 10:
                examples.append(ex)
    return {
        "total_errors": total_errors,
        "by_status": by_status,
        "by_section": by_section,
        "top_examples": examples,
    }


def run_experiment_matrix(
    specs: list[ExperimentRunSpec],
    docs: list[dict[str, Any]],
    gold_samples: list[dict[str, Any]],
    output_dir: Path,
    *,
    frozen_manifest: Path | None = None,
) -> dict[str, Any]:
    """Execute all specs, export TV4-compatible ``ablation_metrics.json`` and Markdown summary."""
    if not specs:
        raise ValueError("At least one ExperimentRunSpec is required")
    output_dir.mkdir(parents=True, exist_ok=True)

    ablation_map: dict[str, dict[str, Any]] = {}
    breakdowns: list[dict[str, Any]] = []
    for spec in specs:
        res = evaluate_experiment_spec(spec, docs, gold_samples, output_dir)
        ablation_map[spec.name] = res["ablation_metrics"]
        breakdowns.append(res["error_breakdown"])

    ablation_path = output_dir / "ablation_metrics.json"
    ablation_path.write_text(
        json.dumps(ablation_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    merged_breakdown = _merge_error_breakdowns(breakdowns)
    table_rows = run_ablation_comparison(
        ablation_map,
        test_samples=gold_samples if frozen_manifest is not None else None,
        manifest_path=frozen_manifest,
    )
    md = format_ablation_markdown(table_rows, merged_breakdown)

    # Append Probe 1 & Probe 2 summary table for quick end-to-end inspection
    probe_lines = [
        "",
        "## 4. Tóm tắt Diagnostic Probes (Probe 1 & Probe 2)",
        "",
        "| Cấu hình | Fact R@1024 | Sent F1@1024 | TV1 4-Sec (%) | TV4 4-Role (%) | "
        "Lỗi Claim | Loại A (%) | Loại B (%) | Loại C (%) | Trễ TB (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in ablation_map.items():
        p1 = m["probe1"]
        p2 = m["probe2"]
        probe_lines.append(
            f"| {name} | {p1['gold_fact_recall_1024']:.4f} | {p1['sentence_f1_1024']:.4f} | "
            f"{p1['tv1_section_coverage_rate'] * 100:.2f} | "
            f"{p1['tv4_section_coverage_rate'] * 100:.2f} | "
            f"{p2['total_error_claims']} | {p2['extraction_miss_pct']:.2f} | "
            f"{p2['generation_distortion_pct']:.2f} | {p2['context_unit_severance_pct']:.2f} | "
            f"{m['avg_latency_sec']:.4f} |"
        )
    full_md = md + "\n".join(probe_lines) + "\n"

    summary_payload = {
        "total_documents": len(docs),
        "frozen_manifest": str(frozen_manifest) if frozen_manifest is not None else None,
        "configs": list(ablation_map.keys()),
        "table1_m0_m5": table_rows,
        "ablation_metrics": ablation_map,
        "error_breakdown": merged_breakdown,
    }
    (output_dir / "tv5_batch_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "tv5_batch_summary.md").write_text(full_md, encoding="utf-8")
    return summary_payload


def _build_demo_pair() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    doc = build_golden_demo_document()
    gold = {
        "document_id": doc["document_id"],
        "company_id": doc["company_id"],
        "sample_key": "DEMO_2025_annual_consolidated",
        "period": "2025-FY",
        "gold_extractive_ids": ["p1-s1", "p1-s2"],
        "facts": doc["facts"],
        "gold_summary": {
            "business_results": "Doanh thu thuần năm 2025 đạt 1.000 tỷ đồng.",
            "financial_position_and_cash_flow": "Lợi nhuận sau thuế năm 2025 đạt 120 tỷ đồng.",
            "main_drivers": "Chưa có giải trình trong tài liệu nguồn.",
            "risks_and_watch_items": "Theo dõi diễn biến chi phí và dòng tiền hoạt động.",
        },
    }
    return [doc], [gold]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TV5 Batch Experiment Runner for M0-M5 & M4 on 30 Frozen Gold Test"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a quick CPU smoke matrix (M1 + M4_mock) on the built-in golden demo document.",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        help="Directory of processed DocumentRecordV1 JSONs (e.g. test-inputs/processed/test).",
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        help="Directory of official Gold Test annotation JSONs (e.g. data/gold-test-30).",
    )
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        default=None,
        help="Optional frozen_test_v2_manifest.json path for mandatory SHA-256 integrity check.",
    )
    parser.add_argument(
        "--matrix-config",
        type=Path,
        default=None,
        help="JSON file containing a list of ExperimentRunSpec dicts to run M0-M5 in one batch.",
    )
    # Single-config CLI overrides (used when --matrix-config is omitted)
    parser.add_argument("--config-name", default="M4")
    parser.add_argument(
        "--extractor",
        choices=["lead-k", "textrank", "bilstm"],
        default="bilstm",
    )
    parser.add_argument("--extractor-checkpoint", default=None)
    parser.add_argument("--extractor-device", default="cpu")
    parser.add_argument("--extractor-tokenizer", default=None)
    parser.add_argument("--section-bonus", type=float, default=None)
    parser.add_argument(
        "--fact-policy",
        choices=["raw", "canonical_fact_sheet"],
        default="canonical_fact_sheet",
    )
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--token-budget", type=int, default=1024)
    parser.add_argument("--generator", choices=["mock", "bartpho"], default="mock")
    parser.add_argument("--generator-config", default=None)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--bundles-dir", default=None)
    parser.add_argument("--initial-drafts-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tv5-batch-eval"))
    args = parser.parse_args(argv)

    if args.demo:
        docs, gold_samples = _build_demo_pair()
        specs = [
            ExperimentRunSpec(
                name="M1_demo",
                extractor_method="lead-k",
                fact_policy="raw",
                top_k=4,
                token_budget=300,
                max_retries=0,
            ),
            ExperimentRunSpec(
                name="M4_demo",
                extractor_method="textrank",
                fact_policy="raw",
                top_k=4,
                token_budget=300,
                max_retries=1,
            ),
        ]
        summary = run_experiment_matrix(specs, docs, gold_samples, args.output_dir)
    else:
        if args.docs_dir is None or args.gold_dir is None:
            parser.error("Provide --docs-dir and --gold-dir (or use --demo).")
        docs, gold_samples = load_aligned_test_dataset(
            args.docs_dir,
            args.gold_dir,
            frozen_manifest=args.frozen_manifest,
        )
        if args.matrix_config is not None:
            raw_specs = json.loads(args.matrix_config.read_text(encoding="utf-8"))
            if not isinstance(raw_specs, list) or not raw_specs:
                raise ValueError("--matrix-config must contain a non-empty JSON list of specs")
            specs = [ExperimentRunSpec.from_dict(item) for item in raw_specs]
        else:
            specs = [
                ExperimentRunSpec(
                    name=args.config_name,
                    extractor_method=args.extractor,
                    extractor_checkpoint=args.extractor_checkpoint,
                    extractor_device=args.extractor_device,
                    extractor_tokenizer=args.extractor_tokenizer,
                    section_bonus=args.section_bonus,
                    fact_policy=args.fact_policy,
                    top_k=args.top_k,
                    token_budget=args.token_budget,
                    generator_backend=args.generator,
                    generator_config=args.generator_config,
                    max_retries=args.max_retries,
                    bundles_dir=args.bundles_dir,
                    initial_drafts_dir=args.initial_drafts_dir,
                )
            ]
        summary = run_experiment_matrix(
            specs,
            docs,
            gold_samples,
            args.output_dir,
            frozen_manifest=args.frozen_manifest,
        )

    print(
        json.dumps(
            {
                "total_documents": summary["total_documents"],
                "configs": summary["configs"],
                "output_dir": str(args.output_dir),
                "table1_m0_m5": summary["table1_m0_m5"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
