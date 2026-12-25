"""CLI entry point: `python -m src.pipeline (--demo | --input <doc.json>) [--output-dir <dir>]`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.models.generator import GenerationError

from .runner import (
    PipelineConfig,
    build_golden_demo_document,
    load_document_json,
    run_pipeline,
)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Run BTL_NLP- end-to-end financial summarization & verification pipeline.",
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--demo", action="store_true", help="Run on built-in golden sample.")
    src_group.add_argument("--input", type=Path, help="Path to a DocumentRecordV1 JSON file.")
    parser.add_argument(
        "--extractor",
        default="lead-k",
        choices=["lead-k", "textrank", "bilstm"],
        help="Extractor method (default: lead-k).",
    )
    parser.add_argument(
        "--extractor-checkpoint",
        type=Path,
        default=None,
        help="Path to TV2 BiLSTM-Attention checkpoint (.ckpt), required for --extractor bilstm.",
    )
    parser.add_argument(
        "--extractor-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for BiLSTM extractor inference (default: cpu).",
    )
    parser.add_argument(
        "--extractor-tokenizer",
        default=None,
        help="Optional BARTpho tokenizer name/path for exact token-budget extraction.",
    )
    parser.add_argument(
        "--section-bonus",
        type=float,
        default=None,
        help="Optional section diversity bonus for extraction (e.g. 0.10 for M3b/M4).",
    )
    parser.add_argument(
        "--fact-policy",
        choices=["raw", "canonical_fact_sheet"],
        default="raw",
        help="Fact attachment policy for extraction (use canonical_fact_sheet for official V2).",
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=300)
    parser.add_argument("--reference-period", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--generator", choices=["mock", "bartpho"], default="mock")
    parser.add_argument(
        "--generator-config", type=Path, help="TV3 JSON config (model/checkpoint and decoding)."
    )
    parser.add_argument(
        "--strict-verified",
        action="store_true",
        help="Return exit code 2 if final overall_status is REJECTED.",
    )
    args = parser.parse_args(argv)
    if args.generator_config is not None and args.generator != "bartpho":
        parser.error("--generator-config requires --generator bartpho")
    if args.extractor == "bilstm" and args.extractor_checkpoint is None:
        parser.error("--extractor bilstm requires --extractor-checkpoint")
    if args.extractor_checkpoint is not None and args.extractor != "bilstm":
        parser.error("--extractor-checkpoint requires --extractor bilstm")

    document = build_golden_demo_document() if args.demo else load_document_json(args.input)
    ref_period = args.reference_period
    if ref_period is None and args.demo:
        ref_period = "2025-FY"
    config = PipelineConfig(
        extractor_method=args.extractor,
        extractor_checkpoint=(
            str(args.extractor_checkpoint) if args.extractor_checkpoint is not None else None
        ),
        extractor_device=args.extractor_device,
        extractor_tokenizer=args.extractor_tokenizer,
        section_bonus=args.section_bonus,
        fact_policy=args.fact_policy,
        top_k=args.top_k,
        token_budget=args.token_budget,
        reference_period=ref_period,
        generator_backend=args.generator,
        generator_config=str(args.generator_config) if args.generator_config is not None else None,
    )
    try:
        result = run_pipeline(document, config=config)
    except GenerationError as exc:
        payload = exc.to_dict()
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "generation_error.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "verified_summary.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (args.output_dir / "summary.md").write_text(result.markdown_summary, encoding="utf-8")

    print(
        json.dumps(
            {
                "document_id": result.document_id,
                "overall_status": result.overall_status,
                "retries_used": result.retries_used,
                "run_id": result.audit["run_id"],
                "claims_checked": len(result.verified_summary.get("claim_results", [])),
            },
            ensure_ascii=False,
        )
    )
    if args.strict_verified and result.overall_status != "VERIFIED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
