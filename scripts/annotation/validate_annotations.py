"""Step 2/4: Validate filled annotation JSONs against DocumentRecordV1 + TV4 Verifier.

Usage:
    python -m scripts.annotation.validate_annotations --root data/corpus-v2 --annotation <file.json>
    python -m scripts.annotation.validate_annotations --root data/received-v2/test-inputs --dir <annotations_dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.data.manifest import read_json
from src.verifier import FactItem, OverallStatus, SummaryDraftV1, verify_summary


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def _load_source_record(root: Path, annotation: dict[str, Any]) -> dict[str, Any] | None:
    for manifest_name, rows_key in (
        ("artifact_manifest.json", "documents"),
        ("corpus_v2_build_report.json", "records"),
    ):
        manifest_path = root / manifest_name
        if manifest_path.is_file():
            report = read_json(manifest_path)
            for row in report.get(rows_key, []):
                if row.get("sample_key") == annotation.get("sample_key") or row.get(
                    "document_id"
                ) == annotation.get("document_id"):
                    rec_path = root / row["record_path"]
                    if rec_path.is_file():
                        return read_json(rec_path)
    split = annotation.get("split")
    sample_key = annotation.get("sample_key")
    if split and sample_key:
        candidate = root / "processed" / str(split) / f"{sample_key}.json"
        if candidate.is_file():
            return read_json(candidate)
    return None


def validate_single_annotation(
    annotation: dict[str, Any],
    source_record: dict[str, Any] | None = None,
    *,
    require_reviewed: bool = False,
) -> dict[str, Any]:
    """Validate one annotation payload for TV2, TV3, and TV4 readiness."""
    errors: list[str] = []
    warnings: list[str] = []

    status = annotation.get("annotation_status")
    if require_reviewed and status not in {"reviewed", "adjudicated", "frozen"}:
        errors.append(
            f"annotation_status='{status}' is not finalized (expected reviewed/adjudicated/frozen)"
        )

    # 1. Validate gold_extractive_ids
    extractive_ids = annotation.get("gold_extractive_ids")
    if not isinstance(extractive_ids, list) or not extractive_ids:
        errors.append("gold_extractive_ids must be a non-empty list of sentence_id/cell_id")
        extractive_ids = []

    sentence_hits = 0
    cell_hits = 0
    if source_record is not None:
        if annotation.get("document_id") != source_record.get("document_id"):
            errors.append("document_id does not match source DocumentRecordV1")
        valid_sentence_ids = {s["sentence_id"] for s in source_record.get("sentences", [])}
        valid_cell_ids = {
            c["cell_id"] for t in source_record.get("tables", []) for c in t.get("cells", [])
        }
        all_valid = valid_sentence_ids | valid_cell_ids
        dangling = [eid for eid in extractive_ids if eid not in all_valid]
        if dangling:
            errors.append(f"gold_extractive_ids contains unknown IDs: {dangling[:5]}")
        sentence_hits = sum(1 for eid in extractive_ids if eid in valid_sentence_ids)
        cell_hits = sum(1 for eid in extractive_ids if eid in valid_cell_ids)
        if extractive_ids and sentence_hits == 0:
            errors.append(
                "gold_extractive_ids must include at least one sentence_id (pN-sK) for TV2 BiLSTM supervision"
            )

    # 2. Validate facts using TV4 FactItem (strict Decimal, no float)
    raw_facts = annotation.get("facts")
    parsed_facts: list[FactItem] = []
    if not isinstance(raw_facts, list) or not raw_facts:
        errors.append("facts must be a non-empty list")
    else:
        for idx, raw_fact in enumerate(raw_facts):
            if not isinstance(raw_fact, dict):
                errors.append(f"facts[{idx}] must be an object")
                continue
            val = raw_fact.get("value")
            # Skip unfilled starter placeholders if value is empty string, but flag error if all empty
            if val == "" or val is None:
                warnings.append(
                    f"facts[{idx}] ({raw_fact.get('metric')}) has empty value (skipped)"
                )
                continue
            try:
                fact = FactItem(
                    fact_id=raw_fact["fact_id"],
                    metric=raw_fact["metric"],
                    value=val,
                    unit=raw_fact["unit"],
                    period=raw_fact["period"],
                    report_type=raw_fact.get("report_type")
                    or annotation.get("report_scope", "consolidated"),
                    evidence_ids=list(raw_fact.get("evidence_ids") or []),
                    formula=raw_fact.get("formula"),
                )
                parsed_facts.append(fact)
            except (KeyError, ValidationError, ValueError) as exc:
                errors.append(f"facts[{idx}] invalid: {exc}")
        if not parsed_facts:
            errors.append("No valid filled facts found")

    # 3. Validate gold_summary structure (4 sections, 250-400 words)
    raw_summary = annotation.get("gold_summary")
    summary_obj: SummaryDraftV1 | None = None
    word_count = 0
    if not isinstance(raw_summary, dict):
        errors.append("gold_summary must be a 4-section object")
    else:
        word_count = sum(
            len(str(raw_summary.get(k, "")).split())
            for k in (
                "business_results",
                "financial_position_and_cash_flow",
                "main_drivers",
                "risks_and_watch_items",
            )
        )
        try:
            summary_obj = SummaryDraftV1(
                business_results=str(raw_summary.get("business_results", "")),
                financial_position_and_cash_flow=str(
                    raw_summary.get("financial_position_and_cash_flow", "")
                ),
                main_drivers=str(raw_summary.get("main_drivers", "")),
                risks_and_watch_items=str(raw_summary.get("risks_and_watch_items", "")),
            )
        except ValidationError as exc:
            errors.append(f"gold_summary invalid: {exc}")

    # 4. Run TV4 numerical verification safety gate
    verifier_status = "NOT_RUN"
    failed_claims: list[dict[str, Any]] = []
    if summary_obj is not None and parsed_facts:
        ver_res = verify_summary(
            summary_obj,
            parsed_facts,
            reference_period=annotation.get("period"),
            tolerance_ratio=Decimal("0.01"),
        )
        verifier_status = ver_res.overall_status.value
        if ver_res.overall_status != OverallStatus.VERIFIED:
            for c in ver_res.claim_results:
                if c.status.value != "verified":
                    failed_claims.append(
                        {
                            "claim_text": c.claim_text,
                            "status": c.status.value,
                            "reason": c.reason,
                        }
                    )
            errors.append(
                f"TV4 Verifier returned {verifier_status} ({len(failed_claims)} unverified claims)"
            )

    return {
        "sample_key": annotation.get("sample_key"),
        "document_id": annotation.get("document_id"),
        "valid": len(errors) == 0,
        "word_count": word_count,
        "facts_valid": len(parsed_facts),
        "extractive_sentence_ids": sentence_hits,
        "extractive_cell_ids": cell_hits,
        "verifier_status": verifier_status,
        "failed_claims": failed_claims,
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m scripts.annotation.validate_annotations",
        description="Validate annotation JSON files against TV1 source records and TV4 Verifier.",
    )
    parser.add_argument("--root", type=Path, default=Path("data/corpus-v2"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--annotation", type=Path, help="Single annotation JSON file to validate.")
    group.add_argument("--dir", type=Path, help="Directory of annotation JSON files to validate.")
    parser.add_argument(
        "--require-reviewed",
        action="store_true",
        help="Fail unless annotation_status is reviewed/adjudicated/frozen.",
    )
    args = parser.parse_args(argv)

    targets = [args.annotation] if args.annotation is not None else sorted(args.dir.rglob("*.json"))
    results = []
    for path in targets:
        payload = read_json(path)
        source_rec = _load_source_record(args.root, payload)
        res = validate_single_annotation(
            payload, source_rec, require_reviewed=args.require_reviewed
        )
        res["path"] = path.as_posix()
        results.append(res)

    all_ok = bool(results) and all(r["valid"] for r in results)
    print(
        json.dumps(
            {
                "total": len(results),
                "passed": sum(1 for r in results if r["valid"]),
                "failed": sum(1 for r in results if not r["valid"]),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
