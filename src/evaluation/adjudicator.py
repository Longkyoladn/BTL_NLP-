"""Dual-annotator diff, adjudication resolver, and frozen test manifest verifier."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.agreement import evaluate_extractive_agreement
from src.evaluation.metrics import REQUIRED_SECTIONS


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _check_summary_validity(summary: dict[str, Any]) -> dict[str, Any]:
    missing = [
        sec for sec in REQUIRED_SECTIONS if not str(summary.get(sec, "")).strip()
    ]
    total_words = sum(len(str(summary.get(sec, "")).split()) for sec in REQUIRED_SECTIONS)
    return {
        "valid_sections": len(missing) == 0,
        "missing_sections": missing,
        "word_count": total_words,
        "valid_length": 250 <= total_words <= 400,
    }


def diff_annotations(
    annotator_a: dict[str, Any],
    annotator_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare two independent annotations and highlight extractive, fact, and summary diffs."""
    ids_a = list(annotator_a.get("gold_extractive_ids", []))
    ids_b = list(annotator_b.get("gold_extractive_ids", []))
    universe = sorted(set(ids_a) | set(ids_b))

    agreement = (
        evaluate_extractive_agreement(universe, ids_a, ids_b)
        if universe
        else {"observed_agreement": 1.0, "cohens_kappa": 1.0}
    )

    extractive_diff = {
        "only_in_a": sorted(set(ids_a) - set(ids_b)),
        "only_in_b": sorted(set(ids_b) - set(ids_a)),
    }

    facts_a = {f["fact_id"]: f for f in annotator_a.get("facts", []) if "fact_id" in f}
    facts_b = {f["fact_id"]: f for f in annotator_b.get("facts", []) if "fact_id" in f}
    all_fact_ids = sorted(set(facts_a.keys()) | set(facts_b.keys()))

    fact_diff: list[dict[str, Any]] = []
    for fid in all_fact_ids:
        fa = facts_a.get(fid)
        fb = facts_b.get(fid)
        if fa is None:
            fact_diff.append({"fact_id": fid, "issue": "missing_in_a", "b": fb})
        elif fb is None:
            fact_diff.append({"fact_id": fid, "issue": "missing_in_b", "a": fa})
        else:
            mismatches = {}
            for key in ("value", "unit", "period", "metric"):
                if str(fa.get(key)) != str(fb.get(key)):
                    mismatches[key] = {"a": fa.get(key), "b": fb.get(key)}
            if mismatches:
                fact_diff.append({"fact_id": fid, "issue": "value_mismatch", "diffs": mismatches})

    return {
        "extractive_agreement": agreement,
        "extractive_diff": extractive_diff,
        "fact_diff": fact_diff,
        "summary_check_a": _check_summary_validity(annotator_a.get("gold_summary", {})),
        "summary_check_b": _check_summary_validity(annotator_b.get("gold_summary", {})),
    }


def resolve_adjudication(
    merged_annotation: dict[str, Any],
    adjudication_notes: str,
    adjudicator_id: str = "TV4",
    is_test: bool = False,
) -> dict[str, Any]:
    """Finalize an adjudicated annotation with status and audit notes."""
    resolved = dict(merged_annotation)
    resolved["annotation_status"] = "frozen_test" if is_test else "reviewed"
    resolved["adjudicator_id"] = adjudicator_id
    resolved["adjudication_notes"] = adjudication_notes
    resolved["adjudicated_at"] = datetime.now(timezone.utc).isoformat()
    return resolved


def freeze_test_manifest(
    samples: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    """Compute SHA-256 checksums for all test samples and write test_manifest.json."""
    entries = []
    for s in samples:
        entries.append(
            {
                "document_id": s["document_id"],
                "company_id": s["company_id"],
                "sha256": _canonical_sha256(s),
            }
        )

    manifest = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "total_samples": len(entries),
        "samples": entries,
        "overall_manifest_hash": _canonical_sha256(entries),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def verify_frozen_test(
    samples: list[dict[str, Any]],
    manifest_path: Path,
) -> bool:
    """Verify test set integrity against frozen manifest; raise RuntimeError on any tamper."""
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    expected_entries = manifest.get("samples", [])
    if len(samples) != len(expected_entries):
        raise RuntimeError(
            f"FROZEN_TEST_INTEGRITY_ERROR: sample count mismatch "
            f"(expected {len(expected_entries)}, got {len(samples)})."
        )

    expected_companies = [e["company_id"] for e in expected_entries]
    actual_companies = [s.get("company_id") for s in samples]
    if actual_companies != expected_companies:
        raise RuntimeError(
            f"FROZEN_TEST_INTEGRITY_ERROR: company_id list mismatch "
            f"(expected {expected_companies}, got {actual_companies})."
        )

    for sample, expected in zip(samples, expected_entries):
        actual_hash = _canonical_sha256(sample)
        if actual_hash != expected["sha256"]:
            raise RuntimeError(
                f"FROZEN_TEST_INTEGRITY_ERROR: SHA-256 mismatch for "
                f"document_id={expected['document_id']}."
            )

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4 Adjudicator & Frozen Test Verifier")
    parser.add_argument("--mode", required=True, choices=["diff", "freeze", "verify"])
    parser.add_argument("--input-a", type=Path)
    parser.add_argument("--input-b", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.mode == "diff":
        a = json.loads(args.input_a.read_text(encoding="utf-8"))
        b = json.loads(args.input_b.read_text(encoding="utf-8"))
        res = diff_annotations(a, b)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.mode == "freeze":
        samples = json.loads(args.samples.read_text(encoding="utf-8"))
        freeze_test_manifest(samples, args.output)
    elif args.mode == "verify":
        samples = json.loads(args.samples.read_text(encoding="utf-8"))
        verify_frozen_test(samples, args.manifest)
        print("FROZEN TEST VERIFIED OK")


if __name__ == "__main__":
    main()
