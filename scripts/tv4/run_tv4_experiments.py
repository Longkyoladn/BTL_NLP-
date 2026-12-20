"""TV4 v2 experiment runner: Silver filtering, real Gold Test freezing, and M0-M5 report export.

This runner operates strictly on real candidate/evaluation files provided via CLI arguments and
never fabricates placeholder M0-M5 metrics or under-sized frozen test manifests.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.evaluation import (
    format_ablation_markdown,
    freeze_test_manifest,
    run_ablation_comparison,
)
from src.verifier import (
    FactItem,
    OverallStatus,
    SummaryDraftV1,
    verify_summary,
)


def filter_verified_silver(
    candidates: list[dict[str, Any]],
    audit_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Filter Silver Train candidates through TV4 Verifier and sample 15-20% for human audit."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in candidates:
        try:
            facts = [FactItem.model_validate(f) for f in item.get("facts", [])]
            draft = SummaryDraftV1.model_validate(item["gold_summary"])
        except Exception as exc:
            rejected.append({"document_id": item.get("document_id"), "reason": str(exc)})
            continue

        res = verify_summary(draft, facts, reference_period=item.get("period"))
        if res.overall_status == OverallStatus.VERIFIED:
            accepted.append(item)
        else:
            rejected.append(
                {
                    "document_id": item.get("document_id"),
                    "reason": "; ".join(c.reason for c in res.claim_results if c.reason),
                }
            )

    rng = random.Random(seed)
    audit_count = max(1, round(len(accepted) * audit_ratio)) if accepted else 0
    audit_sample_ids = [
        x.get("document_id") for x in rng.sample(accepted, min(audit_count, len(accepted)))
    ]

    return {
        "total_candidates": len(candidates),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "acceptance_rate": round(len(accepted) / len(candidates), 4) if candidates else 0.0,
        "audit_sample_ids": audit_sample_ids,
        "accepted": accepted,
        "rejected": rejected,
    }


def freeze_gold_test_v2(
    test_dir: Path,
    output_manifest: Path,
    *,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Freeze adjudicated Gold Test JSON files into a SHA-256 manifest (requires >= min_samples)."""
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Gold Test directory not found: {test_dir}")
    sample_files = sorted(test_dir.glob("*.json"))
    samples = [json.loads(p.read_text(encoding="utf-8")) for p in sample_files]
    if len(samples) < min_samples:
        raise ValueError(
            f"Refusing to freeze Gold Test v2 with only {len(samples)} samples "
            f"(minimum required: {min_samples})."
        )
    return freeze_test_manifest(samples, output_manifest)


def export_ablation_report(
    ablation_metrics_path: Path,
    output_dir: Path,
    *,
    error_breakdown: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Table 1 (M0-M5) JSON & Markdown reports from real measured evaluation metrics."""
    raw_configs = json.loads(ablation_metrics_path.read_text(encoding="utf-8"))
    if not isinstance(raw_configs, dict) or not raw_configs:
        raise ValueError("ablation_metrics_path must contain a non-empty JSON object of configs")
    rows = run_ablation_comparison(raw_configs)
    breakdown = error_breakdown or {"by_status": {}, "by_section": {}}
    md = format_ablation_markdown(rows, breakdown)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"table1_m0_m5": rows, "error_breakdown": breakdown}
    (output_dir / "tv4_v2_experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "tv4_v2_experiment_report.md").write_text(md, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TV4 v2 Silver filter, Gold freeze, and M0-M5 report.")
    parser.add_argument("--silver-candidates", type=Path, help="JSON list of Silver Train candidates.")
    parser.add_argument("--audit-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-test-dir", type=Path, help="Directory of adjudicated Gold Test JSONs.")
    parser.add_argument("--min-test-samples", type=int, default=30)
    parser.add_argument("--ablation-json", type=Path, help="JSON mapping M0-M5 names to measured metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/tv4"))
    args = parser.parse_args(argv)

    if not any((args.silver_candidates, args.freeze_test_dir, args.ablation_json)):
        parser.error("Provide at least one of --silver-candidates, --freeze-test-dir, or --ablation-json.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    if args.silver_candidates is not None:
        candidates = json.loads(args.silver_candidates.read_text(encoding="utf-8"))
        silver_res = filter_verified_silver(candidates, audit_ratio=args.audit_ratio, seed=args.seed)
        out_silver = args.output_dir / "silver_filter_report.json"
        out_silver.write_text(
            json.dumps(
                {k: v for k, v in silver_res.items() if k != "accepted"},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        summary["silver"] = {
            "total": silver_res["total_candidates"],
            "accepted": silver_res["accepted_count"],
            "rejected": silver_res["rejected_count"],
            "audit_sample_count": len(silver_res["audit_sample_ids"]),
        }

    if args.freeze_test_dir is not None:
        manifest = freeze_gold_test_v2(
            args.freeze_test_dir,
            args.output_dir / "frozen_test_v2_manifest.json",
            min_samples=args.min_test_samples,
        )
        summary["frozen_test"] = {
            "total_samples": manifest["total_samples"],
            "overall_manifest_hash": manifest["overall_manifest_hash"],
        }

    if args.ablation_json is not None:
        report = export_ablation_report(args.ablation_json, args.output_dir)
        summary["ablation_configs"] = len(report["table1_m0_m5"])

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
