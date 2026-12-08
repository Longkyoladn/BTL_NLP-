"""CLI & reproducible evaluation reporting for Extractor, Generator, and Verifier."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.metrics import (
    evaluate_extractor,
    evaluate_generator,
    evaluate_verifier,
)


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _compute_run_id(input_path: str, stage: str, seed: int) -> str:
    payload = f"{input_path}|{stage}|{seed}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _format_markdown_report(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    lines = [
        "# Báo cáo Đánh giá Hệ thống (TV4)",
        "",
        f"- **Run ID:** `{meta['run_id']}`",
        f"- **Timestamp:** `{meta['timestamp']}`",
        f"- **Git Commit:** `{meta['git_commit']}`",
        f"- **Stage:** `{meta['stage']}`",
        f"- **Data Version:** `{meta['data_version']}` | **Model Version:** `{meta['model_version']}` | **Seed:** `{meta['seed']}`",
        "",
        "## Kết quả Metrics",
        "",
        "| Stage | Metric | Value |",
        "|---|---|---|",
    ]
    for stage_name, metrics in report["results"].items():
        for k, v in metrics.items():
            if k == "confusion_matrix":
                continue
            lines.append(f"| {stage_name} | {k} | {v} |")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    stage: str,
    input_path: Path,
    output_path: Path,
    data_version: str = "v1.0",
    model_version: str = "baseline",
    seed: int = 42,
) -> dict[str, Any]:
    """Run evaluation for the specified stage and write JSON + Markdown reports."""
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    results: dict[str, Any] = {}
    if stage in ("extractor", "all") and "extractor" in data:
        ext = data["extractor"]
        results["extractor"] = evaluate_extractor(**ext)
    if stage in ("generator", "all") and "generator" in data:
        gen = data["generator"]
        results["generator"] = evaluate_generator(**gen)
    if stage in ("verifier", "all") and "verifier" in data:
        ver = data["verifier"]
        results["verifier"] = evaluate_verifier(**ver)

    report = {
        "metadata": {
            "run_id": _compute_run_id(str(input_path), stage, seed),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": _get_git_commit(),
            "stage": stage,
            "data_version": data_version,
            "model_version": model_version,
            "seed": seed,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_path = output_path.with_suffix(".md")
    with md_path.open("w", encoding="utf-8") as f:
        f.write(_format_markdown_report(report))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4 Evaluation Runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["extractor", "generator", "verifier", "all"],
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-version", default="v1.0")
    parser.add_argument("--model-version", default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_evaluation(
        stage=args.stage,
        input_path=args.input,
        output_path=args.output,
        data_version=args.data_version,
        model_version=args.model_version,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
