"""Source-only frozen-test inference and lossless M3-to-M4 handoff."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from schemas.contracts import EvidenceBundleV1Contract

from .config import GeneratorConfig as GeneratorConfig
from .infer import load_tokenizer as load_tokenizer
from .predict import generate_predictions
from .training_data import experiment_input as experiment_input


def validate_inputs(
    rows: list[dict[str, Any]],
    experiment: str,
    frozen_manifest: dict[str, Any],
    *,
    development: bool = False,
) -> None:
    """Check frozen identities without loading reference summaries into inference."""
    entries = frozen_manifest.get("samples", [])
    expected = {entry["document_id"]: entry["company_id"] for entry in entries}
    actual = [row["document_id"] for row in rows]
    if (
        not entries
        or len(expected) != len(entries)
        or len(actual) != len(set(actual))
        or set(actual) != set(expected)
        or frozen_manifest.get("total_samples") != len(entries)
        or (not development and len(entries) < 30)
        or frozen_manifest.get("split") != "test"
    ):
        raise ValueError("Frozen test identities/count do not match the input rows")
    for row in rows:
        if row["company_id"] != expected[row["document_id"]] or row.get("split", "test") != "test":
            raise ValueError("Frozen test company/split mismatch")
        if any(key in row for key in ("gold_summary", "gold_extractive_ids", "facts")):
            raise ValueError("Reference labels must not enter source-only inference")
        if experiment == "M0":
            document = row.get("document", {})
            if document.get("document_id") != row["document_id"]:
                raise ValueError("M0 requires the matching source document")
            if any(key in document for key in ("gold_summary", "gold_extractive_ids")):
                raise ValueError("Reference labels must not enter source-only inference")
        else:
            bundle = row.get("evidence_bundles", {}).get(experiment, {})
            validated = EvidenceBundleV1Contract.model_validate(bundle)
            if (
                validated.document_id != row["document_id"]
                or bundle.get("company_id") != row["company_id"]
                or bundle.get("synthetic", False)
                and not development
            ):
                raise ValueError("Frozen test bundle identity is invalid")
            if "gold_summary" in bundle or "gold_extractive_ids" in bundle:
                raise ValueError("Reference labels must not enter an evidence bundle")
            if experiment == "M3" and not bundle.get("source_fingerprint"):
                raise ValueError("M3 handoff requires a source_fingerprint for M4")


def run(
    rows: list[dict[str, Any]],
    experiment: str,
    config: GeneratorConfig,
    output: Path,
    metadata: dict[str, Any],
    *,
    frozen_manifest: dict[str, Any],
    development: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validate_inputs(rows, experiment, frozen_manifest, development=development)
    if config.num_beams != 4 or (not config.use_fact_slots and config.no_repeat_ngram_size != 3):
        raise ValueError("Use the selected V2 decoding settings for frozen-test inference")
    if output.exists():
        raise FileExistsError("Use a fresh prediction output to preserve prior results")
    results, metrics = generate_predictions(rows, config, experiment, metadata, split="test")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results), "utf-8"
    )
    return results, metrics


def write_m4_handoff(
    results: list[dict[str, Any]], bundles: dict[str, dict[str, Any]], output: Path
) -> None:
    """Emit one draft envelope per sample, including format/generation failures."""
    ids = [result["document_id"] for result in results]
    if len(ids) != len(set(ids)) or set(ids) != set(bundles):
        raise ValueError("M4 handoff requires one result and bundle per document")
    for result in results:
        doc_id = result["document_id"]
        key = hashlib.sha256(doc_id.encode()).hexdigest() + ".json"
        bundle = bundles[doc_id]
        if bundle.get("document_id") != doc_id:
            raise ValueError("M4 bundle document_id mismatch")
        payload = {"document_id": doc_id, "status": result["status"]}
        if result.get("summary_draft") is not None:
            payload["draft"] = result["summary_draft"]
        elif result["status"] in {"INVALID_FORMAT", "GENERATION_ERROR"}:
            payload.update(
                summary_draft=None,
                raw_text=result.get("raw_text", ""),
                format_error=result.get("format_error", result.get("error", "Generation failed")),
            )
        else:
            raise ValueError("M4 result has neither a draft nor an explicit generation failure")
        for folder, value in (("bundles", bundle), ("drafts", payload)):
            path = output / folder / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
