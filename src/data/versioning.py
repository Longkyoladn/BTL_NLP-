"""Data-only versioned processing jobs with integrity checks and resumable records."""

from __future__ import annotations

import importlib.metadata
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.preprocess.processor import PROCESSING_VERSION, process_document

from .dataset_importer import current_manifest, verify_raw
from .manifest import checksum, digest, read_json, utc_now, write_json, write_jsonl
from .validator import validate_record

LOGGER = logging.getLogger(__name__)


def code_identity() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    paths = [
        path
        for module in ("data", "preprocess")
        for path in (repository / "src" / module).glob("*.py")
    ]
    try:
        pdf_version = importlib.metadata.version("pdfplumber")
    except importlib.metadata.PackageNotFoundError:
        pdf_version = None
    tesseract = shutil.which("tesseract")
    ocr_engine = None
    if tesseract:
        try:
            ocr_engine = subprocess.run(
                [tesseract, "--version"], capture_output=True, text=True, check=True, timeout=10
            ).stdout.splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            ocr_engine = "unavailable"
    return {
        "git_commit": commit,
        "source_tree_hash": digest(
            {p.relative_to(repository).as_posix(): checksum(p) for p in sorted(paths)}
        ),
        "pdfplumber_version": pdf_version,
        "tesseract_version": ocr_engine,
    }


def run_preprocessing(root: Path, config: dict[str, Any], limit: int | None = None) -> Path:
    rows = current_manifest(root)
    if not rows:
        raise ValueError("NO_INPUT_DOCUMENTS: download/import valid artifacts first")
    if limit is not None:
        if limit < 1:
            raise ValueError("Limit must be positive")
        rows = rows[:limit]
    # Download time and event history do not affect reproducible content identity.
    semantic = [
        {
            k: v
            for k, v in row.items()
            if k not in {"downloaded_at", "event_at", "original_filename"}
        }
        for row in rows
    ]
    identity = {
        "processing_version": PROCESSING_VERSION,
        "schema_version": "1",
        "config": config,
        "input_manifest_checksum": digest(semantic),
        **code_identity(),
    }
    version = "tv1-" + digest(identity)[:20]
    directory = root / "processed" / version
    existing = (
        read_json(directory / "manifest.json") if (directory / "manifest.json").exists() else None
    )
    records, outcomes = [], []
    for row in rows:
        identifier = row["document_id"]
        artifact = directory / "records" / (row["sha256"] + ".json")
        try:
            verify_raw(root, row)  # Integrity is always rechecked, including resume.
            if artifact.exists():
                previous = next(
                    (
                        item
                        for item in (existing or {}).get("record_artifacts", [])
                        if item["document_id"] == identifier
                    ),
                    None,
                )
                if previous and checksum(artifact) != previous["sha256"]:
                    raise ValueError("PROCESSED_CHECKSUM_MISMATCH")
                record = read_json(artifact)
            else:
                record = process_document(row, root, config)
                record["data_version"] = version
                write_json(artifact, record, immutable=True)
            errors = validate_record(record, root)
            records.append(record)
            outcomes.append(
                {
                    "document_id": identifier,
                    "status": "invalid" if errors else record["processing_status"],
                    "validation_errors": errors,
                    "training_ready": not errors and record["training_ready"],
                }
            )
        except Exception as error:  # Isolate document failures, retaining denominator and reason.
            LOGGER.warning("Processing failed for %s: %s", identifier, error)
            outcomes.append(
                {
                    "document_id": identifier,
                    "status": "failed",
                    "error": str(error),
                    "training_ready": False,
                    "page_diagnostics": getattr(error, "page_diagnostics", []),
                }
            )
    if existing and any(outcome["status"] == "failed" for outcome in outcomes):
        # A bad rerun must never replace a previously published good artifact.
        failure_path = root / "quarantine" / f"integrity-{version}-{digest(outcomes)[:12]}.json"
        write_json(failure_path, outcomes, immutable=True)
        raise ValueError(
            f"Resume integrity/processing failure; published version preserved: {failure_path}"
        )
    record_artifacts = [
        {
            "document_id": row["document_id"],
            "relative_path": f"records/{row['provenance']['sha256']}.json",
            "sha256": checksum(directory / "records" / (row["provenance"]["sha256"] + ".json")),
        }
        for row in records
    ]
    content = {
        "data_version": version,
        **identity,
        "config_hash": digest(config),
        "input_count": len(rows),
        "outcomes": outcomes,
        "record_artifacts": record_artifacts,
        "output_manifest_checksum": digest(record_artifacts),
    }
    write_jsonl(directory / "documents.jsonl", records, immutable=True)
    write_json(directory / "manifest.json", content, immutable=True)
    write_jsonl(
        directory / "quarantine.jsonl",
        [row for row in outcomes if not row["training_ready"]],
        immutable=True,
    )
    if existing is None:
        write_json(directory / "run_metadata.json", {"created_at": utc_now()}, immutable=True)
    write_json(
        root / "manifests/latest.json",
        {"data_version": version, "relative_path": directory.relative_to(root).as_posix()},
    )
    return directory


def load_version(
    root: Path, version: str | None = None
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    from .manifest import read_jsonl, safe_path

    directory = (
        safe_path(root, f"processed/{version}")
        if version
        else safe_path(root, read_json(root / "manifests/latest.json")["relative_path"])
    )
    manifest = read_json(directory / "manifest.json")
    records = read_jsonl(directory / "documents.jsonl")
    if digest(manifest["record_artifacts"]) != manifest["output_manifest_checksum"]:
        raise ValueError("OUTPUT_MANIFEST_CHECKSUM_MISMATCH")
    expected = []
    for artifact in manifest["record_artifacts"]:
        path = safe_path(directory, artifact["relative_path"])
        if checksum(path) != artifact["sha256"]:
            raise ValueError("PROCESSED_CHECKSUM_MISMATCH")
        expected.append(read_json(path))
    if records != expected:
        raise ValueError("DOCUMENTS_JSONL_CHECKSUM_MISMATCH")
    for record in records:
        verify_raw(root, record["provenance"])
    return directory, records, manifest
