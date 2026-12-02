"""Import immutable local PDF/TXT/structured JSON with verified provenance."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .manifest import (
    append_event,
    atomic_write,
    checksum,
    read_jsonl,
    safe_path,
    utc_now,
)
from .source_registry import authorize

FORMATS = {".pdf": "pdf", ".txt": "text", ".json": "extracted_json"}


def import_file(
    path: Path,
    metadata: dict[str, Any],
    source: dict[str, Any],
    root: Path,
    *,
    max_bytes: int = 50_000_000,
) -> dict[str, Any]:
    """Content-addressed raw storage. Multiple source aliases remain in history."""
    authorize(source, metadata.get("source_url"))
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise ValueError("Supported input formats: .pdf, .txt, .json")
    if source.get("allowed_formats") and FORMATS[suffix] not in source["allowed_formats"]:
        raise PermissionError("File format is outside approved source scope")
    if not 0 < path.stat().st_size <= max_bytes:
        raise ValueError("Empty or oversized input")
    content = path.read_bytes()
    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")
    sha = hashlib.sha256(content).hexdigest()
    existing = current_manifest(root)
    same_source = [row for row in existing if row["source_id"] == source["source_id"]]
    if (
        source.get("max_documents") is not None
        and len(same_source) >= source["max_documents"]
        and not any(row["sha256"] == sha for row in same_source)
    ):
        raise PermissionError("Source approval document cap reached")
    metadata = dict(metadata)
    if metadata.get("metadata_parser") == "vifinqa_period_evidence_v1":
        text = content.decode("utf-8-sig", errors="strict")
        year = str(metadata["report_year_candidate"])
        pattern = rf"31\s*(?:[/.-]\s*12\s*[/.-]|tháng\s+12\s+năm\s+)\s*{re.escape(year)}"
        evidence = re.search(pattern, text[:30000], re.I)
        if evidence:
            metadata.update(
                period_end=f"{year}-12-31",
                period_end_evidence={
                    "raw_file_span": list(evidence.span()),
                    "text": evidence.group(),
                    "status": "source_date_string_matched_report_year",
                },
            )
    relative = f"raw/{sha}{suffix}"
    raw = safe_path(root, relative)
    atomic_write(raw, content, immutable=True)
    row = {
        **metadata,
        "document_id": f"sha256:{sha}",
        "sha256": sha,
        "source_id": source["source_id"],
        "source_url": metadata.get("source_url", source.get("url")),
        "source_revision": source.get("revision"),
        "source_license": source.get("license"),
        "approval_reference": source["approval_reference"],
        "downloaded_at": utc_now(),
        "source_terms_url": source.get("terms_url"),
        "source_attribution": source.get("attribution"),
        "original_filename": path.name,
        "relative_path": relative,
        "format": FORMATS[suffix],
        "file_size_bytes": len(content),
        "download_status": "success",
    }
    append_event(root / "manifests/acquisition_events.jsonl", row)
    return row


def current_manifest(root: Path) -> list[dict[str, Any]]:
    """One processing task per raw identity; ambiguous metadata fails closed."""
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(root / "manifests/acquisition_events.jsonl"):
        if row.get("download_status") != "success":
            continue
        identifier = row["document_id"]
        previous = rows.get(identifier)
        if previous:
            for key in ("company_id", "period_end", "report_type"):
                if previous.get(key) != row.get(key):
                    raise ValueError(f"Conflicting metadata for raw identity: {identifier} ({key})")
        else:
            rows[identifier] = row
    return sorted(rows.values(), key=lambda row: row["document_id"])


def verify_raw(root: Path, row: dict[str, Any]) -> Path:
    path = safe_path(root, row["relative_path"])
    if not path.is_file() or checksum(path) != row["sha256"]:
        raise ValueError("RAW_CHECKSUM_MISMATCH")
    return path
