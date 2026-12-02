"""Explicit source authorization, plus metadata-only Hugging Face audit."""

from __future__ import annotations

import json
import urllib.request
from typing import Any
from urllib.parse import unquote, urlsplit


def authorize(source: dict[str, Any], url: str | None = None) -> None:
    """Public availability alone does not authorize corpus acquisition."""
    if source.get("use_status") != "approved" or not source.get("approval_reference"):
        raise PermissionError(f"Source {source.get('source_id')} needs documented use approval")
    if not source.get("terms_url") or not source.get("accessed_at"):
        raise PermissionError("Source terms and access date are required")
    if url:
        parts = urlsplit(url)
        if ".." in unquote(parts.path).split("/"):
            raise ValueError("URL path traversal is not permitted")
        if (
            parts.scheme != "https"
            or parts.username
            or parts.password
            or parts.port not in (None, 443)
        ):
            raise ValueError("Only public HTTPS source URLs are accepted")
        if parts.hostname not in source.get("allowed_hosts", []):
            raise PermissionError("URL host is outside source allowlist")
        prefix = source.get("allowed_url_path_prefix")
        if prefix and not parts.path.startswith(prefix):
            raise PermissionError("URL is outside approved content scope")


def audit_huggingface(repo: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch repository metadata only; file counts are not verified report counts."""
    if len(repo.split("/")) != 2 or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_/" for c in repo
    ):
        raise ValueError("Invalid dataset repository name")
    url = f"https://huggingface.co/api/datasets/{repo}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.load(response)
    files = [item["rfilename"] for item in payload.get("siblings", [])]
    texts = [
        name for name in files if name.startswith("financial_statements/") and name.endswith(".txt")
    ]
    return {
        "repo": repo,
        "url": url,
        "revision": payload["sha"],
        "license": payload.get("cardData", {}).get("license"),
        "file_count": len(files),
        "report_text_file_count": len(texts),
        "company_directory_count": len({name.split("/")[1] for name in texts}),
        "pdf_file_count": sum(name.lower().endswith(".pdf") for name in files),
        "sample_paths": texts[:2] if texts else files[:10],
        "use_status": "pending",
        "quality_measured": False,
    }
