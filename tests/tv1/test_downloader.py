from __future__ import annotations

import io
import urllib.error
import urllib.request
from email.message import Message
from unittest.mock import Mock

import pytest

from src.data.downloader import Downloader, RestrictedRedirect, retry_delay
from src.data.manifest import read_jsonl


class Response(io.BytesIO):
    def __init__(
        self, content=b"%PDF-1.4\nsynthetic", kind="application/pdf", status=200, declared=None
    ):
        super().__init__(content)
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = kind
        self.headers["Content-Length"] = str(declared if declared is not None else len(content))


def setup_opener(monkeypatch, responses):
    opener = Mock()
    opener.open.side_effect = [Response(b"User-agent: *\nAllow: /\n", "text/plain"), *responses]
    monkeypatch.setattr("src.data.downloader.urllib.request.build_opener", lambda _: opener)
    monkeypatch.setattr("src.data.downloader.time.sleep", lambda _: None)
    return opener


def test_download_and_resume(tmp_path, source, metadata, monkeypatch):
    opener = setup_opener(monkeypatch, [Response()])
    downloader = Downloader(tmp_path, interval=0)
    row = downloader.download(dict(metadata, format="pdf"), source)
    assert row["file_size_bytes"] > 0
    assert opener.open.call_count == 2
    resumed = downloader.download(
        dict(metadata, format="pdf", expected_sha256=row["sha256"]), source
    )
    assert resumed["sha256"] == row["sha256"]
    assert opener.open.call_count == 2


@pytest.mark.parametrize(
    "response",
    [
        Response(b"<html>login</html>", "text/html"),
        Response(b"not PDF"),
        Response(b"%PDF-small", declared=100),
        Response(status=206),
    ],
)
def test_invalid_response(tmp_path, source, metadata, monkeypatch, response):
    setup_opener(monkeypatch, [response])
    with pytest.raises(ValueError):
        Downloader(tmp_path, interval=0).download(dict(metadata, format="pdf"), source)
    assert read_jsonl(tmp_path / "manifests/download_failures.jsonl")
    assert not list((tmp_path / "raw").glob("*"))


def test_retry_rate_limit_and_timeout(tmp_path, source, metadata, monkeypatch):
    headers = Message()
    headers["Retry-After"] = "0"
    error = urllib.error.HTTPError(metadata["source_url"], 429, "limited", headers, None)
    opener = setup_opener(monkeypatch, [error, TimeoutError("timeout"), Response()])
    row = Downloader(tmp_path, retries=2, interval=0).download(dict(metadata, format="pdf"), source)
    assert row["download_status"] == "success"
    assert opener.open.call_count == 4
    assert retry_delay("0", 1, 120) == 0
    assert retry_delay("nonsense", 1, 120) == 1
    assert retry_delay("Tue, 01 Jan 2000 00:00:00 GMT", 1, 120) == 0
    with pytest.raises(TimeoutError):
        retry_delay("1000", 1, 120)


def test_failed_retry_and_robots(tmp_path, source, metadata, monkeypatch):
    opener = setup_opener(monkeypatch, [TimeoutError("timeout")] * 2)
    with pytest.raises(TimeoutError):
        Downloader(tmp_path, retries=1, interval=0).download(dict(metadata, format="pdf"), source)
    assert opener.open.call_count == 3
    opener = Mock()
    opener.open.return_value = Response(b"User-agent: *\nDisallow: /\n", "text/plain")
    monkeypatch.setattr("src.data.downloader.urllib.request.build_opener", lambda _: opener)
    with pytest.raises(PermissionError, match="robots"):
        Downloader(tmp_path, interval=0).download(metadata, source)


def test_sizes_checksum_and_bad_source(tmp_path, source, metadata, monkeypatch):
    setup_opener(monkeypatch, [Response()])
    with pytest.raises(ValueError, match="Oversized"):
        Downloader(tmp_path, interval=0, max_bytes=2).download(metadata, source)
    setup_opener(monkeypatch, [Response()])
    with pytest.raises(ValueError, match="CHECKSUM"):
        Downloader(tmp_path, interval=0).download(dict(metadata, expected_sha256="0" * 64), source)
    with pytest.raises(PermissionError):
        Downloader(tmp_path).download(metadata, dict(source, use_status="pending"))
    with pytest.raises(ValueError):
        Downloader(tmp_path, retries=-1)


def test_redirect_scope(source):
    handler = RestrictedRedirect(source)
    request = urllib.request.Request("https://example.invalid/original")
    assert handler.redirect_request(
        request, None, 302, "redirect", {}, "https://example.invalid/new"
    )
    with pytest.raises(PermissionError):
        handler.redirect_request(
            request, None, 302, "redirect", {}, "https://unapproved.invalid/new"
        )
    handler.source["allowed_hosts"].append("other.invalid")
    with pytest.raises(PermissionError, match="Cross-host"):
        handler.redirect_request(request, None, 302, "redirect", {}, "https://other.invalid/new")


def test_huggingface_scoped_redirect_and_robots_callback():
    source = {
        "source_id": "synthetic_hf",
        "use_status": "approved",
        "approval_reference": "synthetic",
        "terms_url": "https://example.invalid/terms",
        "accessed_at": "2026-12-01",
        "allowed_hosts": ["huggingface.co"],
        "allowed_redirect_hosts": ["us.aws.cdn.hf.co"],
        "allowed_url_path_prefix": "/datasets/owner/repo/resolve/rev/financial_statements/",
    }
    check = Mock()
    handler = RestrictedRedirect(source, check)
    request = urllib.request.Request(
        "https://huggingface.co/datasets/owner/repo/resolve/rev/financial_statements/doc.txt"
    )
    cache = "https://huggingface.co/api/resolve-cache/datasets/owner/repo/rev/financial_statements%2Fdoc.txt"
    assert handler.redirect_request(request, None, 307, "cache", {}, cache)
    check.assert_called_with(cache)
    assert handler.redirect_request(
        request, None, 302, "cdn", {}, "https://us.aws.cdn.hf.co/object"
    )
    with pytest.raises(PermissionError):
        handler.redirect_request(
            request,
            None,
            302,
            "bad",
            {},
            "https://huggingface.co/api/resolve-cache/datasets/owner/repo/rev/questions/doc.txt",
        )
