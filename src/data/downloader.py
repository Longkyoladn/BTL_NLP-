"""Bounded HTTPS downloader with rate limiting, robots and immutable import."""

from __future__ import annotations

import email.utils
import logging
import tempfile
import time
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

from .dataset_importer import FORMATS, import_file
from .manifest import append_event, checksum
from .source_registry import authorize

LOGGER = logging.getLogger(__name__)
USER_AGENT = "TV1ResearchData/1.0"


def retry_delay(value: str | None, fallback: float, maximum: float) -> float:
    try:
        delay = float(value) if value else fallback
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(value or "")
            delay = (parsed - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            delay = fallback
    if delay > maximum:
        raise TimeoutError("Retry-After exceeds configured wait budget; resume later")
    return max(0.0, delay)


class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(
        self, source: dict[str, Any], check_redirect: Callable[[str], None] | None = None
    ) -> None:
        super().__init__()
        self.source = source
        self.check_redirect = check_redirect

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        destination = urlsplit(newurl)
        original = urlsplit(req.full_url)
        # HF's documented resolve route redirects to the same revision/file cache.
        decoded = unquote(destination.path)
        expected_cache = (
            unquote(original.path)
            .replace("/datasets/", "/api/resolve-cache/datasets/", 1)
            .replace("/resolve/", "/", 1)
        )
        checked_source = dict(self.source)
        if destination.hostname == "huggingface.co" and decoded == expected_cache:
            checked_source["allowed_url_path_prefix"] = decoded
        cross_host = original.hostname != destination.hostname
        if (
            cross_host
            and original.hostname == "huggingface.co"
            and destination.hostname in self.source.get("allowed_redirect_hosts", [])
            and self.check_redirect
        ):
            authorize(self.source, req.full_url)
            checked_source["allowed_hosts"] = [destination.hostname]
            checked_source.pop("allowed_url_path_prefix", None)
        authorize(checked_source, destination._replace(path=decoded).geturl())
        if cross_host and not (
            destination.hostname in self.source.get("allowed_redirect_hosts", [])
            and self.check_redirect
        ):
            raise PermissionError("Cross-host redirect requires a separately audited source URL")
        if self.check_redirect:
            self.check_redirect(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Downloader:
    """One instance per serial batch; retries and robots requests share rate limit."""

    def __init__(
        self,
        root: Path,
        *,
        interval: float = 1.0,
        timeout: float = 30,
        retries: int = 3,
        max_bytes: int = 50_000_000,
        max_wait: float = 120,
    ) -> None:
        if interval < 0 or timeout <= 0 or retries < 0 or max_bytes < 1 or max_wait < 0:
            raise ValueError("Invalid download limits")
        self.root, self.interval, self.timeout = root, interval, timeout
        self.retries, self.max_bytes, self.max_wait = retries, max_bytes, max_wait
        self.last_request = 0.0
        self.robots: dict[str, urllib.robotparser.RobotFileParser] = {}

    def _open(self, opener: Any, url: str) -> Any:
        time.sleep(max(0.0, self.interval - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        return opener.open(
            urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=self.timeout
        )

    def _check_robots(self, opener: Any, url: str) -> None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            parser = urllib.robotparser.RobotFileParser()
            try:
                with self._open(opener, origin + "/robots.txt") as response:
                    content = response.read(1_000_001)
                    if len(content) > 1_000_000:
                        raise ValueError("Oversized robots policy")
                    parser.parse(content.decode("utf-8").splitlines())
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise PermissionError(
                        f"Robots policy unavailable: HTTP {error.code}"
                    ) from error
                parser.parse([])
            self.robots[origin] = parser
        parser = self.robots[origin]
        if not parser.can_fetch(USER_AGENT, url):
            raise PermissionError("Disallowed by robots.txt")
        self.interval = max(self.interval, float(parser.crawl_delay(USER_AGENT) or 0))

    def download(self, item: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
        """Download an explicitly listed item; do not discover or crawl links."""
        url = item["source_url"]
        try:
            authorize(source, url)
            expected = item.get("expected_sha256")
            if expected:
                for suffix in FORMATS:
                    path = self.root / "raw" / f"{expected}{suffix}"
                    if path.is_file() and checksum(path) == expected:
                        return import_file(path, item, source, self.root, max_bytes=self.max_bytes)
            suffix = "." + item.get("format", "pdf").replace("extracted_json", "json").replace(
                "text", "txt"
            )
            if suffix not in FORMATS:
                raise ValueError("Unsupported download format")

            def check_redirect(destination: str) -> None:
                self._check_robots(opener, destination)
                time.sleep(max(0.0, self.interval - (time.monotonic() - self.last_request)))
                self.last_request = time.monotonic()

            opener = urllib.request.build_opener(RestrictedRedirect(source, check_redirect))
            self._check_robots(opener, url)
            for attempt in range(self.retries + 1):
                try:
                    with self._open(opener, url) as response:
                        if response.status != 200:
                            raise ValueError(f"Unexpected HTTP status: {response.status}")
                        kind = response.headers.get_content_type()
                        allowed = (
                            {"application/pdf", "application/octet-stream"}
                            if suffix == ".pdf"
                            else {"text/plain", "application/json", "application/octet-stream"}
                        )
                        if kind not in allowed:
                            raise ValueError(f"Unexpected content type: {kind}")
                        length = response.headers.get("Content-Length")
                        if length and int(length) > self.max_bytes:
                            raise ValueError("Oversized download")
                        with tempfile.TemporaryDirectory(prefix="tv1-download-") as directory:
                            target = Path(directory) / ("document" + suffix)
                            total = 0
                            with target.open("wb") as stream:
                                while chunk := response.read(65536):
                                    total += len(chunk)
                                    if total > self.max_bytes:
                                        raise ValueError("Oversized download")
                                    stream.write(chunk)
                            if length and total != int(length):
                                raise ValueError("Truncated download")
                            if expected and checksum(target) != expected:
                                raise ValueError("DOWNLOAD_CHECKSUM_MISMATCH")
                            return import_file(
                                target, item, source, self.root, max_bytes=self.max_bytes
                            )
                except (urllib.error.URLError, TimeoutError, OSError) as error:
                    retryable = not isinstance(error, PermissionError) and (
                        not isinstance(error, urllib.error.HTTPError)
                        or error.code in {408, 429, 500, 502, 503, 504}
                    )
                    if not retryable or attempt == self.retries:
                        raise
                    header = (
                        error.headers.get("Retry-After")
                        if isinstance(error, urllib.error.HTTPError)
                        else None
                    )
                    delay = retry_delay(header, 2.0**attempt, self.max_wait)
                    LOGGER.warning("Download retry %s: %s", attempt + 1, type(error).__name__)
                    time.sleep(delay)
            raise RuntimeError("Download attempts exhausted")
        except (ValueError, OSError, urllib.error.URLError) as error:
            append_event(
                self.root / "manifests/download_failures.jsonl",
                {
                    "source_url": url,
                    "source_id": source.get("source_id"),
                    "download_status": "failed",
                    "error": str(error),
                },
            )
            raise
