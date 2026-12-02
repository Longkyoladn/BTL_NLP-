"""Local Tesseract adapter: bounded per-page subprocess, explicit missing engine."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class OCRUnavailable(RuntimeError):
    """The requested page could not be OCRed locally."""


def ocr_page(
    page: Any,
    *,
    languages: str = "vie+eng",
    dpi: int = 200,
    timeout: int = 60,
    executable: str = "tesseract",
    max_pixels: int = 25_000_000,
) -> dict[str, Any]:
    if not 72 <= dpi <= 400 or timeout <= 0:
        raise ValueError("Invalid OCR resource limits")
    engine = shutil.which(executable)
    if not engine:
        raise OCRUnavailable("OCR_ENGINE_MISSING")
    pixels = (float(page.width) * dpi / 72) * (float(page.height) * dpi / 72)
    if pixels > max_pixels:
        raise OCRUnavailable("OCR_PIXEL_LIMIT")
    try:
        version = subprocess.run(
            [engine, "--version"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.splitlines()[0]
        with tempfile.TemporaryDirectory(prefix="tv1-ocr-") as directory:
            image = Path(directory) / "page.png"
            page.to_image(resolution=dpi).save(image)
            result = subprocess.run(
                [engine, str(image), "stdout", "-l", languages, "tsv"],
                capture_output=True,
                encoding="utf-8",
                timeout=timeout,
                check=True,
            )
        rows = list(csv.DictReader(io.StringIO(result.stdout), delimiter="\t"))
        words = [r for r in rows if r.get("text", "").strip() and float(r.get("conf", "-1")) >= 0]
        lines: dict[tuple[str, ...], list[str]] = {}
        for word in words:
            key = tuple(word[k] for k in ("block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append(word["text"])
        return {
            "text": "\n".join(" ".join(line) for line in lines.values()),
            "ocr_confidence": sum(float(w["conf"]) for w in words) / len(words) if words else None,
            "ocr_engine": version,
            "ocr_languages": languages,
            "ocr_dpi": dpi,
        }
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        raise OCRUnavailable(f"OCR_FAILED:{type(error).__name__}") from error
