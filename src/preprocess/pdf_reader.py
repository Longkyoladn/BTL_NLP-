"""Read pages independently, retaining native text even when OCR is attempted."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from .ocr import OCRUnavailable, ocr_page
from .table_extractor import extract_tables
from .text_normalizer import normalize_text, quality_warnings


def read_pdf(path: Path | BytesIO, config: dict[str, Any]) -> list[dict[str, Any]]:
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) > config.get("max_pages", 300):
            raise ValueError("PDF_PAGE_LIMIT")
        for number, page in enumerate(pdf.pages, 1):
            native, tables, warnings = "", [], []
            ocr_metadata: dict[str, Any] = {}
            method = "pdfplumber_text"
            try:
                native = page.extract_text() or ""
            except Exception as error:  # PDF libraries expose heterogeneous page errors.
                warnings.append(f"TEXT_EXTRACTION_FAILED:{type(error).__name__}")
            text = native
            suspect = quality_warnings(
                normalize_text(native),
                config.get("min_text_chars", 30),
                config.get("max_bad_ratio", 0.02),
            )
            if suspect:
                warnings.extend(suspect)
                if config.get("ocr_enabled", True):
                    try:
                        ocr_metadata = ocr_page(
                            page,
                            languages=config.get("ocr_languages", "vie+eng"),
                            dpi=config.get("ocr_dpi", 200),
                            timeout=config.get("ocr_timeout", 60),
                        )
                        candidate = ocr_metadata.pop("text")
                        if quality_warnings(
                            normalize_text(candidate), config.get("min_text_chars", 30)
                        ):
                            warnings.append("OCR_LOW_QUALITY")
                        else:
                            text, method, suspect = candidate, "tesseract", []
                    except OCRUnavailable as error:
                        warnings.append(str(error))
                else:
                    warnings.append("OCR_DISABLED")
            try:
                tables = extract_tables(page)
            except Exception as error:
                warnings.append(f"TABLE_EXTRACTION_FAILED:{type(error).__name__}")
            pages.append(
                {
                    "page": number,
                    "raw_text": text,
                    "native_text": native,
                    "extraction_method": method,
                    "status": "needs_review" if suspect else "success",
                    "quality_warnings": warnings,
                    "tables": tables,
                    **ocr_metadata,
                }
            )
    return pages
