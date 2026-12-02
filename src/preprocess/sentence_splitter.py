"""Stable sentence/paragraph spans in normalized page Unicode code points."""

from __future__ import annotations

import re
from typing import Any

ABBREVIATIONS = {"tp.", "ts.", "ths.", "pgs.", "gs.", "mr.", "mrs.", "dr.", "stt."}


def split_sentences(
    text: str, document_id: str, page: int, section: str, source_order: int = 0
) -> list[dict[str, Any]]:
    boundaries = []
    for match in re.finditer(r"[.!?]+(?=\s|$)|\n\s*\n", text):
        end = match.end()
        prefix = text[:end].lower().split()
        if prefix and prefix[-1] in ABBREVIATIONS:
            continue
        boundaries.append(end)
    result: list[dict[str, Any]] = []
    start = 0
    for end in sorted({*boundaries, len(text)}):
        fragment = text[start:end]
        left = start + len(fragment) - len(fragment.lstrip())
        right = end - len(fragment) + len(fragment.rstrip())
        if right > left:
            result.append(
                {
                    "sentence_id": f"p{page}-s{len(result) + 1}",
                    "document_id": document_id,
                    "page": page,
                    "text": text[left:right],
                    "source_order": source_order + len(result),
                    "source_span": [left, right],
                    "span_coordinate": "normalized_page_unicode_codepoints",
                    "section_type": section,
                    "bbox": None,
                }
            )
        start = end
    return result
