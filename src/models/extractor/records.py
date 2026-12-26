"""Read the parts of DocumentRecordV1 that the extractor consumes."""

import json
from pathlib import Path
from typing import Any

from src.data.manifest import digest

JsonObject = dict[str, Any]
NORMALIZED_SPAN = "normalized_page_unicode_codepoints"


def source_fingerprint(record: JsonObject) -> str:
    """Identify the source independently of the downstream annotation labels."""
    return digest(
        {
            key: value
            for key, value in record.items()
            if key not in {"gold_extractive_ids", "gold_summary", "annotation_status"}
        }
    )


def load_document(path: Path) -> JsonObject:
    record = json.loads(path.read_text(encoding="utf-8"))
    return validate_document(record)


def validate_document(record: Any) -> JsonObject:
    """Check identity, source order and provenance without requiring training labels."""
    if not isinstance(record, dict) or record.get("schema_version") != "1":
        raise ValueError("Expected a DocumentRecordV1 object with schema_version '1'")
    document_id = record.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")

    page_text: dict[int, str] = {}
    for page in _objects(record.get("pages"), "pages"):
        number = page.get("page")
        if type(number) is not int or number < 1 or number in page_text:
            raise ValueError("Page numbers must be positive and unique")
        if page.get("document_id", document_id) != document_id:
            raise ValueError(f"Page {number} belongs to another document")
        if not isinstance(page.get("text"), str):
            raise ValueError(f"Page {number} must have string text")
        page_text[number] = page["text"]

    sentence_ids: set[str] = set()
    orders: set[int] = set()
    for sentence in _objects(record.get("sentences"), "sentences"):
        sentence_id = sentence.get("sentence_id")
        if (
            not isinstance(sentence_id, str)
            or not sentence_id.strip()
            or sentence_id in sentence_ids
        ):
            raise ValueError("sentence_id must be non-empty and unique within the document")
        sentence_ids.add(sentence_id)
        order = sentence.get("source_order")
        if type(order) is not int or order < 0 or order in orders:
            raise ValueError("source_order must be a unique non-negative integer")
        orders.add(order)
        page_number = sentence.get("page")
        if type(page_number) is not int or page_number not in page_text:
            raise ValueError(f"{sentence_id} refers to an unknown page")
        if sentence.get("document_id", document_id) != document_id:
            raise ValueError(f"{sentence_id} belongs to another document")
        text = sentence.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{sentence_id} must have string text")
        coordinate = sentence.get("span_coordinate")
        if coordinate == NORMALIZED_SPAN or (coordinate is None and "source_span" in sentence):
            span = sentence.get("source_span")
            source = page_text[page_number]
            if (
                not isinstance(span, list)
                or len(span) != 2
                or any(type(offset) is not int for offset in span)
                or not 0 <= span[0] < span[1] <= len(source)
                or source[span[0] : span[1]] != text
            ):
                raise ValueError(f"{sentence_id} has an inconsistent normalized source_span")

    for fact in _objects(record.get("facts", []), "facts"):
        refs = fact.get("evidence_ids")
        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
        ):
            raise ValueError("facts.evidence_ids must be a non-empty list of evidence IDs")
        if fact.get("document_id", document_id) != document_id:
            raise ValueError("Fact belongs to another document")
    return record


def _objects(value: Any, field: str) -> list[JsonObject]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{field} must be a list of objects")
    return value
