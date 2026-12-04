"""Build the provisional TV2 EvidenceBundleV1 for review."""

from .records import JsonObject


def build_evidence_bundle(
    document: JsonObject,
    sentences: list[JsonObject],
    *,
    method: str,
    tokens_used: int,
) -> JsonObject:
    document_id = document["document_id"]
    selected_ids = {sentence["sentence_id"] for sentence in sentences}
    page_metadata = {
        page["page"]: {"page_provenance": page["page_provenance"]}
        for page in document["pages"]
        if "page_provenance" in page
    }

    # A shared page does not link a cell to a sentence. Include facts only when
    # all their original evidence IDs are present among the selected sentences.
    facts = [
        fact for fact in document.get("facts", []) if set(fact["evidence_ids"]) <= selected_ids
    ]
    return {
        "schema_version": "1",
        "contract_status": "proposal_tv2",
        "document_id": document_id,
        "status": "OK" if sentences else "NO_EVIDENCE",
        "method": method,
        "tokens_used": tokens_used,
        "sentences": [
            {"document_id": document_id, **page_metadata.get(sentence["page"], {}), **sentence}
            for sentence in sentences
        ],
        "facts": facts,
        **{
            field: document[field]
            for field in (
                "company_id",
                "report_type",
                "period_end",
                "source_url",
                "data_version",
                "provenance",
            )
            if field in document
        },
    }
