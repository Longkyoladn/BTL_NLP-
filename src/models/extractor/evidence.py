"""Build EvidenceBundleV1 compatible with TV2 unit tests and shared V1 contracts."""

from schemas.contracts import select_bundle_facts

from .records import JsonObject


def build_evidence_bundle(
    document: JsonObject,
    sentences: list[JsonObject],
    *,
    method: str,
    tokens_used: int,
    include_page_table_facts: bool = False,
) -> JsonObject:
    document_id = document["document_id"]
    page_metadata = {
        page["page"]: {"page_provenance": page["page_provenance"]}
        for page in document["pages"]
        if "page_provenance" in page
    }

    # By default keep only sentence-linked facts (strict TV2 behavior);
    # pipeline integration enables include_page_table_facts=True to preserve TV1 table cell facts.
    facts = select_bundle_facts(
        document,
        sentences,
        include_page_table_facts=include_page_table_facts,
    )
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
