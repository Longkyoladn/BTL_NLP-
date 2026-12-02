"""TV1 producer proposal, pending shared-contract approval by TV5."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DocumentRecordV1:
    document_id: str
    company_id: str | None
    exchange: str | None
    index_group: str | None
    sector_type: str | None
    report_type: str | None
    period_end: str | None
    source_url: str | None
    provenance: dict[str, Any]
    pages: list[dict[str, Any]]
    sentences: list[dict[str, Any]]
    tables: list[dict[str, Any]]
    schema_version: str = "1"
    contract_status: str = "proposal_tv1"
    facts: list[dict[str, Any]] = field(default_factory=list)
    gold_extractive_ids: list[str] = field(default_factory=list)
    gold_summary: None = None
    annotation_status: str = "unlabeled"
    processing_status: str = "success"
    quality_warnings: list[str] = field(default_factory=list)
    training_ready: bool = False
    corpus_status: str = "pending"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
