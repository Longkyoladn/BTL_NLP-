"""Render TV2 evidence with provenance and an actual tokenizer budget."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from schemas.contracts import EvidenceBundleV1Contract, FactItemV1

from .config import GeneratorConfig


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


@dataclass(frozen=True)
class RenderedEvidence:
    document_id: str
    source_text: str
    input_tokens: int
    sentence_ids: list[str]
    fact_ids: list[str]
    omitted_sentence_ids: list[str]
    omitted_fact_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_evidence(
    bundle: dict[str, Any],
    tokenizer: Tokenizer,
    config: GeneratorConfig,
    feedback: list[dict[str, Any]] | None = None,
) -> RenderedEvidence:
    """Keep complete sentence/fact records, counting prefix, metadata and special tokens."""
    validated = EvidenceBundleV1Contract.model_validate(bundle)
    sentences = sorted(validated.sentences, key=lambda s: s.source_order)
    sentences = [s for s in sentences if s.text.strip()]
    if validated.status != "OK" or not sentences:
        raise ValueError("NO_EVIDENCE: generator requires at least one non-empty source sentence")
    ids = [s.sentence_id for s in sentences]
    if len(set(ids)) != len(ids) or any(s.document_id != validated.document_id for s in sentences):
        raise ValueError("Evidence sentence IDs must be unique and belong to the bundle document")

    metadata = {
        key: bundle[key]
        for key in ("document_id", "company_id", "period_end", "report_type")
        if key in bundle
    }
    lines = [config.task_prefix, "[document] " + _json(metadata)]
    if feedback:
        # Only TV4 failure descriptions are carried into the retry, not replacement numbers.
        lines.append("[verifier_feedback] " + _json(feedback))

    def count(parts: list[str]) -> int:
        return len(tokenizer.encode("\n".join(parts), add_special_tokens=True))

    if count(lines) > config.max_input_tokens:
        raise ValueError("Input budget cannot fit task prefix, metadata and verifier feedback")

    kept_sentences: list[str] = []
    omitted_sentences: list[str] = []
    omitted_facts: list[str] = []
    kept_facts: list[str] = []

    def sentence_line(sentence: Any) -> str:
        return "[sentence] " + _json(
            {
                "sentence_id": sentence.sentence_id,
                "page": sentence.page,
                "source_order": sentence.source_order,
                "text": sentence.text,
            }
        )

    # Reserve one source sentence before filling space with table facts.
    first = next(
        (s for s in sentences if count([*lines, sentence_line(s)]) <= config.max_input_tokens),
        None,
    )
    if first is None:
        raise ValueError("Input budget cannot fit any complete evidence sentence")
    lines.append(sentence_line(first))
    kept_sentences.append(first.sentence_id)
    seen_facts: set[str] = set()
    for raw_fact in validated.facts:
        fact_id = str(raw_fact.get("fact_id", ""))
        if not fact_id or fact_id in seen_facts:
            raise ValueError("Evidence fact IDs must be non-empty and unique")
        seen_facts.add(fact_id)
        if raw_fact.get("document_id") not in (None, validated.document_id):
            raise ValueError("Evidence fact belongs to a different document")
        # TV1 candidates with unknown metric/unit/period are not completed by guessing.
        fields = (
            raw_fact.get("metric"),
            raw_fact.get("value", raw_fact.get("normalized_value")),
            raw_fact.get("unit", raw_fact.get("normalized_unit")),
            raw_fact.get("period"),
            raw_fact.get("evidence_ids"),
        )
        if any(value is None or value == "" or value == [] for value in fields):
            omitted_facts.append(fact_id)
            continue
        fact = FactItemV1.model_validate(raw_fact)
        line = "[fact] " + _json(
            fact.model_dump(
                mode="json",
                include={
                    "fact_id",
                    "metric",
                    "value",
                    "unit",
                    "period",
                    "report_type",
                    "evidence_ids",
                    "page",
                    "formula",
                },
                exclude_none=True,
            )
        )
        if count([*lines, line]) <= config.max_input_tokens:
            lines.append(line)
            kept_facts.append(fact_id)
        else:
            omitted_facts.append(fact_id)

    for sentence in sentences:
        if sentence.sentence_id == first.sentence_id:
            continue
        line = sentence_line(sentence)
        if count([*lines, line]) <= config.max_input_tokens:
            lines.append(line)
            kept_sentences.append(sentence.sentence_id)
        else:
            omitted_sentences.append(sentence.sentence_id)

    return RenderedEvidence(
        document_id=validated.document_id,
        source_text="\n".join(lines),
        input_tokens=count(lines),
        sentence_ids=kept_sentences,
        fact_ids=kept_facts,
        omitted_sentence_ids=omitted_sentences,
        omitted_fact_ids=omitted_facts,
    )
