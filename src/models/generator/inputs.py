"""Render TV2 evidence with provenance and an actual tokenizer budget."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from schemas.contracts import EvidenceBundleV1Contract, FactItemV1

from .config import GeneratorConfig

METRIC_VI: dict[str, str] = {
    "revenue": "Doanh thu thuần",
    "gross_profit": "Lợi nhuận gộp",
    "net_profit": "Lợi nhuận sau thuế",
    "gross_margin": "Biên LNG",
    "net_margin": "Biên LNR",
    "total_assets": "Tổng tài sản",
    "current_assets": "TS ngắn hạn",
    "total_liabilities": "Tổng nợ phải trả",
    "current_liabilities": "Nợ ngắn hạn",
    "total_debt": "Tổng nợ vay",
    "short_term_debt": "Vay ngắn hạn",
    "long_term_debt": "Vay dài hạn",
    "equity": "VCSH",
    "cfo": "Dòng tiền KD",
    "cfi": "Dòng tiền ĐT",
    "cff": "Dòng tiền TC",
    "closing_cash": "Tiền cuối kỳ",
    "inventory": "Hàng tồn kho",
    "receivables": "Phải thu",
    "receivables_short": "Phải thu NH",
    "receivables_long": "Phải thu DH",
    "interest_expense": "Chi phí lãi vay",
    "debt_to_equity": "Nợ vay/VCSH",
    "current_ratio": "TT hiện hành",
}
METRIC_PRIORITY: dict[str, int] = {metric: idx for idx, metric in enumerate(METRIC_VI)}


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


def _format_value(value: Any, unit: str) -> str:
    if unit == "VND":
        return f"{value} VND"
    if unit == "percent":
        return f"{value}%"
    return f"{value} {unit}"


def render_evidence(
    bundle: dict[str, Any],
    tokenizer: Tokenizer,
    config: GeneratorConfig,
    feedback: list[dict[str, Any]] | None = None,
) -> RenderedEvidence:
    """Keep complete sentence/fact records using compact grouped Vietnamese fact lines."""
    validated = EvidenceBundleV1Contract.model_validate(bundle)
    sentences = sorted(validated.sentences, key=lambda s: s.source_order)
    sentences = [s for s in sentences if s.text.strip()]
    if validated.status != "OK" or not sentences:
        raise ValueError("NO_EVIDENCE: generator requires at least one non-empty source sentence")
    ids = [s.sentence_id for s in sentences]
    if len(set(ids)) != len(ids) or any(s.document_id != validated.document_id for s in sentences):
        raise ValueError("Evidence sentence IDs must be unique and belong to the bundle document")

    scope = (
        "Hợp nhất"
        if bundle.get("report_type") == "consolidated"
        else str(bundle.get("report_type", ""))
    )
    header = (
        f"Tóm tắt BCTC | {bundle.get('company_id', '')} | "
        f"Kỳ: {bundle.get('period_end', '')} | Loại: {scope} | "
        f"Doc: {validated.document_id[:20]}"
    )
    lines = [header]
    if config.use_year_slots:
        from .slots import years

        lines.append(" ".join(k + " " + v for k, v in years(bundle).items()))
    if feedback:
        # Only TV4 failure descriptions are carried into the retry, not replacement numbers.
        lines.append("[verifier_feedback] " + _json(feedback))

    def count(parts: list[str]) -> int:
        return len(tokenizer.encode("\n".join(parts), add_special_tokens=True))

    if count(lines) > config.max_input_tokens:
        raise ValueError("Input budget cannot fit header and verifier feedback")

    def sentence_line(sentence: Any) -> str:
        text = sentence.text
        if config.use_year_slots and "</td>" in text:
            import re

            # Preserve row/column boundaries and cell contents, even in OCR fragments.
            text = re.sub(r"(?i)</td\s*>", " | ", text)
            text = re.sub(r"(?i)</tr\s*>", "\n", text)
            text = re.sub(r"(?i)</?(?:table|tbody|tr|td)\b[^>]*>", " ", text)
        return f"[{sentence.sentence_id}|tr.{sentence.page}] {text}"

    # Prioritize concise non-table sentences when reserving at least one source sentence,
    # preserving document source_order among non-table sentences.
    ordered_sentences = sorted(
        sentences,
        key=lambda s: (1 if "<table" in s.text else 0, s.source_order),
    )
    first = next(
        (
            s
            for s in ordered_sentences
            if count([*lines, "[Số liệu tài chính]", "[Ngữ cảnh nguồn]", sentence_line(s)])
            <= config.max_input_tokens
        ),
        None,
    )
    if first is None:
        raise ValueError("Input budget cannot fit any complete evidence sentence")

    # Validate all facts and group by base metric (pure inference-time priority; zero target leakage).
    seen_facts: set[str] = set()
    omitted_facts: list[str] = []
    by_base: dict[str, list[FactItemV1]] = {}
    for raw_fact in validated.facts:
        fact_id = str(raw_fact.get("fact_id", ""))
        if not fact_id or fact_id in seen_facts:
            raise ValueError("Evidence fact IDs must be non-empty and unique")
        seen_facts.add(fact_id)
        if raw_fact.get("document_id") not in (None, validated.document_id):
            raise ValueError("Evidence fact belongs to a different document")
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
        metric = fact.metric
        base = metric[:-4] if metric.endswith("_yoy") else metric
        by_base.setdefault(base, []).append(fact)

    kept_facts: list[str] = []
    kept_sentences: list[str] = [first.sentence_id]
    omitted_sentences: list[str] = []

    # Reserve space for the guaranteed first source sentence + section header.
    first_line = sentence_line(first)
    fact_lines: list[str] = ["[Số liệu tài chính]"]
    for base in sorted(by_base, key=lambda b: (METRIC_PRIORITY.get(b, 999), b)):
        flist = sorted(by_base[base], key=lambda x: (x.metric.endswith("_yoy"), x.period))
        parts = []
        pages = sorted({str(x.page) for x in flist if x.page is not None})
        for item in flist:
            tag = "YoY" if item.metric.endswith("_yoy") else item.period[:4]
            if config.use_fact_slots and item.unit in {
                "VND",
                "million_VND",
                "billion_VND",
                "thousand_VND",
                "percent",
            }:
                from .slots import display, token_for

                slot = token_for(item.metric, item.period, str(bundle.get("period_end", ""))[:4])
                # V3 header defines the two periods. Retain literal dates for untagged facts.
                prefix = slot if config.use_year_slots and slot else f"{tag}:{slot}"
                parts.append(f"{prefix} {display(item.value, item.unit)}")
            else:
                parts.append(f"{tag}:{_format_value(item.value, item.unit)}")
        pg = f" (tr.{','.join(pages)})" if pages and not config.use_year_slots else ""
        line = f"- {METRIC_VI.get(base, base)}{pg}: " + "; ".join(parts)
        candidate_lines = [*lines, *fact_lines, line, "[Ngữ cảnh nguồn]", first_line]
        if count(candidate_lines) <= config.max_input_tokens:
            fact_lines.append(line)
            kept_facts.extend(item.fact_id for item in flist)
        else:
            omitted_facts.extend(item.fact_id for item in flist)

    lines.extend(fact_lines)
    lines.extend(["[Ngữ cảnh nguồn]", first_line])

    for sentence in ordered_sentences:
        if sentence.sentence_id == first.sentence_id:
            continue
        line = sentence_line(sentence)
        if count([*lines, line]) <= config.max_input_tokens:
            lines.append(line)
            kept_sentences.append(sentence.sentence_id)
        else:
            omitted_sentences.append(sentence.sentence_id)

    input_tokens = count(lines)
    if input_tokens > config.max_input_tokens:
        raise ValueError("Input budget cannot fit rendered evidence within max_input_tokens")

    return RenderedEvidence(
        document_id=validated.document_id,
        source_text="\n".join(lines),
        input_tokens=input_tokens,
        sentence_ids=kept_sentences,
        fact_ids=kept_facts,
        omitted_sentence_ids=omitted_sentences,
        omitted_fact_ids=omitted_facts,
    )
