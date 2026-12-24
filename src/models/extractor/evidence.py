"""Build EvidenceBundleV1 compatible with TV2 unit tests and shared V1 contracts."""

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from schemas.contracts import (
    FactItemV1,
    UnitTypeV1,
    normalize_report_scope,
    normalize_unit_v1,
    select_bundle_facts,
)

from .bartpho import BartphoCounter
from .records import JsonObject
from .selection import count_whitespace_tokens, select_sentences

FactPolicy = Literal["raw", "canonical_fact_sheet"]
_YOY_METRICS = ("revenue", "gross_profit", "net_profit", "inventory", "receivables")
_MARGIN_PAIRS = (("gross_profit", "gross_margin"), ("net_profit", "net_margin"))


def canonical_source_facts(document: JsonObject) -> list[JsonObject]:
    """Build deterministic, zero-target-leakage FactItemV1 entries from source tables only."""
    from src.data.corpus_v2 import fact_sheet

    if not document.get("tables"):
        return []
    sheet = fact_sheet(document)
    facts: list[JsonObject] = []
    by_metric_year: dict[tuple[str, int], tuple[Decimal, str, str, int | None]] = {}
    scope = normalize_report_scope(str(document.get("report_type") or "consolidated"))
    document_id = document["document_id"]

    for item in sheet["facts"]:
        if item.get("status") != "normalized_candidate" or not item.get("metric"):
            continue
        unit_v1 = normalize_unit_v1(str(item["unit"]))
        if unit_v1 is None:
            continue
        try:
            validated = FactItemV1(
                fact_id=f"fs-{item['cell_id']}",
                metric=str(item["metric"]),
                value=Decimal(str(item["normalized_value"])),
                unit=unit_v1,
                period=str(item["period"]),
                report_type=scope,
                evidence_ids=[str(item["cell_id"])],
                document_id=document_id,
                page=item.get("page"),
                status="normalized_candidate",
            )
        except Exception:
            continue
        facts.append(validated.model_dump(mode="json"))
        period_str = str(validated.period)
        year_str = period_str[:-3] if period_str.endswith("-FY") else period_str
        if len(year_str) == 4 and year_str.isdigit():
            key = (validated.metric, int(year_str))
            if key not in by_metric_year:
                by_metric_year[key] = (
                    validated.value,
                    validated.unit.value,
                    str(item["cell_id"]),
                    validated.page,
                )

    # Deterministic Decimal YoY (%) across consecutive source years with identical units
    for metric in _YOY_METRICS:
        years = sorted(y for m, y in by_metric_year if m == metric)
        for year in years:
            if (metric, year - 1) not in by_metric_year:
                continue
            cur_val, cur_unit, cur_cid, cur_page = by_metric_year[metric, year]
            prev_val, prev_unit, prev_cid, _ = by_metric_year[metric, year - 1]
            if cur_unit != prev_unit or prev_val == 0:
                continue
            pct = ((cur_val - prev_val) / abs(prev_val) * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            derived = FactItemV1(
                fact_id=f"fs-{metric}_yoy-{year}",
                metric=f"{metric}_yoy",
                value=pct,
                unit=UnitTypeV1.PERCENT,
                period=f"{year}-FY",
                report_type=scope,
                evidence_ids=[cur_cid, prev_cid],
                document_id=document_id,
                page=cur_page,
                formula=f"({metric}_{year} - {metric}_{year - 1}) / |{metric}_{year - 1}| * 100",
                status="normalized_candidate",
            )
            facts.append(derived.model_dump(mode="json"))

    # Deterministic Decimal margins (%) for years with both numerator and revenue in same unit
    for num_metric, margin_metric in _MARGIN_PAIRS:
        for year in sorted(y for m, y in by_metric_year if m == num_metric):
            if ("revenue", year) not in by_metric_year:
                continue
            num_val, num_unit, num_cid, num_page = by_metric_year[num_metric, year]
            rev_val, rev_unit, rev_cid, _ = by_metric_year["revenue", year]
            if num_unit != rev_unit or rev_val == 0:
                continue
            pct = (num_val / rev_val * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            derived = FactItemV1(
                fact_id=f"fs-{margin_metric}-{year}",
                metric=margin_metric,
                value=pct,
                unit=UnitTypeV1.PERCENT,
                period=f"{year}-FY",
                report_type=scope,
                evidence_ids=[num_cid, rev_cid],
                document_id=document_id,
                page=num_page,
                formula=f"{num_metric}_{year} / revenue_{year} * 100",
                status="normalized_candidate",
            )
            facts.append(derived.model_dump(mode="json"))

    return facts


def extract_ranked(
    document: JsonObject,
    scores: dict[str, float],
    *,
    method: str,
    top_k: int,
    token_budget: int,
    counter: BartphoCounter | None,
    min_salience: float = 0.0,
    include_page_table_facts: bool | None = None,
    section_bonus: float = 0.0,
    fact_policy: FactPolicy = "raw",
) -> JsonObject:
    if fact_policy not in ("raw", "canonical_fact_sheet"):
        raise ValueError("fact_policy must be raw or canonical_fact_sheet")
    chosen, used = select_sentences(
        document["sentences"],
        scores,
        top_k=top_k,
        token_budget=token_budget,
        min_salience=min_salience,
        count_tokens=counter or count_whitespace_tokens,
        section_bonus=section_bonus,
    )
    bundle = build_evidence_bundle(
        document,
        chosen,
        method=method,
        tokens_used=used,
        include_page_table_facts=(
            counter is not None if include_page_table_facts is None else include_page_table_facts
        ),
    )
    if fact_policy == "canonical_fact_sheet" and bundle["status"] == "OK":
        bundle["facts"] = canonical_source_facts(document)
        bundle["fact_policy"] = fact_policy
    if counter is not None:
        bundle["token_counter"] = counter.name
    return bundle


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
