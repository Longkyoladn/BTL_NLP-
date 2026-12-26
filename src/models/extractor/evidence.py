"""Build EvidenceBundleV1 compatible with TV2 unit tests and shared V1 contracts."""

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from schemas.contracts import (
    FactItemV1,
    UnitTypeV1,
    normalize_period_v1,
    normalize_report_scope,
    normalize_unit_v1,
    select_bundle_facts,
)

from .bartpho import BartphoCounter
from .records import JsonObject
from .selection import count_whitespace_tokens, select_sentences

FactPolicy = Literal["raw", "canonical_fact_sheet"]
_YOY_METRICS = ("revenue", "gross_profit", "net_profit", "total_assets", "equity", "inventory")
_MARGIN_PAIRS = (("gross_profit", "gross_margin"), ("net_profit", "net_margin"))
_METRIC_SECTIONS: dict[str, str] = {
    "revenue": "income_statement",
    "gross_profit": "income_statement",
    "net_profit": "income_statement",
    "interest_expense": "income_statement",
    "total_assets": "balance_sheet",
    "total_liabilities": "balance_sheet",
    "equity": "balance_sheet",
    "inventory": "balance_sheet",
    "receivables": "balance_sheet",
    "financial_debt": "balance_sheet",
    "short_term_debt": "balance_sheet",
    "long_term_debt": "balance_sheet",
    "cfo": "cash_flow_statement",
}
_METRIC_PRIORITY: dict[str, int] = {
    name: idx
    for idx, name in enumerate(
        (
            "revenue",
            "revenue_yoy",
            "gross_profit",
            "gross_profit_yoy",
            "gross_margin",
            "net_profit",
            "net_profit_yoy",
            "net_margin",
            "total_assets",
            "total_assets_yoy",
            "total_liabilities",
            "equity",
            "equity_yoy",
            "cfo",
            "inventory",
            "inventory_yoy",
            "receivables",
            "financial_debt",
            "short_term_debt",
            "long_term_debt",
            "interest_expense",
        )
    )
}


def canonical_source_facts(document: JsonObject) -> list[JsonObject]:
    """Build deduplicated, zero-leakage FactItemV1 entries from authoritative source tables."""
    from src.data.corpus_v2 import fact_sheet
    from src.preprocess.financial_tables import folded

    tables = document.get("tables") or []
    if not tables or not any(isinstance(t, dict) and "section_type" in t for t in tables):
        return []
    table_sections = {
        str(t["table_id"]): str(t.get("section_type") or "")
        for t in tables
        if isinstance(t, dict) and "table_id" in t
    }
    sheet = fact_sheet(document)
    facts: list[JsonObject] = []
    seen_metric_period: set[tuple[str, str]] = set()
    by_metric_year: dict[tuple[str, int], tuple[Decimal, str, str, int | None]] = {}
    raw_scope = (
        document.get("report_type")
        or (document.get("metadata") or {}).get("report_scope")
        or "consolidated"
    )
    scope = normalize_report_scope(str(raw_scope))
    document_id = document["document_id"]

    for item in sheet["facts"]:
        metric = str(item.get("metric") or "")
        if item.get("status") != "normalized_candidate" or not metric:
            continue
        expected_section = _METRIC_SECTIONS.get(metric)
        if expected_section and table_sections.get(str(item.get("table_id"))) != expected_section:
            continue
        label_folded = folded(str(item.get("row_label") or "")).replace(" ", "")
        if "duphong" in label_folded or "chuaphanphoi" in label_folded:
            continue
        unit_v1 = normalize_unit_v1(str(item["unit"]))
        if unit_v1 is None:
            continue
        period_norm = normalize_period_v1(str(item["period"]))
        if (metric, period_norm) in seen_metric_period:
            continue
        try:
            validated = FactItemV1(
                fact_id=f"fs-{item['cell_id']}",
                metric=metric,
                value=Decimal(str(item["normalized_value"])),
                unit=unit_v1,
                period=period_norm,
                report_type=scope,
                evidence_ids=[str(item["cell_id"])],
                document_id=document_id,
                page=item.get("page"),
                status="normalized_candidate",
            )
        except (ValueError, TypeError, KeyError):
            continue
        seen_metric_period.add((metric, period_norm))
        facts.append(validated.model_dump(mode="json"))
        year_str = period_norm[:-3] if period_norm.endswith("-FY") else period_norm
        if len(year_str) == 4 and year_str.isdigit():
            by_metric_year[metric, int(year_str)] = (
                validated.value,
                validated.unit.value,
                str(item["cell_id"]),
                validated.page,
            )

    # Deterministic Decimal YoY (%) only when (year, year - 1) share the exact same table row
    for metric in _YOY_METRICS:
        years = sorted(y for m, y in by_metric_year if m == metric)
        for year in years:
            if (metric, year - 1) not in by_metric_year:
                continue
            cur_val, cur_unit, cur_cid, cur_page = by_metric_year[metric, year]
            prev_val, prev_unit, prev_cid, _ = by_metric_year[metric, year - 1]
            if (
                cur_unit != prev_unit
                or prev_val == 0
                or cur_cid.rsplit("-", 1)[0] != prev_cid.rsplit("-", 1)[0]
            ):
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

    # Deterministic Decimal margins (%) for positive revenue in the same unit
    for num_metric, margin_metric in _MARGIN_PAIRS:
        for year in sorted(y for m, y in by_metric_year if m == num_metric):
            if ("revenue", year) not in by_metric_year:
                continue
            num_val, num_unit, num_cid, num_page = by_metric_year[num_metric, year]
            rev_val, rev_unit, rev_cid, _ = by_metric_year["revenue", year]
            if num_unit != rev_unit or rev_val <= 0:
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

    facts.sort(
        key=lambda f: (
            _METRIC_PRIORITY.get(str(f["metric"]), 999),
            str(f["metric"]),
            str(f["period"]),
        )
    )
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
        canonical_facts = canonical_source_facts(document)
        if canonical_facts:
            bundle["facts"] = canonical_facts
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
