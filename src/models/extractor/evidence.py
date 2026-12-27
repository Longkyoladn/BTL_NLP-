"""Build EvidenceBundleV1 compatible with TV2 unit tests and shared V1 contracts."""

import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from schemas.contracts import (
    FactItemV1,
    ReportScope,
    UnitTypeV1,
    normalize_period_v1,
    normalize_report_scope,
    normalize_unit_v1,
    select_bundle_facts,
)

from .bartpho import BartphoCounter
from .records import JsonObject, source_fingerprint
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
    "receivables_short": "balance_sheet",
    "receivables_long": "balance_sheet",
    "total_debt": "balance_sheet",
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
            "total_debt",
            "receivables_short",
            "receivables_long",
            "financial_debt",
            "short_term_debt",
            "long_term_debt",
            "interest_expense",
        )
    )
}


def _balance_metric(label: str, metric: str) -> str:
    """Only aggregate balance-sheet rows are eligible for these metrics."""
    label = re.sub(r"^(?:[ivxlcdm]+|\d+)[.)]\s*-?\s*", "", label).strip()
    label = " ".join(label.split())
    if re.fullmatch(r"tong (?:cac |khoan |cac khoan )?phai thu", label):
        return "receivables"
    if re.fullmatch(r"tong (?:no )?vay(?: va no thue tai chinh)?", label):
        return "total_debt"
    for term, suffix in (("ngan han", "short"), ("dai han", "long")):
        if re.fullmatch(rf"(?:cac khoan |khoan )?phai thu {term}", label):
            return f"receivables_{suffix}"
        if re.fullmatch(
            rf"vay(?: va no(?: thue tai chinh)?|, trai phieu phat hanh va no thue tai chinh)? {term}",
            label,
        ):
            return f"{suffix}_term_debt"
    return "" if metric in {"receivables", "financial_debt", "short_term_debt", "long_term_debt"} else metric


_UNIT_DECLARATION = re.compile(r"\bdon vi(?: tinh)?[ \t]*:[ \t]*([^\r\n]*)")


def _continued_balance_units(document: JsonObject) -> dict[int, list[str]]:
    """Carry an explicit VND declaration across adjacent continued balance-sheet pages."""
    from src.preprocess.financial_tables import folded

    period_end = str(document.get("period_end", ""))
    year = period_end[:4]
    if not re.fullmatch(r"20\d{2}-12-31", period_end):
        return {}
    anchors: dict[int, list[str]] = {}
    previous_page = -1
    chain: list[str] = []
    for page in sorted(document.get("pages") or [], key=lambda p: p["page"]):
        number = page["page"]
        page_tables = [t for t in document["tables"] if t["page"] == number]
        head = re.split(r"<table\b", page["text"], maxsplit=1, flags=re.I)[0]
        folded_head = folded(head)
        sentences = [
            s for s in document["sentences"]
            if s["page"] == number and s["text"] in head
        ]
        title = next((
            s for s in sentences
            if re.fullmatch(r"bang can doi ke toan hop nhat(?:\s*\(tiep theo\))?", folded(s["text"]).strip())
        ), None)
        if (
            len(page_tables) != 1
            or page_tables[0]["section_type"] != "balance_sheet"
            or not title
            or not re.search(rf"31 thang 12 nam {year}\b", folded_head)
            or [folded(h) for h in page_tables[0].get("headers", [])[-2:]] != ["so cuoi nam", "so dau nam"]
        ):
            chain = []
            continue
        table = page_tables[0]
        if (
            table.get("currency") not in (None, "VND")
            or table.get("unit_raw") not in (None, "", "VND")
            or any(unit.strip() != "vnd" for unit in _UNIT_DECLARATION.findall(folded_head))
            or any(
                c.get("normalized_unit") not in (None, "VND")
                or c.get("scale_factor") not in (None, "1", 1)
                for c in table["cells"] if c.get("period")
            )
        ):
            chain = []
            continue
        explicit = next((
            s for s in sentences
            if re.fullmatch(r"don vi tinh:\s*vnd", folded(s["text"]).strip())
        ), None)
        # Do not inherit through a new statement, conflicting declaration or page gap.
        if explicit and not re.search(r"\b(?:usd|eur)\b", folded_head):
            chain = [explicit["sentence_id"]]
        elif (
            number == previous_page + 1 and chain
            and "(tiep theo)" in folded(title["text"])
            and not re.search(r"don vi|\b(?:vnd|usd|eur)\b", folded_head)
            and all(not c.get("raw_unit") for c in table["cells"] if c.get("period"))
        ):
            chain = [*chain, title["sentence_id"]]
            anchors[number] = chain
        else:
            chain = []
        previous_page = number
    return anchors


def _source_table_view(document: JsonObject, scope: ReportScope) -> JsonObject:
    """Repair source-backed split labels and explicit units without mutating TV1."""
    from src.preprocess.financial_tables import folded
    from src.preprocess.number_normalizer import normalize_number

    continued_units = _continued_balance_units(document) if scope == ReportScope.CONSOLIDATED else {}
    year = str(document.get("period_end", ""))[:4]
    tables = []
    for table in document["tables"]:
        headers = [folded(h) for h in table.get("headers", [])]
        rows = table.get("rows") or []
        if table["section_type"] != "balance_sheet" or "ma so" not in headers or not rows:
            tables.append(table)
            continue
        code_col = headers.index("ma so")
        # A title cell can explicitly declare a unit for both year columns.
        shared_vnd = any(re.fullmatch(r"don vi tinh:\s*vnd\s*so dau nam", h) for h in headers)
        cells = []
        for cell in table["cells"]:
            col = cell["column_index"]
            row_index = cell.get("row_index")
            row = rows[row_index] if isinstance(row_index, int) and 0 <= row_index < len(rows) else []
            if (
                not len(headers) - 2 <= col < len(headers)
                or not cell.get("period")
                or len(row) != len(headers)
                or row[col] != cell["raw_text"]
            ):
                cells.append(cell)
                continue
            updated = dict(cell)
            if code_col == 2 and re.fullmatch(
                r"[a-zivxlcdm0-9]+[.)]", folded(str(cell.get("row_label") or ""))
            ):
                label = folded(row[1]).strip()
                code = row[code_col]
                if (
                    (code == "130" and _balance_metric(label, "") == "receivables_short")
                    or (code == "210" and _balance_metric(label, "") == "receivables_long")
                    or (code == "300" and label == "no phai tra")
                    or (code == "400" and label == "von chu so huu")
                    or (code == "140" and label == "hang ton kho")
                    or (code == "270" and label.startswith(("tong tai san", "tong cong tai san")))
                ):
                    updated["row_label"] = row[1]
            # Explicit OCR spelling variant in year headers; never estimate FX.
            unit = None
            if shared_vnd and not cell.get("raw_unit"):
                unit = "VND"
            elif table["page"] in continued_units and not cell.get("raw_unit"):
                expected_year = year if col == len(headers) - 2 else str(int(year) - 1)
                if normalize_period_v1(str(cell["period"])) == f"{expected_year}-FY":
                    unit = "VND"
                    updated["unit_evidence_ids"] = continued_units[table["page"]]
            elif all(re.search(r"nghiin\s*vnd$", h) for h in headers[-2:]):
                unit = "nghìn VND"
            if unit:
                normalized = normalize_number(cell["raw_text"], unit, "vi")
                if normalized["normalized_value"] is not None:
                    original = normalize_number(cell["raw_text"], cell.get("raw_unit"), "vi")
                    if original["normalized_value"] != cell["normalized_value"]:
                        raise ValueError("Fact value differs from normalized source cell")
                    updated.update(normalized)
            cells.append(updated)
        tables.append({**table, "cells": cells})
    return {**document, "tables": tables}


def _cfo_from_source(document: JsonObject, scope: ReportScope) -> list[JsonObject]:
    """Recover only explicitly year/unit-labelled OCR rows with sentence provenance."""
    from src.preprocess.financial_tables import folded
    from src.preprocess.number_normalizer import normalize_number
    from src.preprocess.text_reader import TableParser

    label = r"luu chuyen tien thuan (?:\(su dung vao\)\s*)?tu (?:\(su dung vao\)\s*)?hoat dong kinh doanh"
    year = str(document.get("period_end", ""))[:4]
    if not year.isdigit():
        return []
    candidates: dict[str, list[JsonObject]] = {}
    for page in document.get("pages") or []:
        if not re.search(label, folded(page["text"])):
            continue
        sentences = [s for s in document["sentences"] if s["page"] == page["page"]]
        page_tables = list(re.finditer(r"<table\b[^>]*>.*?</table>", page["text"], re.I | re.S))
        for match in page_tables:
            html = match.group()
            if not re.search(label, folded(html)):
                continue
            parser = TableParser()
            parser.feed(html)
            if parser.invalid_spans:
                continue
            source_rows: list[tuple[list[str], str]] = []
            for sentence in sentences:
                if sentence["text"] and sentence["text"] in html:
                    fragment = TableParser()
                    fragment.feed(sentence["text"])
                    source_rows.extend((row, sentence["sentence_id"]) for row in fragment.rows)
            for row, header_spans in zip(parser.rows[:3], parser.spans[:3], strict=True):
                years = [
                    re.fullmatch(r"(?:nam\s*)?(20\d{2})\s*vnd", folded(c).strip())
                    for c in row[-2:]
                ]
                header_refs: list[str] = []
                if len(years) == 2 and all(years):
                    periods = [m.group(1) for m in years if m]
                    if set(periods) != {year, str(int(year) - 1)}:
                        continue
                elif (
                    scope == ReportScope.CONSOLIDATED and len(page_tables) == 1
                    and len(row) >= 4 and header_spans[-2:] == [(1, 1), (1, 1)]
                    and folded(row[-2]).strip() == "nam nay"
                    and re.fullmatch(r"nam truoc(?:\s*\([^)]*\))?", folded(row[-1]).strip())
                ):
                    head = page["text"][:match.start()]
                    folded_head = folded(head)
                    head_sentences = [s for s in sentences if s["text"] in head]
                    unit = next((s for s in head_sentences if re.fullmatch(r"(?:don vi tinh:\s*)?vnd", folded(s["text"]).strip())), None)
                    date = next((s for s in head_sentences if re.search(rf"nam tai chinh ket thuc ngay 31 thang 12 nam {year}\b", folded(s["text"]))), None)
                    if (
                        unit is None or date is None
                        or document.get("period_end") != f"{year}-12-31"
                        or re.search(r"\b(?:usd|eur)\b", folded_head)
                        or any(declaration.strip() != "vnd" for declaration in _UNIT_DECLARATION.findall(folded_head))
                        or not re.search(r"bao cao luu chuyen tien te hop nhat", folded_head)
                    ):
                        continue
                    periods = [year, str(int(year) - 1)]
                    header_refs = [unit["sentence_id"], date["sentence_id"]]
                else:
                    continue
                header = next((sid for source_row, sid in source_rows if source_row == row), None)
                if header is None:
                    continue
                for data, spans in zip(parser.rows, parser.spans, strict=True):
                    if (len(data) < 4 or "20" not in data[:2]
                        or (header_refs and (len(data) != len(row) or spans[-2:] != [(1, 1), (1, 1)]))
                        or not any(re.fullmatch(label, folded(c).strip()) for c in data[:2])):
                        continue
                    anchor = next((sid for source_row, sid in source_rows if source_row == data), None)
                    if anchor is None:
                        continue
                    for period, raw in zip(periods, data[-2:], strict=True):
                        normalized = normalize_number(raw, "VND", "vi")
                        if (
                            normalized["normalized_value"] is None
                            or normalized["normalized_unit"] != "VND"
                            or normalized["scale_factor"] != "1"
                        ):
                            continue
                        candidates.setdefault(period, []).append({
                            "fact_id": f"fs-cfo-ocr-{period}",
                            "metric": "cfo", "value": normalized["normalized_value"],
                            "unit": "VND", "period": f"{period}-FY",
                            "evidence_ids": list(dict.fromkeys([*header_refs, header, anchor])),
                            "page": page["page"],
                        })
    return [items[0] for items in candidates.values() if len({x["value"] for x in items}) == 1]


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
    raw_scope = (
        document.get("report_type")
        or (document.get("metadata") or {}).get("report_scope")
        or "consolidated"
    )
    scope = normalize_report_scope(str(raw_scope))
    view = _source_table_view(document, scope)
    sheet = fact_sheet(view)
    unit_refs = {
        c["cell_id"]: c["unit_evidence_ids"]
        for t in view["tables"] for c in t["cells"] if c.get("unit_evidence_ids")
    }
    facts: list[JsonObject] = []
    selected: dict[tuple[str, str], FactItemV1] = {}
    by_metric_year: dict[tuple[str, int], tuple[Decimal, str, str, int | None]] = {}
    document_id = document["document_id"]

    for item in sheet["facts"]:
        metric = str(item.get("metric") or "")
        if item.get("status") != "normalized_candidate":
            continue
        section = table_sections.get(str(item.get("table_id")))
        if section == "balance_sheet":
            metric = _balance_metric(folded(str(item.get("row_label") or "")), metric)
        if not metric:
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
        try:
            validated = FactItemV1(
                fact_id=f"fs-{item['cell_id']}",
                metric=metric,
                value=Decimal(str(item["normalized_value"])),
                unit=unit_v1,
                period=period_norm,
                report_type=scope,
                evidence_ids=[str(item["cell_id"]), *unit_refs.get(item["cell_id"], [])],
                document_id=document_id,
                page=item.get("page"),
                status="normalized_candidate",
            )
        except (ValueError, TypeError, KeyError):
            continue
        key = (metric, period_norm)
        old = selected.get(key)
        if old is None or (old.unit in {UnitTypeV1.USD, UnitTypeV1.EUR} and validated.unit == UnitTypeV1.VND):
            selected[key] = validated

    if ("cfo", normalize_period_v1(str(document.get("period_end", ""))[:4])) not in selected:
        for item in _cfo_from_source(document, scope):
            key = ("cfo", item["period"])
            if key not in selected:
                selected[key] = FactItemV1(
                    **item, document_id=document_id, report_type=scope,
                    status="normalized_candidate",
                )

    for total, short, long in (
        ("receivables", "receivables_short", "receivables_long"),
        ("total_debt", "short_term_debt", "long_term_debt"),
    ):
        for period in sorted(p for m, p in selected if m == short):
            a, b = selected.get((short, period)), selected.get((long, period))
            if (total, period) in selected or a is None or b is None or a.unit != b.unit:
                continue
            if a.evidence_ids[0] == b.evidence_ids[0]:
                continue
            selected[total, period] = FactItemV1(
                fact_id=f"fs-{total}-{period}", metric=total,
                value=a.value + b.value, unit=a.unit, period=period,
                report_type=scope, evidence_ids=list(dict.fromkeys(a.evidence_ids + b.evidence_ids)),
                document_id=document_id, page=a.page,
                formula=f"{short} + {long}", status="normalized_candidate",
            )

    for (metric, period_norm), validated in selected.items():
        facts.append(validated.model_dump(mode="json"))
        year_str = period_norm[:-3] if period_norm.endswith("-FY") else period_norm
        if len(year_str) == 4 and year_str.isdigit():
            by_metric_year[metric, int(year_str)] = (
                validated.value,
                validated.unit.value,
                validated.evidence_ids[0],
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
                evidence_ids=list(dict.fromkeys([cur_cid, prev_cid, *unit_refs.get(cur_cid, []), *unit_refs.get(prev_cid, [])])),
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
                evidence_ids=list(dict.fromkeys([num_cid, rev_cid, *unit_refs.get(num_cid, []), *unit_refs.get(rev_cid, [])])),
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


def _select_render_budget_aware(
    document: JsonObject,
    scores: dict[str, float],
    *,
    method: str,
    top_k: int,
    token_budget: int,
    counter: BartphoCounter,
    min_salience: float,
    include_facts: bool,
    section_bonus: float,
    fact_policy: FactPolicy,
    canonical_facts: list[JsonObject],
    cost_alpha: float,
    role_bonus: float,
    verifier_feedback: list[JsonObject] | None,
) -> tuple[list[JsonObject], int]:
    """Select sentences against the exact per-document TV3 rendered BARTpho token budget."""
    from src.models.generator.config import GeneratorConfig
    from src.models.generator.inputs import render_evidence

    if top_k == 0 or token_budget == 0:
        return [], 0
    effective_budget = min(token_budget, 1024)
    eligible = [
        s
        for s in document["sentences"]
        if s["text"].strip() and scores.get(s["sentence_id"], float("-inf")) >= min_salience
    ]
    if not eligible:
        return [], 0

    gen_config = GeneratorConfig(max_input_tokens=effective_budget, model_name_or_path=counter.name)
    empty_offset = len(counter.tokenizer.encode("", add_special_tokens=False))
    formatted_lines = {
        s["sentence_id"]: f"[{s['sentence_id']}|tr.{s['page']}] {s['text']}" for s in eligible
    }
    inc_cache: dict[str, int] = {}

    def _inc_cost(sid: str) -> int:
        cached = inc_cache.get(sid)
        if cached is None:
            cached = max(
                1,
                len(counter.tokenizer.encode("\n" + formatted_lines[sid], add_special_tokens=False))
                - empty_offset,
            )
            inc_cache[sid] = cached
        return cached

    def _make_bundle(cand: list[JsonObject]) -> JsonObject:
        b = build_evidence_bundle(
            document,
            cand,
            method=method,
            tokens_used=0,
            include_page_table_facts=include_facts,
        )
        if fact_policy == "canonical_fact_sheet" and canonical_facts:
            b["facts"] = canonical_facts
        return b

    for probe_sent in sorted(eligible, key=lambda s: (len(s["text"]), s["source_order"])):
        try:
            rendered_probe = render_evidence(
                _make_bundle([{**probe_sent, "salience_score": scores[probe_sent["sentence_id"]]}]),
                counter.tokenizer,
                gen_config,
                verifier_feedback,
            )
            break
        except ValueError as error:
            if str(error) == "Input budget cannot fit header and verifier feedback":
                return [], 0
            if not str(error).startswith("Input budget cannot fit"):
                raise
    else:
        return [], 0

    fixed_facts = (
        (fact_policy == "canonical_fact_sheet" and bool(canonical_facts))
        or not document.get("facts")
    ) and not rendered_probe.omitted_fact_ids

    if fixed_facts:
        prefix_text = rendered_probe.source_text.removesuffix(
            "\n" + formatted_lines[probe_sent["sentence_id"]]
        )
        prefix_tokens = len(counter.tokenizer.encode(prefix_text, add_special_tokens=True))

        def measure_candidate(candidate: list[JsonObject]) -> int:
            approx = prefix_tokens + sum(_inc_cost(s["sentence_id"]) for s in candidate)
            if approx > effective_budget + 4:
                return approx
            ordered = sorted(
                candidate,
                key=lambda s: (1 if "<table" in s["text"] else 0, s["source_order"]),
            )
            full_text = (
                prefix_text + "\n" + "\n".join(formatted_lines[s["sentence_id"]] for s in ordered)
            )
            return len(counter.tokenizer.encode(full_text, add_special_tokens=True))
    else:
        baseline_omitted_facts = len(rendered_probe.omitted_fact_ids)

        def measure_candidate(candidate: list[JsonObject]) -> int:
            try:
                rendered = render_evidence(
                    _make_bundle(candidate),
                    counter.tokenizer,
                    gen_config,
                    verifier_feedback,
                )
            except ValueError as error:
                if str(error).startswith("Input budget cannot fit"):
                    return effective_budget + 1
                raise
            if rendered.omitted_sentence_ids:
                return effective_budget + 1
            if (
                fact_policy == "canonical_fact_sheet"
                and canonical_facts
                and len(rendered.omitted_fact_ids) > baseline_omitted_facts
            ):
                return effective_budget + 1
            return rendered.input_tokens

    all_inc_costs = (
        {s["sentence_id"]: _inc_cost(s["sentence_id"]) for s in eligible}
        if cost_alpha > 0.0
        else None
    )
    return select_sentences(
        document["sentences"],
        scores,
        top_k=top_k,
        token_budget=effective_budget,
        min_salience=min_salience,
        count_tokens=counter,
        section_bonus=section_bonus,
        cost_alpha=cost_alpha,
        role_bonus=role_bonus,
        sentence_costs=all_inc_costs,
        candidate_tokens=measure_candidate,
    )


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
    render_budget_aware: bool = False,
    cost_alpha: float = 0.0,
    role_bonus: float = 0.0,
    verifier_feedback: list[JsonObject] | None = None,
) -> JsonObject:
    if fact_policy not in ("raw", "canonical_fact_sheet"):
        raise ValueError("fact_policy must be raw or canonical_fact_sheet")
    if render_budget_aware and counter is None:
        raise ValueError("render_budget_aware requires a BartphoCounter tokenizer")
    include_facts = (
        counter is not None if include_page_table_facts is None else include_page_table_facts
    )
    canonical_facts = (
        canonical_source_facts(document) if fact_policy == "canonical_fact_sheet" else []
    )
    if render_budget_aware and counter is not None:
        # Validate limits/scores upfront even when eligible sentences are empty.
        select_sentences(
            [],
            scores,
            top_k=top_k,
            token_budget=token_budget,
            min_salience=min_salience,
            count_tokens=counter,
            section_bonus=section_bonus,
            cost_alpha=cost_alpha,
            role_bonus=role_bonus,
        )
        chosen, used = _select_render_budget_aware(
            document,
            scores,
            method=method,
            top_k=top_k,
            token_budget=token_budget,
            counter=counter,
            min_salience=min_salience,
            include_facts=include_facts,
            section_bonus=section_bonus,
            fact_policy=fact_policy,
            canonical_facts=canonical_facts,
            cost_alpha=cost_alpha,
            role_bonus=role_bonus,
            verifier_feedback=verifier_feedback,
        )
    else:
        chosen, used = select_sentences(
            document["sentences"],
            scores,
            top_k=top_k,
            token_budget=token_budget,
            min_salience=min_salience,
            count_tokens=counter or count_whitespace_tokens,
            section_bonus=section_bonus,
            cost_alpha=cost_alpha,
            role_bonus=role_bonus,
        )
    bundle = build_evidence_bundle(
        document,
        chosen,
        method=method,
        tokens_used=used,
        include_page_table_facts=include_facts,
    )
    if fact_policy == "canonical_fact_sheet" and bundle["status"] == "OK":
        if canonical_facts:
            bundle["facts"] = canonical_facts
        bundle["fact_policy"] = fact_policy
    if render_budget_aware and counter is not None and bundle["status"] == "OK":
        from src.models.generator.config import GeneratorConfig
        from src.models.generator.inputs import render_evidence

        cap = min(token_budget, 1024)
        rendered = render_evidence(
            bundle,
            counter.tokenizer,
            GeneratorConfig(max_input_tokens=cap, model_name_or_path=counter.name),
            verifier_feedback,
        )
        if rendered.input_tokens > cap or rendered.omitted_sentence_ids:
            raise ValueError("BARTpho-aware selection exceeded rendered token budget")
        bundle["tokens_used"] = rendered.input_tokens
    if counter is not None:
        bundle["token_counter"] = counter.name
    bundle["source_fingerprint"] = source_fingerprint(document)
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
