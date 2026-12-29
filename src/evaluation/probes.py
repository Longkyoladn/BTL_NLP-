"""Diagnostic Probes (P1-P4) between TV2 (Extractor) and TV3 (Generator) for TV4."""

from __future__ import annotations

import copy
import random
import re
from collections import Counter
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from typing import Any

from schemas.contracts import (
    DiagnosticProbeReportV1,
    ErrorAttributionCategory,
    ErrorAttributionItemV1,
    EvidenceBundleV1Contract,
    EvidenceSentenceV1,
    normalize_period_v1,
    normalize_unit_v1,
)
from src.evaluation.metrics import REQUIRED_SECTIONS
from src.verifier.normalizer import parse_unit, parse_vietnamese_number, values_match
from src.verifier.schemas import (
    SummaryDraftV1,
    UnitType,
    VerificationStatus,
    VerifiedSummaryV1,
)

_SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "business_results": (
        "doanh thu",
        "lợi nhuận",
        "biên lợi nhuận",
        "kết quả kinh doanh",
        "lãi gộp",
    ),
    "financial_position_and_cash_flow": (
        "tổng tài sản",
        "nợ phải trả",
        "nợ vay",
        "vốn chủ sở hữu",
        "lưu chuyển tiền",
        "dòng tiền",
    ),
    "main_drivers": (
        "nguyên nhân",
        "giải trình",
        "động lực",
        "chủ yếu do",
        "nhờ ",
        "biến động do",
    ),
    "risks_and_watch_items": (
        "rủi ro",
        "lưu ý",
        "hàng tồn kho",
        "phải thu",
        "lãi vay",
        "cảnh báo",
    ),
}

_TV1_SECTION_TO_SUMMARY_SECTIONS: dict[str, tuple[str, ...]] = {
    "KQKD": ("business_results",),
    "CĐKT": ("financial_position_and_cash_flow",),
    "LCTT": ("financial_position_and_cash_flow",),
}

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "revenue": ("doanh thu thuần", "doanh thu"),
    "gross_profit": ("lợi nhuận gộp", "lãi gộp"),
    "net_profit": ("lợi nhuận sau thuế", "lnst", "lãi ròng"),
    "total_assets": ("tổng tài sản", "tổng cộng tài sản"),
    "total_liabilities": ("nợ phải trả", "tổng nợ"),
    "equity": ("vốn chủ sở hữu", "vcsh"),
    "cfo": ("lưu chuyển tiền thuần từ hoạt động kinh doanh", "lưu chuyển tiền thuần", "cfo"),
    "inventory": ("hàng tồn kho", "tồn kho"),
    "receivables": ("phải thu", "khoản phải thu"),
    "interest_expense": ("chi phí lãi vay", "lãi vay"),
    "financial_debt": ("vay và nợ thuê tài chính", "nợ vay"),
    "short_term_debt": ("vay ngắn hạn", "nợ ngắn hạn"),
    "long_term_debt": ("vay dài hạn", "nợ dài hạn"),
}

_UNIT_KEYWORDS = ("tỷ", "triệu", "nghìn", "ngàn", "đồng", "vnđ", "vnd", "%", "phần trăm")
_TV1_CORE_SECTIONS = frozenset({"KQKD", "CĐKT", "LCTT", "Thuyết minh"})
_TABLE_CELL_ID_RE = re.compile(r"^p\d+-t\d+-r\d+-c\d+$")

# Matches standalone numeric tokens (including Vietnamese thousand dots / decimal commas,
# accounting parentheses, and optional leading sign/negative words) with numeric boundaries.
_SIGNED_NUMBER_RE = re.compile(
    r"(?P<neg_word>\b(?:âm|lỗ|giảm\s+xuống\s+âm)\s+)?"
    r"(?P<paren>\()?"
    r"(?P<sign>[-+])?"
    r"(?<!\d)(?P<num>\d+(?:\.\d{3})*(?:,\d+)?|\d+(?:,\d{3})*(?:\.\d+)?|\d+)(?!\d)"
    r"(?(paren)\))",
    re.IGNORECASE,
)


def _bundle_text(bundle: EvidenceBundleV1Contract) -> str:
    return " ".join(s.text for s in bundle.sentences)


def _bundle_sentence_ids(bundle: EvidenceBundleV1Contract) -> set[str]:
    return {s.sentence_id for s in bundle.sentences}


def _parse_fact_decimal(raw: Any) -> Decimal | None:
    """Parse canonical Decimal values strictly before falling back to Vietnamese prose parsing."""
    if raw is None or isinstance(raw, float):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    text = str(raw).strip()
    if not text:
        return None
    # Canonical Decimal strings (e.g. '1.250', '-45.2', '1234560000.00') must never lose their dot.
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        try:
            val = Decimal(text)
            return val if val.is_finite() else None
        except InvalidOperation:
            return None
    return parse_vietnamese_number(text)


def _parse_fact_unit(fact: dict[str, Any]) -> UnitType | None:
    """Resolve UnitType from either canonical (`unit`) or TV1 (`normalized_unit`) fact fields."""
    raw = fact.get("unit", fact.get("normalized_unit"))
    if raw is None:
        return None
    if isinstance(raw, UnitType):
        return raw
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    v1_unit = normalize_unit_v1(raw_str)
    if v1_unit is not None and v1_unit.value in {u.value for u in UnitType}:
        return UnitType(v1_unit.value)
    return parse_unit(raw_str)


def _extract_signed_numbers(text: str) -> list[tuple[Decimal, str]]:
    """Extract (signed_decimal, matched_span_text) pairs from Vietnamese financial text."""
    results: list[tuple[Decimal, str]] = []
    for match in _SIGNED_NUMBER_RE.finditer(text):
        num_str = match.group("num")
        parsed = parse_vietnamese_number(num_str)
        if parsed is None:
            continue
        is_neg = bool(match.group("neg_word") or match.group("paren") or match.group("sign") == "-")
        val = -abs(parsed) if is_neg else abs(parsed)
        results.append((val, match.group(0)))
    return results


def _extract_signed_numbers_with_units(text: str) -> list[tuple[Decimal, UnitType | None]]:
    """Extract (signed_decimal, trailing_unit) pairs without crossing sentence boundaries."""
    results: list[tuple[Decimal, UnitType | None]] = []
    for match in _SIGNED_NUMBER_RE.finditer(text):
        num_str = match.group("num")
        parsed = parse_vietnamese_number(num_str)
        if parsed is None:
            continue
        is_neg = bool(match.group("neg_word") or match.group("paren") or match.group("sign") == "-")
        val = -abs(parsed) if is_neg else abs(parsed)
        trailing = re.split(r"[.;!\n]", text[match.end() : match.end() + 30], maxsplit=1)[0]
        results.append((val, parse_unit(trailing)))
    return results


def _format_vietnamese_variants(value: Decimal) -> list[str]:
    """Build canonical and Vietnamese formatted representations of a Decimal for text replacement."""
    abs_val = abs(value)
    plain = format(abs_val, "f")
    int_part, dot, frac_part = plain.partition(".")
    grouped_int = f"{int(int_part):,}".replace(",", ".")
    vn_comma = f"{grouped_int},{frac_part}" if dot else grouped_int
    plain_comma = f"{int_part},{frac_part}" if dot else int_part

    candidates = [plain, plain_comma, vn_comma]
    # Also include normalized (trailing-zero stripped) forms like 1.250 -> 1.25 / 1,25
    stripped = format(abs_val.normalize(), "f")
    if stripped != plain:
        s_int, s_dot, s_frac = stripped.partition(".")
        s_grouped = f"{int(s_int):,}".replace(",", ".")
        candidates.append(stripped)
        candidates.append(f"{s_int},{s_frac}" if s_dot else s_int)
        candidates.append(f"{s_grouped},{s_frac}" if s_dot else s_grouped)

    # Deduplicate while preferring longer/more specific patterns first
    unique = list(dict.fromkeys(candidates))
    unique.sort(key=len, reverse=True)
    return unique


def _format_perturbed_vn(value: Decimal, *, use_vn_grouping: bool) -> str:
    """Format a perturbed Decimal matching the original sentence's grouping style."""
    abs_val = abs(value)
    plain = format(abs_val, "f")
    if use_vn_grouping:
        int_part, dot, frac_part = plain.partition(".")
        grouped = f"{int(int_part):,}".replace(",", ".")
        body = f"{grouped},{frac_part}" if dot else grouped
    else:
        body = plain
    return f"-{body}" if value < 0 else body


def _sentence_matches_gold_fact(
    sentence_text: str,
    metric: str,
    gold_val: Decimal,
    gold_unit: UnitType,
) -> bool:
    """Check whether a single sentence mentions both the metric alias and a matching value."""
    lower = sentence_text.lower()
    aliases = _METRIC_ALIASES.get(metric, ())
    if not any(alias in lower for alias in aliases):
        return False
    sent_unit = parse_unit(sentence_text) or gold_unit
    for extracted_val, _ in _extract_signed_numbers(sentence_text):
        if values_match(gold_val, gold_unit, extracted_val, sent_unit):
            return True
    return False


# ---------------------------------------------------------------------------
# Probe 1: Information Bottleneck & Section Balance
# ---------------------------------------------------------------------------


def _resolve_gold_sentence_ids(
    gold: dict[str, Any],
    source_doc: dict[str, Any] | None = None,
) -> set[str]:
    """Resolve sentence labels, allowing mixed table cells and rejecting invalid supervision."""
    raw_ids = gold.get("gold_extractive_ids")
    if not isinstance(raw_ids, list) or any(
        not isinstance(gid, str) or not gid.strip() for gid in raw_ids
    ):
        raise ValueError("gold_extractive_ids must be a list of non-empty IDs")
    geb = gold.get("gold_evidence_bundle")
    records = [record for record in (source_doc, gold, geb) if isinstance(record, dict)]
    cell_ids = {
        str(c["cell_id"])
        for record in records
        for t in record.get("tables", [])
        if isinstance(t, dict)
        for c in t.get("cells", [])
        if isinstance(c, dict) and c.get("cell_id")
    }
    gold_ids = {gid for gid in raw_ids if gid not in cell_ids and not _TABLE_CELL_ID_RE.match(gid)}
    if not gold_ids:
        raise ValueError("gold_extractive_ids must include at least one sentence ID")
    for record in records:
        sentences = record.get("sentences")
        if isinstance(sentences, list):
            valid_ids = {
                s["sentence_id"] for s in sentences if isinstance(s, dict) and s.get("sentence_id")
            }
            if unknown_ids := gold_ids - valid_ids:
                raise ValueError(
                    f"gold_extractive_ids contains unknown IDs: {sorted(unknown_ids)!r}"
                )
            break
    return gold_ids


def evaluate_information_bottleneck(
    bundles: list[EvidenceBundleV1Contract],
    gold_records: list[dict[str, Any]],
    *,
    source_records: dict[str, dict[str, Any]] | list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Measure TV2 information retention within the 1024-token budget."""
    if not bundles and not gold_records:
        return {
            "gold_fact_recall_1024": 0.0,
            "gold_fact_recall_at_budget": 0.0,
            "fact_recall_sentences_only": 0.0,
            "fact_recall_facts_only": 0.0,
            "sentence_precision_1024": 0.0,
            "sentence_recall_1024": 0.0,
            "sentence_f1_1024": 0.0,
            "section_coverage_rate": 0.0,
            "tv4_section_coverage_rate": 0.0,
            "tv1_section_coverage_rate": 0.0,
        }
    if len(bundles) != len(gold_records):
        raise ValueError(
            f"Bundle count ({len(bundles)}) must match gold_records count ({len(gold_records)})"
        )

    src_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(source_records, dict):
        src_by_id = source_records
    elif isinstance(source_records, list):
        for record in source_records:
            doc_id = str(record.get("document_id") or "")
            if not doc_id or doc_id in src_by_id:
                raise ValueError(f"Invalid or duplicate source document_id: {doc_id!r}")
            src_by_id[doc_id] = record

    has_gold_doc_ids = any("document_id" in g for g in gold_records)
    seen_doc_ids: set[str] = set()
    for idx, (bundle, gold) in enumerate(zip(bundles, gold_records)):
        if has_gold_doc_ids:
            gold_doc_id = gold.get("document_id")
            if gold_doc_id != bundle.document_id:
                raise ValueError(
                    f"Document ID mismatch at index {idx}: "
                    f"bundle={bundle.document_id!r}, gold={gold_doc_id!r}"
                )
        if bundle.document_id in seen_doc_ids:
            raise ValueError(f"Duplicate document_id in Probe 1 evaluation: {bundle.document_id!r}")
        seen_doc_ids.add(bundle.document_id)
        source = src_by_id.get(bundle.document_id)
        if source_records is not None and source is None:
            raise ValueError(f"Missing source record for document_id: {bundle.document_id!r}")
        if source is not None and source.get("document_id") != bundle.document_id:
            raise ValueError(f"Document ID mismatch in source record at index {idx}")
        if any(s.document_id != bundle.document_id for s in bundle.sentences):
            raise ValueError(f"Document ID mismatch in bundle sentences at index {idx}")
        for supplied in (source, gold, gold.get("gold_evidence_bundle")):
            if not isinstance(supplied, dict):
                continue
            if supplied.get("document_id", bundle.document_id) != bundle.document_id:
                raise ValueError(f"Document ID mismatch in gold evidence at index {idx}")
            sentences = supplied.get("sentences")
            if isinstance(sentences, list) and any(
                isinstance(s, dict)
                and s.get("document_id", bundle.document_id) != bundle.document_id
                for s in sentences
            ):
                raise ValueError(f"Document ID mismatch in source or gold sentences at index {idx}")

    fact_recalls: list[float] = []
    fact_recalls_sentences_only: list[float] = []
    fact_recalls_facts_only: list[float] = []
    sent_precisions: list[float] = []
    sent_recalls: list[float] = []
    sent_f1s: list[float] = []
    full_section_count = 0
    tv1_full_section_count = 0

    for bundle, gold in zip(bundles, gold_records):
        # 1. Gold Fact Recall@1024 (decomposed into facts-only, sentences-only, and combined)
        gold_facts = gold.get("facts", [])
        bundle_facts = bundle.facts

        if gold_facts:
            matched_facts = 0
            matched_facts_only = 0
            matched_sentences_only = 0
            for gf in gold_facts:
                g_metric = str(gf.get("metric", "")).strip()
                g_val = _parse_fact_decimal(gf.get("value", gf.get("normalized_value")))
                g_unit = _parse_fact_unit(gf)
                g_period = normalize_period_v1(str(gf["period"])) if gf.get("period") else None
                in_facts = False
                if g_metric and g_val is not None and g_unit is not None:
                    for bf in bundle_facts:
                        if str(bf.get("metric", "")).strip() != g_metric:
                            continue
                        b_period = (
                            normalize_period_v1(str(bf["period"])) if bf.get("period") else None
                        )
                        if g_period and b_period and g_period != b_period:
                            continue
                        b_val = _parse_fact_decimal(bf.get("value", bf.get("normalized_value")))
                        b_unit = _parse_fact_unit(bf)
                        if (
                            b_val is not None
                            and b_unit is not None
                            and values_match(g_val, g_unit, b_val, b_unit)
                        ):
                            in_facts = True
                            break
                in_sentences = False
                if g_metric and g_val is not None and g_unit is not None:
                    in_sentences = any(
                        _sentence_matches_gold_fact(s.text, g_metric, g_val, g_unit)
                        for s in bundle.sentences
                    )
                if in_facts:
                    matched_facts_only += 1
                if in_sentences:
                    matched_sentences_only += 1
                if in_facts or in_sentences:
                    matched_facts += 1
            denom = len(gold_facts)
            fact_recalls.append(matched_facts / denom)
            fact_recalls_facts_only.append(matched_facts_only / denom)
            fact_recalls_sentences_only.append(matched_sentences_only / denom)
        else:
            fact_recalls.append(1.0)
            fact_recalls_facts_only.append(1.0)
            fact_recalls_sentences_only.append(1.0)

        # 2. Sentence Recall@1024 & F1 (strictly on valid sentence IDs, excluding cell IDs)
        pred_ids = _bundle_sentence_ids(bundle)
        gold_ids = _resolve_gold_sentence_ids(gold, src_by_id.get(bundle.document_id))
        tp = len(pred_ids & gold_ids)
        rec = tp / len(gold_ids)
        prec = tp / len(pred_ids) if pred_ids else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sent_precisions.append(prec)
        sent_recalls.append(rec)
        sent_f1s.append(f1)

        # 3. Section Coverage Rate: distinguish TV1 4 structural sections vs TV4 4 summary roles
        covered_set: set[str] = set()
        tv1_covered_set: set[str] = set()
        for sent in bundle.sentences:
            raw_sec = getattr(sent, "section", None)
            if isinstance(raw_sec, str):
                if raw_sec in _TV1_CORE_SECTIONS:
                    tv1_covered_set.add(raw_sec)
                if raw_sec in _TV1_SECTION_TO_SUMMARY_SECTIONS:
                    covered_set.update(_TV1_SECTION_TO_SUMMARY_SECTIONS[raw_sec])
        if len(tv1_covered_set) == len(_TV1_CORE_SECTIONS):
            tv1_full_section_count += 1
        bundle_txt_lower = _bundle_text(bundle).lower()
        for sec in REQUIRED_SECTIONS:
            if any(kw in bundle_txt_lower for kw in _SECTION_KEYWORDS[sec]):
                covered_set.add(sec)
        if len(covered_set) == len(REQUIRED_SECTIONS):
            full_section_count += 1

    n = len(bundles)
    avg_fact_recall = round(sum(fact_recalls) / n, 4)
    tv4_sec_rate = round(full_section_count / n, 4)
    return {
        "gold_fact_recall_1024": avg_fact_recall,
        "gold_fact_recall_at_budget": avg_fact_recall,
        "fact_recall_sentences_only": round(sum(fact_recalls_sentences_only) / n, 4),
        "fact_recall_facts_only": round(sum(fact_recalls_facts_only) / n, 4),
        "sentence_precision_1024": round(sum(sent_precisions) / n, 4),
        "sentence_recall_1024": round(sum(sent_recalls) / n, 4),
        "sentence_f1_1024": round(sum(sent_f1s) / n, 4),
        "section_coverage_rate": tv4_sec_rate,
        "tv4_section_coverage_rate": tv4_sec_rate,
        "tv1_section_coverage_rate": round(tv1_full_section_count / n, 4),
    }


# ---------------------------------------------------------------------------
# Probe 2: Error Attribution Matrix (Type A / B / C)
# ---------------------------------------------------------------------------


def _bundle_has_claim_number(
    bundle: EvidenceBundleV1Contract, claim_val: Decimal | None
) -> tuple[bool, bool]:
    """Return `(number_in_sentences, has_unit_near_number)` using Vietnamese number parsing."""
    if claim_val is None:
        return False, False
    target_abs = abs(claim_val)
    found_num = False
    found_with_unit = False
    for sent in bundle.sentences:
        extracted = _extract_signed_numbers(sent.text)
        if any(abs(val) == target_abs for val, _ in extracted):
            found_num = True
            sent_lower = sent.text.lower()
            if any(u in sent_lower for u in _UNIT_KEYWORDS):
                found_with_unit = True
    return found_num, found_with_unit


def attribute_verification_errors(
    verified_summaries: list[VerifiedSummaryV1],
    bundles: list[EvidenceBundleV1Contract],
) -> dict[str, Any]:
    """Attribute failed claims to Type A (extraction_miss), B (generation_distortion), or C (context_unit_severance)."""
    counts: Counter[str] = Counter()
    attributed_claims: list[dict[str, Any]] = []

    for vs, bundle in zip(verified_summaries, bundles):
        for claim in vs.claim_results:
            if claim.status == VerificationStatus.VERIFIED:
                continue

            metric = (claim.extracted_metric or "").strip()
            claim_period = (
                normalize_period_v1(claim.extracted_period) if claim.extracted_period else None
            )

            metric_facts = [
                f for f in bundle.facts if metric and str(f.get("metric", "")).strip() == metric
            ]
            has_complete_fact = any(
                _parse_fact_decimal(f.get("value", f.get("normalized_value"))) is not None
                and _parse_fact_unit(f) is not None
                and (
                    not claim_period
                    or not f.get("period")
                    or normalize_period_v1(str(f["period"])) == claim_period
                )
                for f in metric_facts
            )
            has_incomplete_fact = bool(metric_facts) and not has_complete_fact
            num_in_text, num_has_unit_in_text = _bundle_has_claim_number(
                bundle, claim.extracted_value
            )

            if claim.status == VerificationStatus.AMBIGUOUS_UNIT:
                has_unit_context = has_complete_fact or num_has_unit_in_text
                if has_unit_context:
                    category = ErrorAttributionCategory.GENERATION_DISTORTION
                    evidence_present = True
                else:
                    category = ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE
                    evidence_present = num_in_text or has_incomplete_fact
            elif claim.status == VerificationStatus.WRONG_PERIOD:
                if has_complete_fact:
                    category = ErrorAttributionCategory.GENERATION_DISTORTION
                    evidence_present = True
                elif has_incomplete_fact or num_in_text:
                    category = ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE
                    evidence_present = True
                else:
                    category = ErrorAttributionCategory.EXTRACTION_MISS
                    evidence_present = False
            elif has_complete_fact:
                category = ErrorAttributionCategory.GENERATION_DISTORTION
                evidence_present = True
            elif has_incomplete_fact or (num_in_text and not num_has_unit_in_text):
                category = ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE
                evidence_present = True
            elif num_in_text and num_has_unit_in_text:
                category = ErrorAttributionCategory.GENERATION_DISTORTION
                evidence_present = True
            else:
                category = ErrorAttributionCategory.EXTRACTION_MISS
                evidence_present = False

            item = ErrorAttributionItemV1(
                claim_text=claim.claim_text,
                verifier_status=claim.status.value,
                category=category,
                evidence_present_in_bundle=evidence_present,
                reason=claim.reason,
            )
            counts[category.value] += 1
            dumped = item.model_dump(mode="json")
            dumped["document_id"] = bundle.document_id
            dumped["error_type"] = category.value
            attributed_claims.append(dumped)

    total = sum(counts.values())

    def _pct(key: str) -> float:
        return round((counts[key] / total) * 100, 2) if total > 0 else 0.0

    return {
        "total_error_claims": total,
        "extraction_miss_count": counts[ErrorAttributionCategory.EXTRACTION_MISS.value],
        "generation_distortion_count": counts[ErrorAttributionCategory.GENERATION_DISTORTION.value],
        "context_unit_severance_count": counts[
            ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE.value
        ],
        "extraction_miss_pct": _pct(ErrorAttributionCategory.EXTRACTION_MISS.value),
        "generation_distortion_pct": _pct(ErrorAttributionCategory.GENERATION_DISTORTION.value),
        "context_unit_severance_pct": _pct(ErrorAttributionCategory.CONTEXT_UNIT_SEVERANCE.value),
        "attributed_claims": attributed_claims,
    }


# ---------------------------------------------------------------------------
# Probe 3: Noise Injection Robustness
# ---------------------------------------------------------------------------


def build_noisy_bundles(
    oracle_bundles: list[EvidenceBundleV1Contract],
    noise_pools: list[list[str]],
    noise_ratio: float,
    seed: int = 42,
    max_tokens: int = 1024,
    count_tokens: Callable[[str], int] | None = None,
) -> list[EvidenceBundleV1Contract]:
    """Inject a controlled ratio of noisy sentences into oracle bundles within max_tokens."""
    rng = random.Random(seed)
    token_fn = count_tokens or (lambda text: len(text.split()))
    noisy_bundles: list[EvidenceBundleV1Contract] = []

    for idx, bundle in enumerate(oracle_bundles):
        new_bundle = copy.deepcopy(bundle)
        pool = noise_pools[idx] if idx < len(noise_pools) else []
        if noise_ratio <= 0 or not pool:
            noisy_bundles.append(new_bundle)
            continue

        base_count = max(len(new_bundle.sentences), 1)
        num_noise = max(1, round(base_count * noise_ratio))
        sampled = rng.sample(pool, min(num_noise, len(pool)))

        current_tokens = new_bundle.tokens_used
        max_page = max((s.page for s in new_bundle.sentences), default=1)
        next_order = max((s.source_order for s in new_bundle.sentences), default=0) + 1

        for j, noise_txt in enumerate(sampled):
            est_tokens = token_fn(noise_txt)
            if current_tokens + est_tokens > max_tokens:
                break
            new_bundle.sentences.append(
                EvidenceSentenceV1(
                    document_id=new_bundle.document_id,
                    sentence_id=f"noise_{idx}_{j}",
                    page=max_page,
                    text=noise_txt,
                    salience_score=0.05,
                    source_order=next_order + j,
                )
            )
            current_tokens += est_tokens

        new_bundle.tokens_used = current_tokens
        noisy_bundles.append(new_bundle)

    return noisy_bundles


def summarize_noise_sensitivity(
    results_by_ratio: dict[float, dict[str, float]],
) -> list[dict[str, float]]:
    """Summarize Number Precision and Unsupported Claim Rate across noise ratios."""
    curve: list[dict[str, float]] = []
    for ratio in sorted(results_by_ratio.keys()):
        m = results_by_ratio[ratio]
        curve.append(
            {
                "noise_ratio": ratio,
                "number_precision": round(float(m.get("number_precision", 0.0)), 4),
                "unsupported_claim_rate": round(float(m.get("unsupported_claim_rate", 0.0)), 4),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# Probe 4: Counterfactual / Perturbation Check
# ---------------------------------------------------------------------------


def _replace_number_in_sentence(text: str, orig_val: Decimal, new_val: Decimal) -> str:
    """Replace a standalone occurrence of orig_val (plain or VN formatted) with new_val."""
    variants = _format_vietnamese_variants(orig_val)
    escaped = "|".join(re.escape(v) for v in variants)
    if orig_val < 0:
        pattern = re.compile(
            rf"(?P<prefix>\b(?:âm|lỗ)\s+|\(|-)(?<!\d)(?P<body>{escaped})(?!\d)(?P<close>\))?",
            re.IGNORECASE,
        )
    else:
        pattern = re.compile(rf"(?<!\d)(?<!-)(?P<body>{escaped})(?!\d)")

    def _sub(match: re.Match[str]) -> str:
        body = match.group("body")
        use_vn = ("," in body) or bool(re.fullmatch(r"\d{1,3}(?:\.\d{3})+", body))
        formatted = _format_perturbed_vn(new_val, use_vn_grouping=use_vn)
        if orig_val < 0:
            prefix = match.group("prefix") or ""
            close = match.group("close") or ""
            if prefix == "(" and close != ")":
                return match.group(0)
            return formatted
        return formatted

    return pattern.sub(_sub, text, count=1)


def build_perturbed_bundles(
    bundles: list[EvidenceBundleV1Contract],
    target_metrics: tuple[str, str] = ("revenue", "cfo"),
) -> tuple[list[EvidenceBundleV1Contract], list[dict[str, Any]]]:
    """Perturb 2 key metrics (double target_metrics[0], flip sign of target_metrics[1]) using Decimal."""
    perturbed_bundles: list[EvidenceBundleV1Contract] = []
    specs: list[dict[str, Any]] = []

    for bundle in bundles:
        new_bundle = copy.deepcopy(bundle)
        doc_changes: list[dict[str, str]] = []

        for fact in new_bundle.facts:
            metric = str(fact.get("metric", "")).strip()
            if metric not in target_metrics:
                continue
            orig_val = _parse_fact_decimal(fact.get("value", fact.get("normalized_value")))
            if orig_val is None:
                continue

            if metric == target_metrics[0]:
                new_val = orig_val * Decimal("2")
            else:
                new_val = -orig_val

            new_val_str = format(new_val, "f")
            if "value" in fact or "normalized_value" not in fact:
                fact["value"] = new_val_str
            if "normalized_value" in fact:
                fact["normalized_value"] = new_val_str

            doc_changes.append(
                {
                    "metric": metric,
                    "original_value": format(orig_val, "f"),
                    "perturbed_value": new_val_str,
                    "unit": str(fact.get("unit", fact.get("normalized_unit", ""))),
                }
            )

            for sent in new_bundle.sentences:
                updated = _replace_number_in_sentence(sent.text, orig_val, new_val)
                if updated != sent.text:
                    sent.text = updated

        perturbed_bundles.append(new_bundle)
        specs.append({"document_id": bundle.document_id, "changes": doc_changes})

    return perturbed_bundles, specs


def evaluate_perturbation_faithfulness(
    perturbed_summaries: list[SummaryDraftV1],
    perturbation_specs: list[dict[str, Any]],
    threshold: float = 0.85,
) -> dict[str, Any]:
    """Check whether generated summaries faithfully reflect perturbed values and signs (>= 85% target)."""
    if not perturbed_summaries or len(perturbed_summaries) != len(perturbation_specs):
        return {
            "total_samples": 0,
            "faithful_samples": 0,
            "evidence_faithfulness_rate": 0.0,
            "passed_threshold": False,
        }

    faithful_count = 0
    for summary, spec in zip(perturbed_summaries, perturbation_specs):
        full_text = " ".join(
            [
                summary.business_results,
                summary.financial_position_and_cash_flow,
                summary.main_drivers,
                summary.risks_and_watch_items,
            ]
        )
        changes = spec.get("changes", [])
        if not changes:
            continue

        extracted_numbers = _extract_signed_numbers_with_units(full_text)
        all_updated = True
        for ch in changes:
            target_val = _parse_fact_decimal(ch["perturbed_value"])
            if target_val is None:
                all_updated = False
                break
            target_unit = _parse_fact_unit(ch)
            matched = False
            for found_val, found_unit in extracted_numbers:
                if (found_val < 0) != (target_val < 0) and not (found_val == 0 and target_val == 0):
                    continue
                if target_unit is not None and found_unit is not None:
                    if values_match(
                        target_val,
                        target_unit,
                        found_val,
                        found_unit,
                        tolerance_ratio=Decimal("0.005"),
                        abs_tolerance=Decimal("0.01"),
                    ):
                        matched = True
                        break
                elif found_val == target_val or abs(found_val - target_val) <= Decimal("0.01"):
                    matched = True
                    break
            if not matched:
                all_updated = False
                break

        if all_updated:
            faithful_count += 1

    total = len(perturbed_summaries)
    rate = round(faithful_count / total, 4) if total > 0 else 0.0
    return {
        "total_samples": total,
        "faithful_samples": faithful_count,
        "evidence_faithfulness_rate": rate,
        "passed_threshold": rate >= threshold,
    }


def build_diagnostic_probe_report(
    *,
    system_name: str,
    total_documents: int,
    probe1: dict[str, float],
    probe2: dict[str, Any],
    noise_results: dict[float, dict[str, float]] | None = None,
    probe4: dict[str, Any] | None = None,
) -> DiagnosticProbeReportV1:
    """Assemble and validate a canonical `DiagnosticProbeReportV1` across Probes 1–4."""
    noise_curve: dict[str, float] = {}
    if noise_results:
        for ratio, metrics in sorted(noise_results.items()):
            key = f"{int(round(ratio * 100))}%"
            noise_curve[key] = round(float(metrics.get("number_precision", 0.0)), 4)

    attributions = [
        ErrorAttributionItemV1.model_validate(item) for item in probe2.get("attributed_claims", [])
    ]
    faithfulness = (
        float(probe4["evidence_faithfulness_rate"])
        if probe4 is not None and "evidence_faithfulness_rate" in probe4
        else None
    )
    return DiagnosticProbeReportV1(
        system_name=system_name,
        total_documents=total_documents,
        gold_fact_recall_at_budget=float(
            probe1.get("gold_fact_recall_at_budget", probe1.get("gold_fact_recall_1024", 0.0))
        ),
        section_coverage_rate=float(probe1.get("section_coverage_rate", 0.0)),
        error_attributions=attributions,
        noise_precision_curve=noise_curve,
        perturbation_faithfulness_rate=faithfulness,
    )
