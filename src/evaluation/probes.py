"""Diagnostic Probes (P1-P4) between TV2 (Extractor) and TV3 (Generator) for TV4."""

import copy
import random
import re
from collections import Counter
from decimal import Decimal
from typing import Any, Optional

from schemas.contracts import EvidenceBundleV1Contract, EvidenceSentenceV1
from src.evaluation.metrics import REQUIRED_SECTIONS
from src.verifier.normalizer import parse_unit, parse_vietnamese_number, values_match
from src.verifier.schemas import (
    SummaryDraftV1,
    UnitType,
    VerificationStatus,
    VerifiedSummaryV1,
)

_SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "business_results": ("doanh thu", "lợi nhuận", "biên lợi nhuận", "kết quả kinh doanh"),
    "financial_position_and_cash_flow": (
        "tổng tài sản",
        "nợ phải trả",
        "nợ vay",
        "vốn chủ sở hữu",
        "lưu chuyển tiền",
        "dòng tiền",
    ),
    "main_drivers": ("nguyên nhân", "giải trình", "động lực", "nhờ", "do "),
    "risks_and_watch_items": ("rủi ro", "lưu ý", "hàng tồn kho", "phải thu", "lãi vay"),
}


def _bundle_text(bundle: EvidenceBundleV1Contract) -> str:
    return " ".join(s.text for s in bundle.sentences)


def _bundle_sentence_ids(bundle: EvidenceBundleV1Contract) -> set[str]:
    return {s.sentence_id for s in bundle.sentences}


# ---------------------------------------------------------------------------
# Probe 1: Information Bottleneck & Section Balance
# ---------------------------------------------------------------------------


def evaluate_information_bottleneck(
    bundles: list[EvidenceBundleV1Contract],
    gold_records: list[dict[str, Any]],
) -> dict[str, float]:
    """Measure TV2 information retention within the 1024-token budget."""
    if not bundles or len(bundles) != len(gold_records):
        return {
            "gold_fact_recall_1024": 0.0,
            "sentence_recall_1024": 0.0,
            "sentence_f1_1024": 0.0,
            "section_coverage_rate": 0.0,
        }

    fact_recalls: list[float] = []
    sent_recalls: list[float] = []
    sent_f1s: list[float] = []
    full_section_count = 0

    for bundle, gold in zip(bundles, gold_records):
        # 1. Gold Fact Recall@1024
        gold_facts = gold.get("facts", [])
        bundle_facts = bundle.facts
        bundle_fact_metrics = {str(f.get("metric", "")) for f in bundle_facts}
        bundle_txt_lower = _bundle_text(bundle).lower()

        if gold_facts:
            matched_facts = 0
            for gf in gold_facts:
                g_metric = str(gf.get("metric", ""))
                g_val = parse_vietnamese_number(str(gf.get("value", "")))
                g_unit_raw = str(gf.get("unit", ""))
                g_unit = parse_unit(g_unit_raw) or (
                    UnitType(g_unit_raw) if g_unit_raw in {u.value for u in UnitType} else None
                )
                in_facts = False
                if g_metric in bundle_fact_metrics and g_val is not None and g_unit is not None:
                    for bf in bundle_facts:
                        if str(bf.get("metric", "")) == g_metric:
                            b_val = parse_vietnamese_number(str(bf.get("value", "")))
                            b_unit_raw = str(bf.get("unit", ""))
                            b_unit = parse_unit(b_unit_raw) or (
                                UnitType(b_unit_raw)
                                if b_unit_raw in {u.value for u in UnitType}
                                else None
                            )
                            if (
                                b_val is not None
                                and b_unit is not None
                                and values_match(g_val, g_unit, b_val, b_unit)
                            ):
                                in_facts = True
                                break
                if in_facts or (g_metric and g_metric in bundle_txt_lower):
                    matched_facts += 1
            fact_recalls.append(matched_facts / len(gold_facts))
        else:
            fact_recalls.append(1.0)

        # 2. Sentence Recall@1024 & F1
        pred_ids = _bundle_sentence_ids(bundle)
        gold_ids = set(gold.get("gold_extractive_ids", []))
        if gold_ids:
            tp = len(pred_ids & gold_ids)
            rec = tp / len(gold_ids)
            prec = tp / len(pred_ids) if pred_ids else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            sent_recalls.append(rec)
            sent_f1s.append(f1)
        else:
            sent_recalls.append(1.0)
            sent_f1s.append(1.0)

        # 3. Section Coverage Rate (all 4 sections represented)
        covered_sections = sum(
            1
            for sec in REQUIRED_SECTIONS
            if any(kw in bundle_txt_lower for kw in _SECTION_KEYWORDS[sec])
        )
        if covered_sections == len(REQUIRED_SECTIONS):
            full_section_count += 1

    n = len(bundles)
    return {
        "gold_fact_recall_1024": round(sum(fact_recalls) / n, 4),
        "sentence_recall_1024": round(sum(sent_recalls) / n, 4),
        "sentence_f1_1024": round(sum(sent_f1s) / n, 4),
        "section_coverage_rate": round(full_section_count / n, 4),
    }


# ---------------------------------------------------------------------------
# Probe 2: Error Attribution Matrix (Type A / B / C)
# ---------------------------------------------------------------------------


def attribute_verification_errors(
    verified_summaries: list[VerifiedSummaryV1],
    bundles: list[EvidenceBundleV1Contract],
) -> dict[str, Any]:
    """Attribute non-verified claims to Type A (extraction_miss), B (generation_distortion), or C (context_unit_severance)."""
    counts: Counter[str] = Counter()
    attributed_claims: list[dict[str, str]] = []

    for vs, bundle in zip(verified_summaries, bundles):
        bundle_txt = _bundle_text(bundle)
        bundle_txt_lower = bundle_txt.lower()
        bundle_metrics = {str(f.get("metric", "")) for f in bundle.facts}

        for claim in vs.claim_results:
            if claim.status == VerificationStatus.VERIFIED:
                continue

            metric = claim.extracted_metric or ""
            has_fact_in_bundle = metric in bundle_metrics

            # Check if raw number appears in bundle sentences
            num_str = (
                str(abs(claim.extracted_value))
                if claim.extracted_value is not None
                else ""
            )
            num_in_text = bool(num_str and num_str in bundle_txt)

            if claim.status == VerificationStatus.AMBIGUOUS_UNIT or (
                not has_fact_in_bundle and num_in_text
            ):
                err_type = "context_unit_severance"
            elif has_fact_in_bundle:
                err_type = "generation_distortion"
            elif not num_in_text and not has_fact_in_bundle:
                err_type = "extraction_miss"
            else:
                # Fallback: check if unit/period context is missing in text
                has_unit_kw = any(
                    u in bundle_txt_lower for u in ("tỷ", "triệu", "nghìn", "đồng", "%")
                )
                err_type = (
                    "generation_distortion"
                    if has_unit_kw
                    else "context_unit_severance"
                )

            counts[err_type] += 1
            attributed_claims.append(
                {
                    "document_id": bundle.document_id,
                    "claim_text": claim.claim_text,
                    "verifier_status": claim.status.value,
                    "error_type": err_type,
                    "reason": claim.reason,
                }
            )

    total = sum(counts.values())
    pct = lambda k: round((counts[k] / total) * 100, 2) if total > 0 else 0.0

    return {
        "total_error_claims": total,
        "extraction_miss_count": counts["extraction_miss"],
        "generation_distortion_count": counts["generation_distortion"],
        "context_unit_severance_count": counts["context_unit_severance"],
        "extraction_miss_pct": pct("extraction_miss"),
        "generation_distortion_pct": pct("generation_distortion"),
        "context_unit_severance_pct": pct("context_unit_severance"),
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
) -> list[EvidenceBundleV1Contract]:
    """Inject a controlled ratio of noisy sentences into oracle bundles within max_tokens."""
    rng = random.Random(seed)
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
            est_tokens = len(noise_txt.split())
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
                "unsupported_claim_rate": round(
                    float(m.get("unsupported_claim_rate", 0.0)), 4
                ),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# Probe 4: Counterfactual / Perturbation Check
# ---------------------------------------------------------------------------


def build_perturbed_bundles(
    bundles: list[EvidenceBundleV1Contract],
    target_metrics: tuple[str, str] = ("revenue", "cfo"),
) -> tuple[list[EvidenceBundleV1Contract], list[dict[str, Any]]]:
    """Perturb 2 key metrics (double revenue, flip sign of cfo) using Decimal."""
    perturbed_bundles: list[EvidenceBundleV1Contract] = []
    specs: list[dict[str, Any]] = []

    for bundle in bundles:
        new_bundle = copy.deepcopy(bundle)
        doc_changes: list[dict[str, str]] = []

        for fact in new_bundle.facts:
            metric = str(fact.get("metric", ""))
            if metric not in target_metrics:
                continue
            orig_val = parse_vietnamese_number(str(fact.get("value", "")))
            if orig_val is None:
                continue

            if metric == target_metrics[0]:
                new_val = orig_val * Decimal("2")
            else:
                new_val = -orig_val

            fact["value"] = str(new_val)
            doc_changes.append(
                {
                    "metric": metric,
                    "original_value": str(orig_val),
                    "perturbed_value": str(new_val),
                    "unit": str(fact.get("unit", "")),
                }
            )

            # Also update matching number in bundle sentences if present
            orig_str = str(orig_val)
            new_str = str(new_val)
            for sent in new_bundle.sentences:
                if orig_str in sent.text:
                    sent.text = sent.text.replace(orig_str, new_str, 1)

        perturbed_bundles.append(new_bundle)
        specs.append({"document_id": bundle.document_id, "changes": doc_changes})

    return perturbed_bundles, specs


def evaluate_perturbation_faithfulness(
    perturbed_summaries: list[SummaryDraftV1],
    perturbation_specs: list[dict[str, Any]],
    threshold: float = 0.85,
) -> dict[str, Any]:
    """Check whether generated summaries faithfully reflect perturbed values (>= 85% target)."""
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

        all_updated = True
        for ch in changes:
            target_val = Decimal(ch["perturbed_value"])
            # Check both standard and Vietnamese formatted number
            abs_val = abs(target_val)
            candidates = {
                str(target_val),
                str(target_val).replace(".", ","),
                str(abs_val),
                str(abs_val).replace(".", ","),
            }
            if target_val < 0:
                has_neg_context = bool(
                    re.search(r"\b(?:âm|lỗ)\b|\(-?\d|-\d", full_text.lower())
                )
                if not (has_neg_context and any(c in full_text for c in candidates)):
                    all_updated = False
                    break
            else:
                if not any(c in full_text for c in candidates):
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
