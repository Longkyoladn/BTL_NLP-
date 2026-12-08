"""Stage-level and end-to-end evaluation metrics for Extractor, Generator, and Verifier."""

from collections import Counter
from typing import Any, Optional

VERIFIER_LABELS: list[str] = [
    "verified",
    "unsupported",
    "conflict",
    "ambiguous_unit",
    "wrong_period",
]

REQUIRED_SECTIONS: list[str] = [
    "business_results",
    "financial_position_and_cash_flow",
    "main_drivers",
    "risks_and_watch_items",
]


def evaluate_extractor(
    predicted_ids: list[str],
    gold_extractive_ids: list[str],
    fact_evidence_ids: Optional[list[str]] = None,
    token_budget_ids: Optional[list[str]] = None,
) -> dict[str, float]:
    """Compute Precision, Recall, F1, Recall@token_budget, and Fact Coverage."""
    pred_set = set(predicted_ids)
    gold_set = set(gold_extractive_ids)

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    budget_set = set(token_budget_ids) if token_budget_ids is not None else pred_set
    recall_at_budget = len(budget_set & gold_set) / len(gold_set) if gold_set else 0.0

    if fact_evidence_ids:
        fact_set = set(fact_evidence_ids)
        fact_coverage = len(pred_set & fact_set) / len(fact_set)
    else:
        fact_coverage = recall

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "recall_at_token_budget": round(recall_at_budget, 4),
        "fact_coverage": round(fact_coverage, 4),
    }


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _rouge_n_f1(pred_tokens: list[str], ref_tokens: list[str], n: int) -> float:
    pred_ng = _ngrams(pred_tokens, n)
    ref_ng = _ngrams(ref_tokens, n)
    if not pred_ng or not ref_ng:
        return 0.0
    overlap = sum((pred_ng & ref_ng).values())
    p = overlap / sum(pred_ng.values())
    r = overlap / sum(ref_ng.values())
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for token_a in a:
        prev = 0
        for j, token_b in enumerate(b, start=1):
            temp = dp[j]
            if token_a == token_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def _rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    p = lcs / len(pred_tokens)
    r = lcs / len(ref_tokens)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _check_format_compliance(summary_dict: dict[str, Any]) -> bool:
    for sec in REQUIRED_SECTIONS:
        val = summary_dict.get(sec, "")
        if not isinstance(val, str) or not val.strip():
            return False
    total_words = sum(len(str(summary_dict[sec]).split()) for sec in REQUIRED_SECTIONS)
    return 250 <= total_words <= 400


def evaluate_generator(
    predictions: list[dict[str, Any]],
    references: list[str],
) -> dict[str, Any]:
    """Evaluate Generator format compliance, ROUGE-1/2/L, and BERTScore (with explicit mode)."""
    if not predictions or len(predictions) != len(references):
        return {
            "format_compliance_rate": 0.0,
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "bertscore_f1": 0.0,
            "bertscore_mode": "empty",
        }

    compliant = sum(1 for p in predictions if _check_format_compliance(p))
    compliance_rate = compliant / len(predictions)

    pred_texts = [
        " ".join(str(p.get(sec, "")).strip() for sec in REQUIRED_SECTIONS).strip()
        for p in predictions
    ]

    r1_scores, r2_scores, rl_scores = [], [], []
    for pred_txt, ref_txt in zip(pred_texts, references):
        pt = pred_txt.lower().split()
        rt = ref_txt.lower().split()
        r1_scores.append(_rouge_n_f1(pt, rt, 1))
        r2_scores.append(_rouge_n_f1(pt, rt, 2))
        rl_scores.append(_rouge_l_f1(pt, rt))

    # Optional heavy BERTScore with explicit fallback mode so reports never mislabel ROUGE-1
    bert_f1 = 0.0
    bertscore_mode = "bert_score"
    try:
        from bert_score import score as bert_score_fn  # type: ignore[import-not-found]

        _, _, f1_tensor = bert_score_fn(pred_texts, references, lang="vi", verbose=False)
        bert_f1 = float(f1_tensor.mean().item())
    except Exception:
        bert_f1 = sum(r1_scores) / len(r1_scores)
        bertscore_mode = "rouge1_fallback"

    return {
        "format_compliance_rate": round(compliance_rate, 4),
        "rouge1": round(sum(r1_scores) / len(r1_scores), 4),
        "rouge2": round(sum(r2_scores) / len(r2_scores), 4),
        "rougeL": round(sum(rl_scores) / len(rl_scores), 4),
        "bertscore_f1": round(bert_f1, 4),
        "bertscore_mode": bertscore_mode,
    }


def evaluate_verifier(
    expected_statuses: list[str],
    actual_statuses: list[str],
    overall_statuses: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compute Number Precision/Recall/F1, Unsupported Rate, Rejection Rate, and 5x5 Confusion Matrix."""
    matrix: dict[str, dict[str, int]] = {
        exp: {act: 0 for act in VERIFIER_LABELS} for exp in VERIFIER_LABELS
    }

    for exp, act in zip(expected_statuses, actual_statuses):
        if exp in matrix and act in matrix[exp]:
            matrix[exp][act] += 1

    tp = matrix["verified"]["verified"]
    fp = sum(matrix[exp]["verified"] for exp in VERIFIER_LABELS if exp != "verified")
    fn = sum(matrix["verified"][act] for act in VERIFIER_LABELS if act != "verified")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    total = len(actual_statuses)
    unsupported_rate = (
        sum(1 for s in actual_statuses if s == "unsupported") / total if total > 0 else 0.0
    )

    if overall_statuses:
        rejection_rate = sum(1 for s in overall_statuses if s == "REJECTED") / len(overall_statuses)
    else:
        rejection_rate = sum(1 for s in actual_statuses if s != "verified") / total if total > 0 else 0.0

    return {
        "number_precision": round(precision, 4),
        "number_recall": round(recall, 4),
        "number_f1": round(f1, 4),
        "unsupported_claim_rate": round(unsupported_rate, 4),
        "rejection_rate": round(rejection_rate, 4),
        "confusion_matrix": matrix,
    }
