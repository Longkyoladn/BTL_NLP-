"""Select whole sentences within a shared token budget."""

import math
import statistics
from collections.abc import Callable, Mapping

from .records import JsonObject
from .structural import source_summary_roles

CORE_SECTIONS = frozenset({"KQKD", "CĐKT", "LCTT", "Thuyết minh"})


def count_whitespace_tokens(text: str) -> int:
    """Temporary counter for sentence text, independent of the BARTpho tokenizer."""
    return len(text.split())


def _validate_non_negative_finite(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative finite number")


def select_sentences(
    sentences: list[JsonObject],
    scores: dict[str, float],
    *,
    top_k: int,
    token_budget: int,
    min_salience: float = 0.0,
    count_tokens: Callable[[str], int] = count_whitespace_tokens,
    section_bonus: float = 0.0,
    cost_alpha: float = 0.0,
    role_bonus: float = 0.0,
    sentence_costs: Mapping[str, int] | None = None,
    candidate_tokens: Callable[[list[JsonObject]], int] | None = None,
) -> tuple[list[JsonObject], int]:
    """Try higher scores first, break ties by source order and return source order."""
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if type(token_budget) is not int or token_budget < 0:
        raise ValueError("token_budget must be a non-negative integer")
    if (
        isinstance(min_salience, bool)
        or not isinstance(min_salience, (int, float))
        or not math.isfinite(min_salience)
    ):
        raise ValueError("min_salience must be a finite number")
    _validate_non_negative_finite("section_bonus", section_bonus)
    _validate_non_negative_finite("cost_alpha", cost_alpha)
    _validate_non_negative_finite("role_bonus", role_bonus)
    if any(not math.isfinite(score) for score in scores.values()):
        raise ValueError("Salience scores must be finite")
    if top_k == 0 or token_budget == 0:
        return [], 0

    eligible = [
        sentence
        for sentence in sentences
        if sentence["text"].strip()
        and scores.get(sentence["sentence_id"], -math.inf) >= min_salience
    ]
    if not eligible:
        return [], 0

    measure_candidate: Callable[[list[JsonObject]], int] = (
        (lambda cand: count_tokens("\n".join(item["text"] for item in cand)))
        if candidate_tokens is None
        else candidate_tokens
    )

    cost_divisors: dict[str, float] = {}
    if cost_alpha > 0.0:
        raw_costs = {
            s["sentence_id"]: max(
                1,
                int(sentence_costs[s["sentence_id"]])
                if sentence_costs is not None and s["sentence_id"] in sentence_costs
                else count_tokens(s["text"]),
            )
            for s in eligible
        }
        ref_cost = max(1.0, float(statistics.median(raw_costs.values())))
        cost_divisors = {
            sid: max(0.5, raw / ref_cost) ** cost_alpha for sid, raw in raw_costs.items()
        }

    if section_bonus == 0.0 and role_bonus == 0.0:
        ranked = sorted(
            eligible,
            key=lambda s: (
                -(
                    scores[s["sentence_id"]] / cost_divisors[s["sentence_id"]]
                    if cost_alpha > 0.0
                    else scores[s["sentence_id"]]
                ),
                s["source_order"],
            ),
        )
        selected: list[JsonObject] = []
        used = 0
        for sentence in ranked:
            scored_sentence = {**sentence, "salience_score": scores[sentence["sentence_id"]]}
            candidate = sorted([*selected, scored_sentence], key=lambda item: item["source_order"])
            cost = measure_candidate(candidate)
            if cost <= token_budget:
                selected, used = candidate, cost
                if len(selected) == top_k or used >= token_budget:
                    break
        return selected, used

    doc_len = max(1, len(sentences))
    roles_by_id: dict[str, frozenset[str]] = (
        {s["sentence_id"]: source_summary_roles(s, doc_len) for s in eligible}
        if role_bonus > 0.0
        else {}
    )
    available_roles: frozenset[str] = (
        frozenset().union(*roles_by_id.values()) if roles_by_id else frozenset()
    )

    selected = []
    selected_ids: set[str] = set()
    covered_sections: set[str] = set()
    covered_roles: set[str] = set()
    used = 0
    while len(selected) < top_k and used < token_budget:

        def _priority(s: JsonObject) -> tuple[float, int]:
            sid = s["sentence_id"]
            gain = scores[sid]
            if (
                section_bonus > 0.0
                and s.get("section") in CORE_SECTIONS
                and s.get("section") not in covered_sections
            ):
                gain += section_bonus
            if role_bonus > 0.0 and ((roles_by_id[sid] & available_roles) - covered_roles):
                gain += role_bonus
            if cost_alpha > 0.0:
                gain /= cost_divisors[sid]
            return (-gain, s["source_order"])

        ranked = sorted(
            (s for s in eligible if s["sentence_id"] not in selected_ids),
            key=_priority,
        )
        picked = False
        for sentence in ranked:
            sid = sentence["sentence_id"]
            scored_sentence = {**sentence, "salience_score": scores[sid]}
            candidate = sorted([*selected, scored_sentence], key=lambda item: item["source_order"])
            cost = measure_candidate(candidate)
            if cost <= token_budget:
                selected, used = candidate, cost
                selected_ids.add(sid)
                section = sentence.get("section")
                if isinstance(section, str) and section in CORE_SECTIONS:
                    covered_sections.add(section)
                if role_bonus > 0.0:
                    covered_roles.update(roles_by_id[sid] & available_roles)
                picked = True
                break
        if not picked:
            break
    return selected, used
