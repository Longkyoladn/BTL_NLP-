"""Select whole sentences within a shared token budget."""

import math
from collections.abc import Callable

from .records import JsonObject

CORE_SECTIONS = frozenset({"KQKD", "CĐKT", "LCTT", "Thuyết minh"})


def count_whitespace_tokens(text: str) -> int:
    """Temporary counter for sentence text, independent of the BARTpho tokenizer."""
    return len(text.split())


def select_sentences(
    sentences: list[JsonObject],
    scores: dict[str, float],
    *,
    top_k: int,
    token_budget: int,
    min_salience: float = 0.0,
    count_tokens: Callable[[str], int] = count_whitespace_tokens,
    section_bonus: float = 0.0,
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
    if (
        isinstance(section_bonus, bool)
        or not isinstance(section_bonus, (int, float))
        or not math.isfinite(section_bonus)
        or section_bonus < 0
    ):
        raise ValueError("section_bonus must be a non-negative finite number")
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
    if section_bonus == 0.0:
        ranked = sorted(
            eligible,
            key=lambda sentence: (-scores[sentence["sentence_id"]], sentence["source_order"]),
        )
        selected: list[JsonObject] = []
        used = 0
        for sentence in ranked:
            scored_sentence = {**sentence, "salience_score": scores[sentence["sentence_id"]]}
            candidate = sorted([*selected, scored_sentence], key=lambda item: item["source_order"])
            cost = count_tokens("\n".join(item["text"] for item in candidate))
            if cost <= token_budget:
                selected, used = candidate, cost
                if len(selected) == top_k or used >= token_budget:
                    break
        return selected, used

    selected = []
    selected_ids: set[str] = set()
    covered_sections: set[str] = set()
    used = 0
    while len(selected) < top_k and used < token_budget:
        ranked = sorted(
            (s for s in eligible if s["sentence_id"] not in selected_ids),
            key=lambda s: (
                -(
                    scores[s["sentence_id"]]
                    + (
                        section_bonus
                        if s.get("section") in CORE_SECTIONS
                        and s.get("section") not in covered_sections
                        else 0.0
                    )
                ),
                s["source_order"],
            ),
        )
        picked = False
        for sentence in ranked:
            scored_sentence = {**sentence, "salience_score": scores[sentence["sentence_id"]]}
            candidate = sorted([*selected, scored_sentence], key=lambda item: item["source_order"])
            cost = count_tokens("\n".join(item["text"] for item in candidate))
            if cost <= token_budget:
                selected, used = candidate, cost
                selected_ids.add(sentence["sentence_id"])
                section = sentence.get("section")
                if isinstance(section, str) and section in CORE_SECTIONS:
                    covered_sections.add(section)
                picked = True
                break
        if not picked:
            break
    return selected, used
