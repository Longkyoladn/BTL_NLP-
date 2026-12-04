"""Select whole sentences within a shared token budget."""

import math
from collections.abc import Callable

from .records import JsonObject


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
    if any(not math.isfinite(score) for score in scores.values()):
        raise ValueError("Salience scores must be finite")
    if top_k == 0 or token_budget == 0:
        return [], 0

    ranked = sorted(
        (
            sentence
            for sentence in sentences
            if sentence["text"].strip()
            and scores.get(sentence["sentence_id"], -math.inf) >= min_salience
        ),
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
            if len(selected) == top_k:
                break
    return selected, used
