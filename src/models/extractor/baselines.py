"""Rank sentences using their position or a TF-IDF similarity graph."""

import math
import re
from collections import Counter, defaultdict
from heapq import nlargest

from .records import JsonObject


def lead_k_scores(sentences: list[JsonObject]) -> dict[str, float]:
    """Give earlier sentences higher scores. The selector applies k and the budget."""
    ordered = sorted(
        (sentence for sentence in sentences if sentence["text"].strip()),
        key=lambda sentence: sentence["source_order"],
    )
    return {sentence["sentence_id"]: 1.0 / rank for rank, sentence in enumerate(ordered, start=1)}


def textrank_scores(sentences: list[JsonObject], neighbors: int = 8) -> dict[str, float] | None:
    """Return TextRank scores, or None if TF-IDF produces no usable graph edges."""
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("textrank_neighbors must be a positive integer")

    ordered = sorted(
        (sentence for sentence in sentences if sentence["text"].strip()),
        key=lambda sentence: sentence["source_order"],
    )
    terms = [Counter(re.findall(r"\w+", sentence["text"].casefold())) for sentence in ordered]
    size = len(terms)
    frequency: Counter[str] = Counter()
    for counts in terms:
        frequency.update(counts.keys())

    # Unit-length TF-IDF vectors make the dot product equal to cosine similarity.
    vectors = []
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for index, counts in enumerate(terms):
        weights = {
            term: count * (1.0 + math.log((1 + size) / (1 + frequency[term])))
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        vector = {term: weight / norm for term, weight in weights.items()}
        vectors.append(vector)
        for term, weight in vector.items():
            postings[term].append((index, weight))

    # Accumulate one row of the graph at a time, then keep its strongest neighbors.
    graph = []
    for index, vector in enumerate(vectors):
        similarities: dict[int, float] = defaultdict(float)
        for term, weight in vector.items():
            for other, other_weight in postings[term]:
                if other != index:
                    similarities[other] += weight * other_weight
        nearest = nlargest(neighbors, similarities, key=lambda other: (similarities[other], -other))
        total = sum(similarities[other] for other in nearest)
        graph.append([(other, similarities[other] / total) for other in nearest])

    if not any(graph):
        return None
    scores = [1.0 / size] * size
    damping = 0.85
    for _ in range(150):
        dangling = sum(score for score, edges in zip(scores, graph) if not edges)
        updated = [(1 - damping + damping * dangling) / size] * size
        for score, edges in zip(scores, graph):
            for other, weight in edges:
                updated[other] += damping * score * weight
        change = sum(abs(new - previous) for new, previous in zip(updated, scores))
        scores = updated
        if change <= 1e-8:
            break

    return {sentence["sentence_id"]: score for sentence, score in zip(ordered, scores)}


def score_baseline(
    method: str, sentences: list[JsonObject], neighbors: int
) -> tuple[str, dict[str, float]]:
    if method == "textrank":
        scores = textrank_scores(sentences, neighbors)
        if scores is not None:
            return method, scores
    return "lead-k", lead_k_scores(sentences)
