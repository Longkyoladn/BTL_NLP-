"""Inter-Annotator Agreement (Cohen's Kappa & Observed Agreement) for TV4."""

from collections import Counter


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> dict[str, float]:
    """Compute Observed Agreement and Cohen's Kappa between two annotators."""
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("Annotator label lists must be non-empty and of equal length.")

    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    all_cats = set(counts_a.keys()) | set(counts_b.keys())

    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in all_cats)
    if expected == 1.0:
        kappa = 1.0 if observed == 1.0 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    return {
        "observed_agreement": round(observed, 4),
        "cohens_kappa": round(kappa, 4),
    }


def evaluate_extractive_agreement(
    universe_ids: list[str],
    annotator_a_ids: list[str],
    annotator_b_ids: list[str],
) -> dict[str, float]:
    """Compute Cohen's Kappa for binary extractive sentence/cell selection."""
    set_a = set(annotator_a_ids)
    set_b = set(annotator_b_ids)
    labels_a = ["1" if uid in set_a else "0" for uid in universe_ids]
    labels_b = ["1" if uid in set_b else "0" for uid in universe_ids]
    return compute_cohens_kappa(labels_a, labels_b)
