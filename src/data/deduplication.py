"""Exact and shingle-Jaccard duplicate candidates; never delete source files."""

from __future__ import annotations

import itertools
import re
from typing import Any

from .manifest import digest


class UnionFind:
    def __init__(self, ids: list[str]) -> None:
        self.parents = {identifier: identifier for identifier in ids}

    def find(self, key: str) -> str:
        if self.parents[key] != key:
            self.parents[key] = self.find(self.parents[key])
        return self.parents[key]

    def union(self, left: str, right: str) -> None:
        a, b = sorted((self.find(left), self.find(right)))
        self.parents[b] = a


def shingles(record: dict[str, Any], width: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", "\n".join(page["text"] for page in record["pages"]).lower())
    return (
        {tuple(words[i : i + width]) for i in range(max(1, len(words) - width + 1))}
        if words
        else set()
    )


def find_duplicates(
    records: list[dict[str, Any]], threshold: float = 0.85, width: int = 5
) -> dict[str, Any]:
    """All-pairs exact Jaccard for <=100 pilot docs; metadata does not trigger deletion."""
    if not 0 < threshold <= 1 or width < 1:
        raise ValueError("Invalid similarity configuration")
    if len(records) > 500:
        raise ValueError("Pilot Jaccard capped at 500; audit MinHash/LSH before corpus expansion")
    if len({row["document_id"] for row in records}) != len(records):
        raise ValueError("Repeated document IDs in processed manifest")
    signatures = {row["document_id"]: shingles(row, width) for row in records}
    groups = UnionFind(list(signatures))
    pairs = []
    for a, b in itertools.combinations(sorted(records, key=lambda row: row["document_id"]), 2):
        left, right = a["document_id"], b["document_id"]
        raw_equal = a["provenance"]["sha256"] == b["provenance"]["sha256"]
        content_equal = a["normalized_checksum"] == b["normalized_checksum"]
        first, second = signatures[left], signatures[right]
        total = len(first) + len(second)
        if (
            not raw_equal
            and not content_equal
            and min(len(first), len(second)) < threshold * max(len(first), len(second))
        ):
            continue
        intersection = len(first & second)
        similarity = intersection / (total - intersection) if total else 0.0
        if raw_equal or content_equal or similarity >= threshold:
            reason = (
                "raw_checksum"
                if raw_equal
                else "normalized_checksum"
                if content_equal
                else "near_jaccard"
            )
            groups.union(left, right)
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "similarity": similarity,
                    "reason": reason,
                    "review_required": not raw_equal,
                    "action": "link_for_leakage_only",
                }
            )
    memberships: dict[str, list[str]] = {}
    for identifier in sorted(signatures):
        memberships.setdefault(groups.find(identifier), []).append(identifier)
    output = [
        {
            "group_id": "dup-" + digest(ids)[:16],
            "document_ids": ids,
            "canonical_document_id": min(ids),
        }
        for ids in memberships.values()
        if len(ids) > 1
    ]
    return {
        "method": "exact_shingle_jaccard_pilot",
        "threshold": threshold,
        "shingle_width": width,
        "threshold_status": "initial_pending_review",
        "pairs": pairs,
        "groups": output,
    }
