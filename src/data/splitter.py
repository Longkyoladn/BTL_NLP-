"""Company-connected splits and leakage checks independent of model code."""

from __future__ import annotations

import hashlib
from typing import Any

from .deduplication import UnionFind
from .manifest import digest

SPLITS = ("train", "validation", "test")


def group_values(record: dict[str, Any]) -> dict[str, str | None]:
    metadata = record.get("metadata", {})
    return {
        "company_id": record.get("company_id"),
        "document_id": record.get("document_id"),
        "raw_checksum": record.get("provenance", {}).get("sha256"),
        "normalized_checksum": record.get("normalized_checksum"),
        **{key: metadata.get(key) for key in ("report_revision_group", "leakage_group")},
    }


def leakage_report(
    records: list[dict[str, Any]], assignments: dict[str, str], duplicates: dict[str, Any]
) -> dict[str, Any]:
    violations = []
    indexes: dict[tuple[str, str], set[str]] = {}
    known = {record["document_id"] for record in records}
    for record in records:
        split = assignments.get(record["document_id"])
        if split not in SPLITS:
            violations.append({"field": "assignment", "document_id": record["document_id"]})
            continue
        if record.get("exchange") == "HNX" and split == "test":
            violations.append({"field": "external_hnx_test", "document_id": record["document_id"]})
        for key, value in group_values(record).items():
            if value:
                indexes.setdefault((key, value), set()).add(split)
    for group in duplicates.get("groups", []):
        for identifier in group["document_ids"]:
            if identifier in assignments:
                indexes.setdefault(("duplicate_group", group["group_id"]), set()).add(
                    assignments[identifier]
                )
    by_company = {row["company_id"]: assignments.get(row["document_id"]) for row in records}
    for record in records:
        parent = record.get("metadata", {}).get("parent_company_id")
        if (
            parent
            and parent in by_company
            and assignments.get(record["document_id"]) != by_company[parent]
        ):
            violations.append({"field": "parent_company_id", "document_id": record["document_id"]})
        for related in record.get("metadata", {}).get("related_document_ids") or []:
            if related in known and assignments.get(record["document_id"]) != assignments.get(
                related
            ):
                violations.append(
                    {"field": "related_document_ids", "document_id": record["document_id"]}
                )
    violations.extend(
        {"field": key, "value": value, "splits": sorted(splits)}
        for (key, value), splits in indexes.items()
        if len(splits) > 1
    )
    return {"passed": not violations, "checked_documents": len(records), "violations": violations}


def create_splits(
    records: list[dict[str, Any]],
    duplicates: dict[str, Any],
    ratios: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    ratios = ratios or [0.8, 0.1, 0.1]
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-9:
        raise ValueError("Three positive split ratios must sum to 1")
    if not records or any(
        not row.get("training_ready") or row.get("corpus_status") != "main_eligible"
        for row in records
    ):
        raise ValueError(
            "NO_ELIGIBLE_MAIN_CORPUS: pending/quarantine/external data cannot enter main splits"
        )
    ids = [row["document_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated document IDs")
    groups = UnionFind(ids)
    lookup: dict[tuple[str, str], str] = {}
    companies: dict[str, str] = {}
    for record in records:
        identifier = record["document_id"]
        companies[record["company_id"]] = identifier
        for key, value in group_values(record).items():
            if value:
                token = key, value
                if token in lookup:
                    groups.union(identifier, lookup[token])
                lookup[token] = identifier
    for record in records:
        identifier = record["document_id"]
        parent = record.get("metadata", {}).get("parent_company_id")
        if parent in companies:
            groups.union(identifier, companies[parent])
        for related in record.get("metadata", {}).get("related_document_ids") or []:
            if related in groups.parents:
                groups.union(identifier, related)
    for duplicate in duplicates.get("groups", []):
        present = [
            identifier for identifier in duplicate["document_ids"] if identifier in groups.parents
        ]
        for identifier in present[1:]:
            groups.union(present[0], identifier)
    memberships: dict[str, list[str]] = {}
    for identifier in sorted(ids):
        memberships.setdefault(groups.find(identifier), []).append(identifier)
    if len(memberships) < 3:
        raise ValueError("TOO_FEW_INDEPENDENT_GROUPS: cannot make three credible splits")
    ordered = sorted(
        memberships.values(),
        key=lambda group: hashlib.sha256(f"{seed}:{','.join(group)}".encode()).hexdigest(),
    )
    # Allocate whole connected groups. Minimum one group per split.
    counts = [max(1, int(len(ordered) * ratio)) for ratio in ratios]
    while sum(counts) > len(ordered):
        largest = max(range(3), key=lambda index: counts[index])
        counts[largest] -= 1
    counts[0] += len(ordered) - sum(counts)
    assignments = {}
    offset = 0
    for split, count in zip(SPLITS, counts):
        for group in ordered[offset : offset + count]:
            assignments.update({identifier: split for identifier in group})
        offset += count
    report = leakage_report(records, assignments, duplicates)
    if not report["passed"]:
        raise ValueError(f"LEAKAGE_DETECTED: {report['violations']}")
    return {
        "seed": seed,
        "ratios": ratios,
        "ratio_status": "proposal",
        "group_count": len(ordered),
        "assignments": assignments,
        "leakage_report": report,
        "input_checksum": digest(sorted(records, key=lambda row: row["document_id"])),
        "duplicate_report_checksum": digest(duplicates),
        "annotation_status": "source_only_unlabeled",
        "statistics": {
            split: sum(value == split for value in assignments.values()) for split in SPLITS
        },
    }
