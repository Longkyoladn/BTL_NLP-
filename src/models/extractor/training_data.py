"""Temporary TV2 manifest adapter and labeled synthetic smoke data."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .dataset import ExtractorDataset, SentenceLabel
from .records import JsonObject, load_document
from .tokenizer import Vocabulary


@dataclass
class TrainingData:
    train: ExtractorDataset
    validation: ExtractorDataset
    vocabulary: Vocabulary
    fingerprint: str


def _check_split_overlap(records: list[JsonObject], splits: dict[str, str]) -> None:
    groups: dict[tuple[str, str], str] = {}
    for record in records:
        split = splits[record["document_id"]]
        metadata = record.get("metadata") or {}
        provenance = record.get("provenance") or {}
        text = "\n".join(
            " ".join(sentence["text"].casefold().split())
            for sentence in sorted(record["sentences"], key=lambda item: item["source_order"])
            if sentence["text"].strip()
        )
        keys = [
            ("company_id", record.get("company_id")),
            ("company_id", metadata.get("parent_company_id")),
            ("raw checksum", provenance.get("sha256")),
            ("normalized checksum", record.get("normalized_checksum")),
            ("revision group", metadata.get("report_revision_group")),
            ("leakage group", metadata.get("leakage_group")),
            ("sentence text", hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None),
        ]
        for kind, value in keys:
            if (
                isinstance(value, str)
                and value
                and groups.setdefault((kind, value), split) != split
            ):
                raise ValueError(f"Split overlap by {kind}")
        for related in metadata.get("related_document_ids") or []:
            if related in splits and splits[related] != split:
                raise ValueError("Split overlap by related document ID")


def synthetic_examples() -> tuple[
    list[JsonObject], dict[str, str], dict[tuple[str, str], SentenceLabel]
]:
    splits: dict[str, str] = {}
    records: list[JsonObject] = []
    labels: dict[tuple[str, str], SentenceLabel] = {}
    # Financial keywords are positive and filler is negative by synthetic convention.
    texts = ["doanh thu tăng", "phụ lục biên bản", "  ", "lợi nhuận tăng", "đọc thêm"]
    for i in range(16):
        identifier = f"synthetic-{i}"
        sentences: list[JsonObject] = [
            {
                "sentence_id": f"s{j}",
                "source_order": j,
                "page": 1,
                "text": f"{text} {i}" if text.strip() else text,
            }
            for j, text in enumerate(texts)
        ]
        records.append(
            {
                "schema_version": "1",
                "document_id": identifier,
                "metadata": {"synthetic": True},
                "pages": [{"page": 1, "text": "\n".join(item["text"] for item in sentences)}],
                "sentences": sentences,
            }
        )
        splits[identifier] = "train" if i < 12 else "validation"
        for j, value in ((0, 1), (1, 0), (3, 1)):
            labels[identifier, f"s{j}"] = SentenceLabel(value, "synthetic")
    return records, splits, labels


def load_training_data(
    manifest: Path | None, *, window_size: int, overlap: int, max_tokens: int
) -> TrainingData:
    synthetic = manifest is None
    splits: dict[str, str] = {}
    records: list[JsonObject] = []
    labels: dict[tuple[str, str], SentenceLabel] = {}
    if manifest is None:
        records, splits, labels = synthetic_examples()
    else:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or any(
            not isinstance(payload.get(key), list)
            or any(not isinstance(row, dict) for row in payload[key])
            for key in ("documents", "labels")
        ):
            raise ValueError("Manifest must contain documents and labels arrays of objects")
        for row in payload["documents"]:
            split = row["split"]
            if split not in ("train", "validation"):
                raise ValueError("Training manifest accepts only train and validation records")
            record = load_document(manifest.parent / row["path"])
            identifier = record["document_id"]
            if identifier in splits:
                raise ValueError(f"Duplicate manifest document_id: {identifier}")
            if (
                record.get("training_ready") is not True
                or record.get("corpus_status") != "main_eligible"
                or record.get("processing_status") != "success"
            ):
                raise ValueError(f"{identifier} is not eligible for official training")
            company = record.get("company_id")
            if not isinstance(company, str) or not company.strip():
                raise ValueError(f"{identifier} does not have an eligible company_id")
            records.append(record)
            splits[identifier] = split
        _check_split_overlap(records, splits)
        for row in payload["labels"]:
            key = (row["document_id"], row["sentence_id"])
            if key[0] not in splits or key in labels or row["status"] != "reviewed":
                raise ValueError(f"Expected a unique reviewed label for a manifest record: {key}")
            labels[key] = SentenceLabel(row["value"], "reviewed")

    vocabulary = Vocabulary.from_training_records(records, splits)
    train, validation = (
        ExtractorDataset(
            (record for record in records if splits[record["document_id"]] == split),
            vocabulary,
            {key: label for key, label in labels.items() if splits[key[0]] == split},
            synthetic=synthetic,
            window_size=window_size,
            overlap=overlap,
            max_tokens=max_tokens,
        )
        for split in ("train", "validation")
    )
    if not synthetic:
        supervised = {
            window.document_id
            for dataset in (train, validation)
            for window in dataset
            if any(
                ids and label is not None
                for ids, label in zip(window.token_ids, window.labels, strict=True)
            )
        }
        if unsupervised := splits.keys() - supervised:
            raise ValueError(f"{min(unsupervised)} needs a valid reviewed sentence label")
        if not validation:
            raise ValueError("Official validation split needs valid reviewed sentence labels")
    serialized = json.dumps(
        [
            records,
            splits,
            [[*key, label.value, label.status] for key, label in sorted(labels.items())],
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    return TrainingData(
        train, validation, vocabulary, hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    )
