"""Windowed sentence extraction data with explicit label and padding masks."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .records import JsonObject, load_document, validate_document
from .structural import FEATURE_COUNT, sentence_features
from .tokenizer import PAD_ID, Vocabulary


@dataclass(frozen=True)
class SentenceLabel:
    value: int
    status: Literal["reviewed", "synthetic", "pending"]

    def __post_init__(self) -> None:
        if type(self.value) is not int or self.value not in (0, 1):
            raise ValueError("Sentence labels must be integer 0 or 1")
        if self.status not in ("reviewed", "synthetic", "pending"):
            raise ValueError("Unknown sentence label status")


@dataclass
class SentenceWindow:
    document_id: str
    start: int
    sentences: list[JsonObject]
    token_ids: list[list[int]]
    labels: list[int | None]
    document_sentence_count: int | None = None


@dataclass
class SentenceBatch:
    token_ids: Tensor
    token_mask: Tensor
    sentence_mask: Tensor
    labels: Tensor
    label_mask: Tensor
    windows: list[SentenceWindow]
    structural_features: Tensor | None = None

    def model_inputs(self, device: torch.device) -> tuple[Tensor, ...]:
        inputs: tuple[Tensor, ...] = (self.token_ids, self.token_mask, self.sentence_mask)
        if self.structural_features is not None:
            inputs += (self.structural_features,)
        return tuple(tensor.to(device) for tensor in inputs)


class ExtractorDataset(Dataset[SentenceWindow]):
    """Consume tokenized windows and optional labels scoped to these documents."""

    def __init__(
        self,
        records: Iterable[JsonObject],
        vocabulary: Vocabulary,
        labels: Mapping[tuple[str, str], SentenceLabel] | None = None,
        *,
        synthetic: bool = False,
        window_size: int = 128,
        overlap: int = 32,
        max_tokens: int = 128,
    ) -> None:
        if not 0 <= overlap < window_size or max_tokens < 1:
            raise ValueError("Require 0 <= overlap < window_size and max_tokens >= 1")
        annotations = labels if labels is not None else {}
        known_ids: set[tuple[str, str]] = set()
        document_ids: set[str] = set()
        accepted_status = "synthetic" if synthetic else "reviewed"
        self._windows: list[SentenceWindow] = []

        for record in records:
            validate_document(record)
            document_id = record["document_id"]
            if document_id in document_ids:
                raise ValueError(f"Duplicate document_id: {document_id}")
            document_ids.add(document_id)
            metadata = record.get("metadata") or {}
            if (metadata.get("synthetic") is True) != synthetic:
                raise ValueError(f"{document_id} does not match dataset synthetic mode")

            sentences = sorted(record["sentences"], key=lambda item: item["source_order"])
            tokens = [vocabulary.encode(sentence["text"])[:max_tokens] for sentence in sentences]
            values: list[int | None] = []
            for sentence in sentences:
                key = (document_id, sentence["sentence_id"])
                known_ids.add(key)
                annotation = annotations.get(key)
                if annotation is None or annotation.status == "pending":
                    values.append(None)
                elif annotation.status != accepted_status:
                    raise ValueError(f"{key} label status does not match dataset mode")
                else:
                    values.append(annotation.value)

            for start in range(0, len(sentences), window_size - overlap):
                end = start + window_size
                self._windows.append(
                    SentenceWindow(
                        document_id,
                        start,
                        sentences[start:end],
                        tokens[start:end],
                        values[start:end],
                        len(sentences),
                    )
                )
                if end >= len(sentences):
                    break

        if unknown_ids := annotations.keys() - known_ids:
            raise ValueError(f"Label reference has no matching sentence: {min(unknown_ids)}")

    @classmethod
    def from_files(
        cls,
        paths: Iterable[Path],
        vocabulary: Vocabulary,
        labels: Mapping[tuple[str, str], SentenceLabel] | None = None,
        *,
        synthetic: bool = False,
        window_size: int = 128,
        overlap: int = 32,
        max_tokens: int = 128,
    ) -> "ExtractorDataset":
        return cls(
            (load_document(path) for path in paths),
            vocabulary,
            labels,
            synthetic=synthetic,
            window_size=window_size,
            overlap=overlap,
            max_tokens=max_tokens,
        )

    def __len__(self) -> int:
        return len(self._windows)

    def __iter__(self) -> Iterator[SentenceWindow]:
        return iter(self._windows)

    def __getitem__(self, index: int) -> SentenceWindow:
        return self._windows[index]


def collate_windows(
    windows: Sequence[SentenceWindow], *, use_structural_features: bool = False
) -> SentenceBatch:
    if not windows:
        raise ValueError("Cannot collate an empty batch")
    if any(
        not len(window.sentences) == len(window.token_ids) == len(window.labels)
        for window in windows
    ):
        raise ValueError("Window sentences, token IDs and labels must be aligned")
    sentence_count = max(1, max(len(window.sentences) for window in windows))
    token_count = max(
        1, max((len(ids) for window in windows for ids in window.token_ids), default=0)
    )
    token_ids = torch.full((len(windows), sentence_count, token_count), PAD_ID, dtype=torch.long)
    token_mask = torch.zeros_like(token_ids, dtype=torch.bool)
    labels = torch.zeros((len(windows), sentence_count), dtype=torch.float32)
    label_mask = torch.zeros_like(labels, dtype=torch.bool)
    features = (
        labels.new_zeros((len(windows), sentence_count, FEATURE_COUNT))
        if use_structural_features
        else None
    )

    for row, window in enumerate(windows):
        if features is not None and window.sentences:
            if window.document_sentence_count is None or window.document_sentence_count < 1:
                raise ValueError("M3b needs the full document sentence count")
            features[row, : len(window.sentences)] = torch.tensor(
                [sentence_features(s, window.document_sentence_count) for s in window.sentences]
            )
        for col, (ids, label) in enumerate(zip(window.token_ids, window.labels, strict=True)):
            if ids:
                token_ids[row, col, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                token_mask[row, col, : len(ids)] = True
                if label is not None:
                    labels[row, col] = float(label)
                    label_mask[row, col] = True

    sentence_mask = token_mask.any(dim=-1)
    if features is not None:
        features.masked_fill_(~sentence_mask.unsqueeze(-1), 0)
    return SentenceBatch(
        token_ids, token_mask, sentence_mask, labels, label_mask, list(windows), features
    )


def owning_windows(windows: Iterable[SentenceWindow]) -> dict[tuple[str, str], int]:
    """Pick a window start for each valid sentence, independently of labels."""
    ranks: dict[tuple[str, str], tuple[int, int]] = {}
    for window in windows:
        valid = [
            sentence["sentence_id"]
            for sentence, ids in zip(window.sentences, window.token_ids, strict=True)
            if ids
        ]
        for index, sentence_id in enumerate(valid):
            key = (window.document_id, sentence_id)
            rank = (min(index, len(valid) - 1 - index), -window.start)
            if key not in ranks or rank > ranks[key]:
                ranks[key] = rank
    return {key: -rank[1] for key, rank in ranks.items()}
