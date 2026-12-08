"""Vietnamese tokenization and a vocabulary fitted on the train split."""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .records import JsonObject, validate_document

PAD = "<PAD>"
UNK = "<UNK>"
PAD_ID = 0
UNK_ID = 1

# Keep common financial literals in one piece without guessing their numeric value.
_NUMBER = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,]\d+)*%?"
_TOKENS = re.compile(
    rf"\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}"
    rf"|\({_NUMBER}\)|(?:(?<!\w)[+−-])?{_NUMBER}(?!\w)|\w+|[^\w\s]"
)


def tokenize(text: str) -> list[str]:
    """Keep diacritics, number separators, signs, percentages and currency symbols."""
    return _TOKENS.findall(unicodedata.normalize("NFC", text.casefold()))


class Vocabulary:
    def __init__(self, tokens: Sequence[str]) -> None:
        if (
            tuple(tokens[:2]) != (PAD, UNK)
            or any(not isinstance(token, str) or not token for token in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise ValueError("Vocabulary needs PAD and UNK first, followed by unique tokens")
        self.tokens = tuple(tokens)
        self._ids = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def from_training_records(
        cls, records: Iterable[JsonObject], split_by_document: Mapping[str, str]
    ) -> "Vocabulary":
        counts: Counter[str] = Counter()
        found_train = False
        seen: set[str] = set()
        for record in records:
            document_id = validate_document(record)["document_id"]
            if document_id in seen:
                raise ValueError(f"Duplicate document_id: {document_id}")
            seen.add(document_id)
            split = split_by_document.get(document_id)
            if split not in ("train", "validation", "test"):
                raise ValueError(f"{document_id} needs an explicit train/validation/test split")
            if split == "train":
                found_train = True
                for sentence in record["sentences"]:
                    counts.update(tokenize(sentence["text"]))
        if not found_train:
            raise ValueError("No training records were supplied")
        ordered = sorted(counts, key=lambda token: (-counts[token], token))
        return cls([PAD, UNK, *ordered])

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        return [self._ids.get(token, UNK_ID) for token in tokenize(text)]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.tokens, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        tokens = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(tokens, list):
            raise ValueError("Vocabulary JSON must be a list of tokens")
        return cls(tokens)
