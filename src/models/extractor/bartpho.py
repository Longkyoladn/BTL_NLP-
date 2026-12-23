"""BARTpho token counting shared by extraction, Oracle labeling and validation."""

from dataclasses import dataclass

from src.models.generator.inputs import Tokenizer

BARTPHO = "vinai/bartpho-syllable"


@dataclass(frozen=True)
class BartphoCounter:
    name: str
    tokenizer: Tokenizer

    def __call__(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    @classmethod
    def load(cls, name: str) -> "BartphoCounter":
        from transformers import AutoTokenizer

        return cls(name, AutoTokenizer.from_pretrained(name))
