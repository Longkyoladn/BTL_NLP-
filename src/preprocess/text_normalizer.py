"""Conservative NFC normalization, without numeric or OCR corrections."""

import re
import unicodedata


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "".join(
        " " if c in "\u00a0\u202f\u2007\t" else c
        for c in text
        if c not in "\u200b\u200c\u200d\ufeff" and (c == "\n" or unicodedata.category(c) != "Cc")
    )
    return "\n".join(re.sub(r" +", " ", line).strip() for line in text.split("\n")).strip()


def quality_warnings(text: str, min_chars: int = 30, max_bad_ratio: float = 0.02) -> list[str]:
    warnings = []
    if len(text.strip()) < min_chars:
        warnings.append("LOW_TEXT")
    if text.count("\ufffd") / max(1, len(text)) > max_bad_ratio or "(cid:" in text:
        warnings.append("ENCODING_SUSPECT")
    return warnings
