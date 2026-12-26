"""Sentence-level financial features in the fixed input order of M3b checkpoints."""

import re
import unicodedata

from .records import JsonObject

_SECTIONS = ("KQKD", "CĐKT", "LCTT", "Thuyết minh", "Khác")
_SECTION_TYPES = {
    "income_statement": "KQKD",
    "balance_sheet": "CĐKT",
    "cash_flow_statement": "LCTT",
    "material_notes": "Thuyết minh",
    "profit_change_explanation": "Thuyết minh",
}
_CURRENCY = re.compile(
    r"\b(?:triệu|t[ỷỉ](?!\s+(?:lệ|trọng|suất|giá)\b)|vnd|vnđ|usd)\b|[₫$]"
    r"|\d\)?\s*đồng\b|\bđơn vị(?: tính)?\s*:\s*đồng\b|^đồng$"
)
_ACCOUNTING_NEGATIVE = re.compile(r"\(\s*\d+(?:[.,\s]\d+)*\s*%?\s*\)")
_KEYWORDS = tuple(
    re.compile(rf"\b{phrase}\b")
    for phrase in (
        "doanh thu",
        "lợi nhuận",
        "tài sản",
        "nợ vay",
        "lưu chuyển tiền",
        "giải trình",
        "tồn kho",
        "phải thu",
    )
)
FEATURE_COUNT = 1 + len(_SECTIONS) + 4 + len(_KEYWORDS)
_BIZ_ROLE_CUES = ("biên lợi nhuận", "kết quả kinh doanh", "lãi gộp")
_FIN_ROLE_CUES = ("tổng tài sản", "nợ phải trả", "vốn chủ sở hữu", "dòng tiền")
_DRIVER_ROLE_CUES = ("nguyên nhân", "động lực", "chủ yếu do", "nhờ ", "biến động do")
_RISK_ROLE_CUES = ("rủi ro", "lưu ý", "lãi vay", "cảnh báo")


def sentence_features(sentence: JsonObject, document_sentence_count: int) -> list[float]:
    """Use full source text and document position, independent of the current window."""
    section = sentence.get("section") or sentence.get("section_type")
    group = _SECTION_TYPES.get(section, section) if isinstance(section, str) else "Khác"
    if group not in _SECTIONS:
        group = "Khác"
    text = " ".join(unicodedata.normalize("NFC", sentence["text"].casefold()).split())
    return [
        sentence["source_order"] / document_sentence_count,
        *(float(group == name) for name in _SECTIONS),
        sum(c.isdigit() for c in text) / max(1, len(text)),
        float(bool(_CURRENCY.search(text))),
        float("%" in text),
        float(bool(_ACCOUNTING_NEGATIVE.search(text))),
        *(float(bool(pattern.search(text))) for pattern in _KEYWORDS),
    ]


def source_summary_roles(sentence: JsonObject, document_sentence_count: int) -> frozenset[str]:
    """Infer covered 4-section summary roles strictly from source features and text."""
    feats = sentence_features(sentence, document_sentence_count)
    text = " ".join(unicodedata.normalize("NFC", sentence["text"].casefold()).split())
    roles: set[str] = set()
    if (
        feats[1] == 1.0
        or feats[10] == 1.0
        or feats[11] == 1.0
        or any(cue in text for cue in _BIZ_ROLE_CUES)
    ):
        roles.add("business_results")
    if (
        feats[2] == 1.0
        or feats[3] == 1.0
        or feats[12] == 1.0
        or feats[13] == 1.0
        or feats[14] == 1.0
        or any(cue in text for cue in _FIN_ROLE_CUES)
    ):
        roles.add("financial_position_and_cash_flow")
    if (
        feats[15] == 1.0
        or sentence.get("section_type") == "profit_change_explanation"
        or any(cue in text for cue in _DRIVER_ROLE_CUES)
    ):
        roles.add("main_drivers")
    if feats[16] == 1.0 or feats[17] == 1.0 or any(cue in text for cue in _RISK_ROLE_CUES):
        roles.add("risks_and_watch_items")
    return frozenset(roles)
