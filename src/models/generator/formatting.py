"""Shared training target and strict SummaryDraftV1 decoding format."""

from __future__ import annotations

import json
import re
from typing import Any

from schemas.contracts import REQUIRED_SUMMARY_SECTIONS, SummaryDraftV1Contract

_MARKER = re.compile(r"\[(" + "|".join(REQUIRED_SUMMARY_SECTIONS) + r")\]")


def serialize_summary(summary: dict[str, Any]) -> str:
    validated = SummaryDraftV1Contract.model_validate(summary)
    return "\n".join(f"[{key}]\n{getattr(validated, key)}" for key in REQUIRED_SUMMARY_SECTIONS)


def parse_summary(text: str) -> dict[str, Any]:
    """Accept JSON or four ordered markers; never pad or fabricate missing sections."""
    stripped = text.strip()
    if stripped.startswith("{"):
        payload = json.loads(stripped)
    else:
        # BARTpho drops underscore tokens when decoding with skip_special_tokens.
        # Accept only these exact aliases and still enforce all four ordered sections.
        for section in REQUIRED_SUMMARY_SECTIONS:
            stripped = stripped.replace("[" + section.replace("_", "") + "]", "[" + section + "]")
        # M0 sometimes decodes a space at one of the underscore boundaries.
        stripped = re.sub(r"\[risks ?and ?watch ?items\]", "[risks_and_watch_items]", stripped)
        markers = list(_MARKER.finditer(stripped))
        if tuple(match.group(1) for match in markers) != REQUIRED_SUMMARY_SECTIONS:
            raise ValueError("Expected all four summary markers exactly once, in contract order")
        if stripped[: markers[0].start()].strip():
            raise ValueError("Unexpected content before the first summary marker")
        payload = {
            match.group(1): stripped[
                match.end() : markers[i + 1].start() if i + 1 < len(markers) else len(stripped)
            ].strip()
            for i, match in enumerate(markers)
        }
    # Claims are extracted from the complete prose by TV4, never trusted from model output.
    validated = SummaryDraftV1Contract.model_validate(payload)
    return {
        "schema_version": "1",
        **{key: getattr(validated, key) for key in REQUIRED_SUMMARY_SECTIONS},
    }
