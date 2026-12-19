"""Recover physical HTML cells and explicit financial headers for corpus V2."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .number_normalizer import normalize_number

PRIMARY = {"balance_sheet", "income_statement", "cash_flow_statement"}
SECTION_NAMES = {
    "balance_sheet": "CĐKT",
    "income_statement": "KQKD",
    "cash_flow_statement": "LCTT",
    "material_notes": "Thuyết minh",
    "profit_change_explanation": "Thuyết minh",
    "unknown": "Khác",
}


def folded(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c)
    ).replace("đ", "d")


def page_section(text: str) -> str:
    head = folded(text.split("<table", 1)[0][:1100])
    if re.search(r"\bmuc\s*luc\b|\bcontents\b", head):
        return "unknown"
    for pattern, section in (
        (r"thuyet\s+minh\s+bao\s+cao\s+tai\s+chinh", "material_notes"),
        (r"giai\s+trinh.{0,65}(?:bien dong|loi nhuan)", "profit_change_explanation"),
        (
            r"(?:bang\s+can\s+doi\s+ke\s+toan|bao\s+cao\s+tinh\s+hinh\s+tai\s+chinh)",
            "balance_sheet",
        ),
        (r"(?:bao\s+cao\s+)?ket\s+qua\s+hoat\s+dong\s+kinh\s+doanh", "income_statement"),
        (r"bao\s+cao\s+luu\s+chuyen\s+tien\s+te", "cash_flow_statement"),
    ):
        if re.search(r"(?m)^(?:\d+[.)]?\s*)?[^\S\n]*" + pattern, head):
            return section
    return "unknown"


def grid(raw: dict[str, Any]) -> tuple[list[list[str]], dict[tuple[int, int], tuple[int, int]]]:
    """Place only physical anchors. Covered coordinates never repeat a number."""
    rows = raw["physical_rows"]
    spans = raw["physical_spans"]
    if raw["invalid_spans"] or len(rows) != len(spans):
        raise ValueError("Invalid HTML spans")
    covered: dict[tuple[int, int], tuple[int, int]] = {}
    anchors: dict[tuple[int, int], str] = {}
    for r, row in enumerate(rows):
        if len(row) != len(spans[r]):
            raise ValueError("Mismatched HTML cell spans")
        c = 0
        for value, (height, width) in zip(row, spans[r], strict=True):
            while (r, c) in covered:
                c += 1
            if c + width > 128 or r + height > len(rows):
                raise ValueError("HTML span outside grid")
            anchors[r, c] = value
            for i in range(r, r + height):
                for j in range(c, c + width):
                    if (i, j) in covered:
                        raise ValueError("Overlapping HTML spans")
                    covered[i, j] = (r, c)
            c += width
    width = max((c for _, c in covered), default=-1) + 1
    return [[anchors.get((r, c), "") for c in range(width)] for r in range(len(rows))], covered


def financial_headers(
    raw: dict[str, Any], page_text: str, section: str, year: int
) -> dict[str, Any]:
    result = {**raw, "section_type": section}
    if section not in PRIMARY or "physical_rows" not in raw:
        return result
    try:
        rows, covered = grid(raw)
    except ValueError:
        return result
    if not rows or not rows[0]:
        return result

    # Data starts at the first labelled row with a numeric value, not a year/date header.
    def is_data(row: list[str]) -> bool:
        return any(len(re.findall(r"[a-z]", folded(s))) >= 3 for s in row[:-2]) and any(
            normalize_number(s, locale="vi")["normalized_value"] is not None
            and not re.fullmatch(r"(?:19|20)\d{2}", s.strip())
            for s in row[-2:]
        )

    start = next((i for i, row in enumerate(rows[:8]) if is_data(row)), None)
    if start is None or start == 0:
        return result
    columns = range(len(rows[0]))
    headers = [
        " ".join(
            dict.fromkeys(
                rows[a][b]
                for a, b in dict.fromkeys(covered[r, c] for r in range(start) if (r, c) in covered)
                if rows[a][b]
            )
        )
        for c in columns
    ]
    periods, units = {}, {}
    page_header = page_text.split("<table", 1)[0][-550:]
    unit_pat = r"(?:(?:nghìn|ngàn|triệu|tỷ)\s*(?:đồng|vnd)|vnd|vnđ|đồng|usd|eur)"
    page_unit = re.search(
        r"(?:đơn\s*vị(?:\s*tính)?|đvt)\s*[:：]?\s*(" + unit_pat + r")", page_header, re.I
    ) or re.search(r"(?m)^\s*(" + unit_pat + r")\s*$", page_header, re.I)
    for c, header in enumerate(headers):
        unit = re.search(unit_pat, header, re.I)
        unit_text = unit[0] if unit else page_unit[1] if page_unit else None
        if unit_text:
            units[str(c)] = unit_text.lower().replace("vnđ", "vnd")
        years = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", header))
        heading = folded(header)
        if len(years) == 1:
            value = int(next(iter(years)))
            if re.search(r"\b0?1\s*[/.-]\s*0?1\s*[/.-]", header):
                value -= 1
            if value in {year, year - 1}:
                periods[str(c)] = f"{value}-FY"
        elif not years and re.search(r"nam nay|cuoi nam|cuoi ky", heading):
            periods[str(c)] = f"{year}-FY"
        elif not years and re.search(r"nam truoc|dau nam|dau ky", heading):
            periods[str(c)] = f"{year - 1}-FY"
    # A grid without headers can still preserve source cells, with unresolved metadata.
    result.update(
        rows=rows,
        headers=headers,
        header_rows=start,
        column_periods=periods,
        column_units=units,
        financial_grid=True,
        quality_warnings=["HEADER_UNIT_PERIOD_REQUIRE_REVIEW"],
    )
    return result
