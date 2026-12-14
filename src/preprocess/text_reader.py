"""Import OCR page markers and inline HTML tables without inventing coordinates."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any


class TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.row: list[str] = []
        self.cell: list[str] | None = None
        self.merged_cells = False
        self.spans: list[list[tuple[int, int]]] = []
        self.row_spans: list[tuple[int, int]] = []
        self.invalid_spans = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.row = []
            self.row_spans = []
        elif tag in {"td", "th"}:
            self.cell = []
            self.merged_cells |= any(k in {"rowspan", "colspan"} and v != "1" for k, v in attrs)
            attributes = dict(attrs)
            try:
                span = tuple(int(attributes.get(key) or 1) for key in ("rowspan", "colspan"))
                if not all(1 <= n <= 128 for n in span):
                    raise ValueError
                self.row_spans.append((span[0], span[1]))
            except ValueError:
                self.invalid_spans = True
                self.row_spans.append((1, 1))
        elif tag == "br" and self.cell is not None:
            self.cell.append("\n")

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)
            self.spans.append(self.row_spans)
            self.row = []


def read_ocr_text(text: str, *, preserve_grid: bool = False) -> list[dict[str, Any]]:
    """Explicit PAGE markers are source claims, not independently verified PDF pages."""
    markers = list(re.finditer(r"(?im)^\s*={3,}\s*PAGE\s+(\d+)\s*={3,}\s*$", text))
    if markers:
        if text[: markers[0].start()].strip():
            raise ValueError("Unmapped text before first page marker")
        fragments = [
            (
                int(m.group(1)),
                m.end(),
                markers[i + 1].start() if i + 1 < len(markers) else len(text),
            )
            for i, m in enumerate(markers)
        ]
        if len({number for number, _, _ in fragments}) != len(fragments) or any(
            number < 1 for number, _, _ in fragments
        ):
            raise ValueError("Invalid or duplicate source page markers")
        provenance = "source_ocr_page_marker_unverified"
    else:
        fragments = []
        start = 0
        for number, part in enumerate(text.split("\f"), 1):
            fragments.append((number, start, start + len(part)))
            start += len(part) + 1
        provenance = "source_formfeed" if "\f" in text else "logical_page_not_verified"
    pages = []
    for number, start, end in fragments:
        raw = text[start:end]
        tables = []
        for match in re.finditer(r"<table\b[^>]*>.*?</table>", raw, re.I | re.S):
            parser = TableParser()
            parser.feed(match.group())
            # Retain raw markup on the page. Merged grids are not guessed.
            tables.append(
                {
                    "rows": [] if parser.merged_cells else parser.rows,
                    "raw_html": match.group(),
                    "raw_page_span": [match.start(), match.end()],
                    **(
                        {
                            "physical_rows": parser.rows,
                            "physical_spans": parser.spans,
                            "invalid_spans": parser.invalid_spans,
                        }
                        if preserve_grid
                        else {}
                    ),
                    "extraction_method": "source_html_table_parse",
                    "quality_warnings": ["MERGED_CELLS_NOT_EXPANDED"]
                    if parser.merged_cells
                    else ["HEADER_UNIT_PERIOD_REQUIRE_REVIEW"],
                }
            )
        pages.append(
            {
                "page": number,
                "raw_text": raw,
                "raw_file_span": [start, end],
                "page_provenance": provenance,
                "extraction_method": "imported_ocr_text",
                "quality_warnings": ["UPSTREAM_OCR_NOT_REEXECUTED"],
                "tables": tables,
            }
        )
    return pages
