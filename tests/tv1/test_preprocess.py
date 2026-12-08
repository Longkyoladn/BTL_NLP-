from __future__ import annotations

import subprocess
import unicodedata
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.data.validator import validate_record
from src.preprocess.number_normalizer import normalize_number
from src.preprocess.ocr import OCRUnavailable, ocr_page
from src.preprocess.processor import UnreadableError, process_document
from src.preprocess.section_detector import detect_section
from src.preprocess.sentence_splitter import split_sentences
from src.preprocess.table_extractor import extract_tables, structure_table
from src.preprocess.text_normalizer import normalize_text, quality_warnings
from src.preprocess.text_reader import read_ocr_text


@pytest.mark.parametrize(
    "raw,value,unit",
    [
        ("1.234.567", "1234567", None),
        ("1.234,56", "1234.56", None),
        ("(1.234.567)", "-1234567", None),
        ("-1.234.567", "-1234567", None),
        ("12,5%", "12.5", "percent"),
        ("1,5 tỷ đồng", "1500000000.0", "VND"),
        ("2.500 triệu đồng", "2500000000", "VND"),
        ("1 234 567", "1234567", None),
        ("−12", "-12", None),
        ("25 USD", "25", "USD"),
        ("2 EUR", "2", "EUR"),
        ("3 nghìn đồng", "3000", "VND"),
        ("42", "42", None),
        ("0", "0", None),
    ],
)
def test_numbers(raw, value, unit):
    result = normalize_number(raw, locale="vi")
    assert result["normalized_value"] == value
    assert result["normalized_unit"] == unit
    assert result["parsing_status"] == "parsed"


@pytest.mark.parametrize("raw", [None, "", "-", "—", "N/A"])
def test_missing_numbers(raw):
    assert normalize_number(raw)["normalized_value"] is None
    assert normalize_number(raw)["parsing_status"] == "missing"


@pytest.mark.parametrize("raw", ["1O0", "NaN", "Inf", "1,234.56", "1.23", "12..34", "1,2,3"])
def test_invalid_numbers(raw):
    assert normalize_number(raw, locale="vi")["parsing_status"] == "invalid"


def test_ambiguous_numbers_and_exact_precision():
    assert normalize_number("1.234")["parsing_status"] == "ambiguous"
    assert normalize_number("42", "widgets")["parsing_status"] == "ambiguous"
    huge = "123456789012345678901234567890123456789012345678901234567890"
    assert normalize_number(huge)["normalized_value"] == huge
    assert normalize_number("2,5", "triệu đồng", "vi")["normalized_value"] == "2500000.0"
    with pytest.raises(ValueError):
        normalize_number("123", locale="en")


def test_normalization_and_spans(record):
    raw = unicodedata.normalize("NFD", "Doanh thu") + "\u00a0  −12,5%\u200b\x00\r\nABC"
    assert normalize_text(raw) == "Doanh thu −12,5%\nABC"
    assert quality_warnings("\ufffd" * 100) == ["ENCODING_SUSPECT"]
    assert quality_warnings("(cid:123) abc" * 10) == ["ENCODING_SUSPECT"]
    assert record["pages"][0]["raw_text"] != ""
    assert not validate_record(record)
    for sentence in record["sentences"]:
        page = next(p for p in record["pages"] if p["page"] == sentence["page"])
        start, end = sentence["source_span"]
        assert page["text"][start:end] == sentence["text"]


def test_sentence_boundaries():
    text = "TP. Hà Nội ngày 31.12.2024 có 1.234,56 đồng. Tỷ lệ 12,5%.\n\nMục 01."
    sentences = split_sentences(text, "doc", 1, "unknown")
    assert len(sentences) == 3
    assert sentences == split_sentences(text, "doc", 1, "unknown")
    assert "TP. Hà Nội" in sentences[0]["text"]
    assert split_sentences("   ", "doc", 1, "unknown") == []
    assert detect_section("Bảng cân đối kế toán") == "balance_sheet"
    assert detect_section("Giải trình lợi nhuận") == "profit_change_explanation"
    assert detect_section("Thuyết minh báo cáo tài chính") == "material_notes"
    assert detect_section("abc") == "unknown"


def test_tables_and_candidates(record):
    table = record["tables"][0]
    cells = table["cells"]
    header_year = next(c for c in cells if c["row_index"] == 0 and c["column_index"] == 1)
    assert header_year["raw_text"] == "2024"
    assert header_year["parsing_status"] == "header"
    assert header_year["normalized_value"] is None
    assert header_year["scale_factor"] == "1"
    cell = next(c for c in cells if c["row_index"] == 1 and c["column_index"] == 1)
    assert cell["normalized_value"] == "1234560000.00"
    assert cell["period"] == "2024"
    assert cell["row_label"] == "Doanh thu thuần"
    assert cell["bbox"] == [200, 120, 300, 140]
    assert len({c["cell_id"] for c in cells}) == len(cells)
    assert all(f["status"] == "candidate_pending_review" for f in record["facts"])
    assert structure_table({"rows": [["A", "12"]]}, "doc", 2, 1)["cells"][1]["period"] is None
    with pytest.raises(ValueError):
        structure_table({"rows": "invalid"}, "doc", 1, 1)
    with pytest.raises(ValueError):
        structure_table({"rows": [[1.5]]}, "doc", 1, 1)
    fake = SimpleNamespace(
        rows=[SimpleNamespace(cells=[(0, 1, 2, 3), None])],
        bbox=(0, 1, 2, 3),
        extract=lambda: [["A", "2"]],
    )
    result = extract_tables(SimpleNamespace(find_tables=lambda: [fake]))
    assert result[0]["cell_bboxes"]["0:0"] == [0, 1, 2, 3]


def test_source_page_markers_and_html():
    raw = "===== PAGE 3 =====\nNội dung <table><tr><th>A</th><th>B</th></tr><tr><td>X</td><td>12</td></tr></table>\n===== PAGE 4 =====\nCuối."
    pages = read_ocr_text(raw)
    assert [p["page"] for p in pages] == [3, 4]
    assert pages[0]["tables"][0]["rows"][1] == ["X", "12"]
    start, end = pages[0]["tables"][0]["raw_page_span"]
    assert pages[0]["raw_text"][start:end].startswith("<table>")
    merged = read_ocr_text('<table><tr><td colspan="2">A<br>B</td></tr></table>')[0]["tables"][0]
    assert merged["rows"] == [] and merged["raw_html"]
    assert read_ocr_text("abc\fdef")[1]["page_provenance"] == "source_formfeed"
    assert read_ocr_text("abc")[0]["page_provenance"] == "logical_page_not_verified"
    for invalid in (
        "orphan\n===== PAGE 1 =====\na",
        "===== PAGE 1 =====\na\n===== PAGE 1 =====\nb",
        "===== PAGE 0 =====\na",
    ):
        with pytest.raises(ValueError):
            read_ocr_text(invalid)


def test_ocr_missing_and_limits(monkeypatch):
    monkeypatch.setattr("src.preprocess.ocr.shutil.which", lambda _: None)
    with pytest.raises(OCRUnavailable, match="MISSING"):
        ocr_page(Mock())
    with pytest.raises(ValueError):
        ocr_page(Mock(), dpi=10)
    monkeypatch.setattr("src.preprocess.ocr.shutil.which", lambda _: "tesseract")
    with pytest.raises(OCRUnavailable, match="PIXEL_LIMIT"):
        ocr_page(SimpleNamespace(width=10000, height=10000))


def test_ocr_adapter_and_timeout(monkeypatch):
    monkeypatch.setattr("src.preprocess.ocr.shutil.which", lambda _: "tesseract")
    tsv = "block_num\tpar_num\tline_num\tconf\ttext\n1\t1\t1\t90\tDoanh\n1\t1\t1\t80\tthu\n"
    monkeypatch.setattr(
        "src.preprocess.ocr.subprocess.run",
        Mock(side_effect=[SimpleNamespace(stdout="tesseract 5\n"), SimpleNamespace(stdout=tsv)]),
    )
    page = Mock(width=100, height=100)
    result = ocr_page(page)
    assert result["text"] == "Doanh thu" and result["ocr_confidence"] == 85
    monkeypatch.setattr(
        "src.preprocess.ocr.subprocess.run",
        Mock(side_effect=subprocess.TimeoutExpired("tesseract", 1)),
    )
    with pytest.raises(OCRUnavailable, match="TimeoutExpired"):
        ocr_page(page)


def test_unreadable_text_and_corruption(tmp_path, source, metadata, raw_row):
    from src.data.dataset_importer import import_file

    path = tmp_path / "empty.txt"
    path.write_text(" ", encoding="utf-8")
    row = import_file(path, metadata, source, tmp_path)
    with pytest.raises(UnreadableError):
        process_document(row, tmp_path, {})
    (tmp_path / raw_row["relative_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="CHECKSUM"):
        process_document(raw_row, tmp_path, {})
