"""Real PDF parsing on tiny synthetic bytes. These are not pilot reports."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from src.preprocess.ocr import OCRUnavailable
from src.preprocess.pdf_reader import read_pdf


def synthetic_pdf(path, blank_second=True):
    streams = [
        b"BT /F1 12 Tf 50 750 Td (SYNTHETIC FINANCIAL REPORT FOR UNIT TEST ONLY) Tj ET\n"
        b"50 600 m 350 600 l S 50 570 m 350 570 l S 50 540 m 350 540 l S\n"
        b"50 540 m 50 600 l S 200 540 m 200 600 l S 350 540 m 350 600 l S\n"
        b"BT /F1 10 Tf 60 580 Td (Metric) Tj 150 0 Td (2024) Tj ET\n"
        b"BT /F1 10 Tf 60 550 Td (Revenue) Tj 150 0 Td (1234) Tj ET\n",
        b""
        if blank_second
        else b"BT /F1 12 Tf 50 750 Td (SYNTHETIC SECOND PAGE TEXT WITH SOURCE ORDER) Tj ET",
    ]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    objects.extend(
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        for stream in streams
    )
    content = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(content))
        content += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(content)
    content += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    content += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    content += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(content)
    return path


def test_pdf_actual_text_table_and_missing_page(tmp_path):
    path = synthetic_pdf(tmp_path / "synthetic.pdf")
    pages = read_pdf(path, {"ocr_enabled": False})
    assert len(pages) == 2
    assert pages[0]["status"] == "success"
    assert "SYNTHETIC" in pages[0]["raw_text"]
    assert pages[0]["tables"][0]["rows"] == [["Metric", "2024"], ["Revenue", "1234"]]
    assert pages[1]["status"] == "needs_review"
    assert "OCR_DISABLED" in pages[1]["quality_warnings"]
    with pytest.raises(ValueError, match="PAGE_LIMIT"):
        read_pdf(path, {"max_pages": 1})


def test_pdf_ocr_fallback_is_explicit_mock(tmp_path, monkeypatch):
    path = synthetic_pdf(tmp_path / "synthetic.pdf")
    mock = Mock(
        return_value={
            "text": "SYNTHETIC MOCK OCR CONTENT FOR ADAPTER TEST",
            "ocr_confidence": 90,
            "ocr_engine": "mock",
        }
    )
    monkeypatch.setattr("src.preprocess.pdf_reader.ocr_page", mock)
    pages = read_pdf(path, {})
    assert mock.call_count == 1
    assert pages[1]["extraction_method"] == "tesseract"
    assert pages[1]["native_text"] == ""
    mock.side_effect = OCRUnavailable("OCR_ENGINE_MISSING")
    pages = read_pdf(path, {})
    assert "OCR_ENGINE_MISSING" in pages[1]["quality_warnings"]
    mock.side_effect = None
    mock.return_value = {"text": "", "ocr_confidence": None}
    assert "OCR_LOW_QUALITY" in read_pdf(path, {})[1]["quality_warnings"]


def test_corrupt_empty_and_multiple_text_pages(tmp_path):
    path = tmp_path / "corrupt.pdf"
    for content in (b"", b"%PDF-invalid"):
        path.write_bytes(content)
        with pytest.raises(Exception):
            read_pdf(path, {})
    pages = read_pdf(synthetic_pdf(path, blank_second=False), {})
    assert all(p["status"] == "success" for p in pages)


def test_successful_ocr_recovery_retains_native_warning_without_forcing_partial(
    tmp_path, monkeypatch, source, metadata
):
    from src.data.dataset_importer import import_file
    from src.preprocess.processor import process_document

    path = synthetic_pdf(tmp_path / "recovered-synthetic.pdf")
    monkeypatch.setattr(
        "src.preprocess.pdf_reader.ocr_page",
        lambda *a, **k: {
            "text": "SYNTHETIC MOCK OCR CONTENT RECOVERS AN OTHERWISE BLANK PAGE",
            "ocr_confidence": 90,
            "ocr_engine": "mock_only_not_a_real_engine_run",
        },
    )
    row = import_file(path, metadata, source, tmp_path)
    record = process_document(row, tmp_path, {})
    assert record["processing_status"] == "success"
    assert record["pages"][1]["status"] == "success"
    assert "LOW_TEXT" in record["pages"][1]["quality_warnings"]
    assert record["pages"][1]["extraction_method"] == "tesseract"
