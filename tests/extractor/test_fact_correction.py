"""Source-only regression cases for TV2 canonical fact correction."""

from src.models.extractor.evidence import canonical_source_facts


def _document(rows, *, html="", sentences=None):
    cells = []
    for i, (label, value, unit) in enumerate(rows):
        cells.append({
            "document_id": "d", "cell_id": f"p1-t1-r{i}-c1", "page": 1,
            "column_index": 1, "row_label": label, "raw_text": str(value),
            "normalized_value": str(value), "raw_unit": unit,
            "normalized_unit": unit, "scale_factor": "1", "period": "2024",
        })
    return {
        "document_id": "d", "source_url": "https://example.invalid",
        "period_end": "2024-12-31", "provenance": {"sha256": "a" * 64},
        "metadata": {"report_scope": "consolidated"},
        "pages": [{"page": 1, "text": html}],
        "sentences": sentences or [],
        "tables": [{
            "table_id": "p1-t1", "page": 1, "section_type": "balance_sheet",
            "headers": ["Chỉ tiêu", "2024", "2023"], "cells": cells,
        }],
    }


def _facts(doc):
    return {(f["metric"], f["period"]): f for f in canonical_source_facts(doc)}


def test_totals_use_only_aggregate_rows():
    doc = _document([
        ("1. Phải thu khách hàng", 999, "VND"),
        ("III. Các khoản phải thu ngắn hạn", 100, "VND"),
        ("I. Các khoản phải thu dài hạn", 40, "VND"),
        ("Vay và nợ thuê tài chính ngắn hạn", 60, "VND"),
        ("Vay và nợ thuê tài chính dài hạn", 70, "VND"),
    ])
    f = _facts(doc)
    assert f["receivables", "2024-FY"]["value"] == "140"
    assert f["receivables", "2024-FY"]["evidence_ids"] == ["p1-t1-r1-c1", "p1-t1-r2-c1"]
    assert f["total_debt", "2024-FY"]["value"] == "130"
    assert f["total_debt", "2024-FY"]["formula"] == "short_term_debt + long_term_debt"


def test_incomplete_or_mixed_currency_totals_are_not_invented():
    f = _facts(_document([
        ("Các khoản phải thu ngắn hạn", 100, "VND"),
        ("Vay ngắn hạn", 10, "USD"),
        ("Vay dài hạn", 70, "VND"),
    ]))
    assert ("receivables", "2024-FY") not in f
    assert ("total_debt", "2024-FY") not in f


def test_explicit_vnd_alternative_beats_usd_but_usd_only_is_preserved():
    f = _facts(_document([
        ("Các khoản phải thu ngắn hạn", 100, "USD"),
        ("Các khoản phải thu ngắn hạn", 200, "VND"),
        ("Vay dài hạn", 70, "USD"),
    ]))
    assert f["receivables_short", "2024-FY"]["value"] == "200"
    assert f["receivables_short", "2024-FY"]["unit"] == "VND"
    assert f["long_term_debt", "2024-FY"]["unit"] == "USD"


def test_cfo_source_fallback_requires_years_and_anchors():
    header = "<tr><td>Chỉ tiêu</td><td>Năm 2024VND</td><td>Năm 2023VND</td></tr>"
    row = "<tr><td>20</td><td>Lưu chuyển tiền thuần từ hoạt động kinh doanh</td><td>100</td><td>90</td></tr>"
    doc = _document([], html=f"<table>{header}{row}</table>", sentences=[
        {"sentence_id": "p1-s1", "page": 1, "text": header},
        {"sentence_id": "p1-s2", "page": 1, "text": row},
    ])
    f = _facts(doc)
    assert f["cfo", "2024-FY"]["value"] == "100"
    assert f["cfo", "2023-FY"]["value"] == "90"
    assert f["cfo", "2024-FY"]["evidence_ids"] == ["p1-s1", "p1-s2"]
    doc["sentences"] = doc["sentences"][1:]
    assert not _facts(doc)


def test_split_row_label_and_explicit_header_unit_repair_does_not_mutate_source():
    doc = _document([("III.", 100, "VND")])
    table = doc["tables"][0]
    table["headers"] = ["", "TÀI SẢN", "Mã số", "Thuyết minh", "Số cuối năm",
                        "Đơn vị tính: VND Số đầu năm"]
    table["rows"] = [["III.", "Các khoản phải thu ngắn hạn", "130", "", "100", "90"]]
    cell = table["cells"][0]
    cell.update(row_index=0, column_index=4, raw_unit=None, normalized_unit=None)
    f = _facts(doc)
    assert f["receivables_short", "2024-FY"]["value"] == "100"
    assert f["receivables_short", "2024-FY"]["unit"] == "VND"
    assert cell["raw_unit"] is None
    assert cell["row_label"] == "III."


def test_explicit_thousand_vnd_header_ocr_variant():
    doc = _document([("Vay ngắn hạn", 100, "VND")])
    table = doc["tables"][0]
    table["headers"] = ["Mã số", "NGUỒN VỐN", "Thuyết minh",
                        "2024 Nghiìn VND", "2023 Nghiìn VND"]
    table["rows"] = [["320", "Vay ngắn hạn", "", "100", "90"]]
    table["cells"][0].update(row_index=0, column_index=3)
    f = _facts(doc)
    assert f["short_term_debt", "2024-FY"]["value"] == "100000"
