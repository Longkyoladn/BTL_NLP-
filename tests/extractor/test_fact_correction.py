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
    row = '<tr><td>20</td><td>Lưu chuyển tiền thuần từ hoạt động kinh doanh</td><td colspan="2">100</td><td>90</td></tr>'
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


def test_punctuation_after_roman_ordinal_preserves_aggregate_scope():
    f = _facts(_document([
        ("III.- Các khoản phải thu ngắn hạn", 100, "VND"),
        ("III.- Phải thu ngắn hạn khách hàng", 999, "VND"),
        ("I. Các khoản phải thu dài hạn", 40, "VND"),
    ]))
    assert f["receivables", "2024-FY"]["value"] == "140"


def _continuation_document():
    doc = _document([])
    title = "Bảng cân đối kế toán hợp nhất"
    date = "Tại ngày 31 tháng 12 năm 2024"
    doc["pages"] = [
        {"page": 1, "text": f"{title}\n{date}\nĐơn vị tính: VND\n<table>"},
        {"page": 2, "text": f"{title} (tiếp theo)\n{date}\n<table>"},
    ]
    doc["sentences"] = [
        {"sentence_id": "p1-s1", "page": 1, "text": title},
        {"sentence_id": "p1-s2", "page": 1, "text": "Đơn vị tính: VND"},
        {"sentence_id": "p2-s1", "page": 2, "text": title + " (tiếp theo)"},
    ]
    headers = ["TÀI SẢN", "TÀI SẢN", "Mã số", "Thuyết minh", "Số cuối năm", "Số đầu năm"]
    doc["tables"] = [{
        "table_id": "p1-t1", "page": 1, "section_type": "balance_sheet",
        "headers": headers, "rows": [], "cells": [],
    }, {
        "table_id": "p2-t1", "page": 2, "section_type": "balance_sheet",
        "headers": headers, "rows": [["I.", "Các khoản phải thu dài hạn", "210", "", "40", "30"]],
        "cells": [{
            "document_id": "d", "cell_id": "p2-t1-r0-c4", "page": 2,
            "row_index": 0, "column_index": 4, "row_label": "I.",
            "raw_text": "40", "normalized_value": "40", "raw_unit": None,
            "normalized_unit": None, "scale_factor": "1", "period": "2024",
        }],
    }]
    return doc


def test_continued_balance_unit_requires_explicit_adjacent_statement_provenance():
    doc = _continuation_document()
    f = _facts(doc)["receivables_long", "2024-FY"]
    assert f["value"] == "40"
    assert f["unit"] == "VND"
    assert f["evidence_ids"] == ["p2-t1-r0-c4", "p1-s2", "p2-s1"]
    assert doc["tables"][1]["cells"][0]["raw_unit"] is None

    for invalid in (
        "missing_anchor", "new_statement", "foreign_unit", "wrong_year", "page_gap",
        "conflicting_origin_unit", "conflicting_table_unit", "wrong_column_period", "separate",
    ):
        doc = _continuation_document()
        if invalid == "missing_anchor":
            doc["sentences"] = [s for s in doc["sentences"] if s["sentence_id"] != "p1-s2"]
        elif invalid == "new_statement":
            doc["pages"][1]["text"] = doc["pages"][1]["text"].replace(" (tiếp theo)", "")
        elif invalid == "foreign_unit":
            doc["pages"][1]["text"] = doc["pages"][1]["text"].replace("<table>", "USD\n<table>")
        elif invalid == "wrong_year":
            doc["pages"][1]["text"] = doc["pages"][1]["text"].replace("2024", "2023")
        elif invalid == "page_gap":
            for item in (
                doc["pages"][1], doc["sentences"][-1], doc["tables"][1], doc["tables"][1]["cells"][0],
            ):
                item["page"] = 3
        elif invalid == "conflicting_origin_unit":
            doc["pages"][0]["text"] = doc["pages"][0]["text"].replace(
                "<table>", "Đơn vị tính: nghìn đồng\n<table>"
            )
        elif invalid == "conflicting_table_unit":
            doc["tables"][1].update(unit_raw="EUR", currency="EUR")
        elif invalid == "wrong_column_period":
            doc["tables"][1]["cells"][0]["period"] = "2022"
        else:
            doc["report_type"] = "annual_separate"
        assert ("receivables_long", "2024-FY") not in _facts(doc)
        assert ("receivables_long", "2022-FY") not in _facts(doc)


def test_cfo_relative_header_requires_explicit_year_unit_and_exact_row_code():
    title = "Báo cáo lưu chuyển tiền tệ hợp nhất"
    date = "Cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024"
    unit = "VND"
    header = "<tr><td>Mã số</td><td>Chỉ tiêu</td><td>Năm nay</td><td>Năm trước (Đã điều chỉnh lại)</td></tr>"
    row = "<tr><td>20</td><td>Lưu chuyển tiền thuần từ (sử dụng vào) hoạt động kinh doanh</td><td>(12.345.678.901.234.567.890,12)</td><td>90</td></tr>"
    doc = _document([], html=f"{title}\n{date}\n{unit}\n<table>{header}{row}</table>", sentences=[
        {"sentence_id": f"p1-s{i}", "page": 1, "text": x}
        for i, x in enumerate((title, date, unit, header, row), 1)
    ])
    f = _facts(doc)
    assert f["cfo", "2024-FY"]["value"] == "-12345678901234567890.12"
    assert f["cfo", "2023-FY"]["value"] == "90"
    assert f["cfo", "2024-FY"]["evidence_ids"] == ["p1-s3", "p1-s2", "p1-s4", "p1-s5"]
    assert not _facts({**doc, "report_type": "annual_separate"})
    doc["sentences"] = [s for s in doc["sentences"] if s["text"] != "VND"]
    assert ("cfo", "2024-FY") not in _facts(doc)


def test_cfo_relative_header_rejects_conflicting_units_and_unlinked_rows():
    title = "Báo cáo lưu chuyển tiền tệ hợp nhất"
    date = "Cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024"
    header = "<tr><td>Mã số</td><td>Chỉ tiêu</td><td>Năm nay</td><td>Năm trước</td></tr>"
    label = "Lưu chuyển tiền thuần từ (sử dụng vào) hoạt động kinh doanh"
    row = f"<tr><td>20</td><td>{label}</td><td>100</td><td>90</td></tr>"
    decoy = f"<tr><td>21</td><td>{label}</td><td>1000</td><td>900</td></tr>"
    for data, before_table, evidence in (
        (row.replace(">100<", ">100 USD<"), "", row.replace(">100<", ">100 USD<")),
        (row.replace(">100<", ">100 cổ phiếu<"), "", row.replace(">100<", ">100 cổ phiếu<")),
        (row, "Đơn vị tính: nghìn đồng", row),
        (row, "<table><tr><td>Bảng khác</td></tr></table>", row),
        (decoy + row, "", decoy),
        (row.replace("<td>100<", '<td colspan="2">100<'), "",
         row.replace("<td>100<", '<td colspan="2">100<')),
    ):
        doc = _document([], html=f"{title}\n{date}\nVND\n{before_table}\n<table>{header}{data}</table>",
                        sentences=[
                            {"sentence_id": f"p1-s{i}", "page": 1, "text": text}
                            for i, text in enumerate((title, date, "VND", header, evidence), 1)
                        ])
        assert ("cfo", "2024-FY") not in _facts(doc)
