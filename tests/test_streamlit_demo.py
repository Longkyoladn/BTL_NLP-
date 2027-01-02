import json

import pytest

from src.web.report import checks_html, exports, info, metrics, reject_message, sections
from src.web.service import (
    ROOT,
    ReportError,
    available_models,
    extract_preview,
    read_document,
    sample_bytes,
    samples,
)


def test_all_saved_reports():
    data = samples()
    assert len(data) == 30
    checked = 0
    for key, row in data.items():
        report = dict(row, model="M3", source="Kết quả đã lưu")
        company, year, claims, count = info(report)
        assert key.startswith(f"{company}_{year}_")
        if row["overall_status"] == "VERIFIED":
            assert len(claims) == count > 0
            checked += count
            assert len(sections(report)) == 4
            assert all(
                a in b for a, b in zip(sections(report, True).values(), sections(report).values())
            )
            page, text, audit = exports(report, False, "")
            assert company in page and year in text
            assert json.loads(audit)["full_report_checks"] == claims
            assert "Khớp" in checks_html(report)
        else:
            assert not sections(report)
            assert "248" in reject_message(report)
    assert checked == 696


def test_units_and_trace():
    row = samples()["CRE_2021_annual_consolidated"]
    assert metrics(row)[0][1] == "5.597,58 tỷ đồng"
    assert "p8-t1-r4-c3" in checks_html(row, "doanh thu")
    assert "p8-t1-r4-c3" not in checks_html(row, "tổng tài sản")
    assert "p8-t1-r4-c3" in checks_html(row, "biên lợi nhuận gộp")


@pytest.mark.parametrize("data", [b"{", b"{}", b"null", b"[]", b""])
def test_bad_json(data):
    with pytest.raises(ReportError):
        read_document(data)


def test_pdf_in_memory(monkeypatch):
    from src.preprocess import pdf_reader

    def pages(stream, config):
        assert stream.read() == b"%PDF-fixture"
        return [
            dict(
                page=1,
                raw_text="Doanh thu của công ty tăng trong năm tài chính vừa qua.",
                tables=[{"rows": [["Chỉ tiêu", None], ["Doanh thu", "200"]]}],
            )
        ]

    monkeypatch.setattr(pdf_reader, "read_pdf", pages)
    doc = read_document(b"%PDF-fixture", True, "CRE", 2021)
    row = extract_preview(doc)
    assert row["overall_status"] == "PREVIEW"
    assert "(tr. 1)" in row["preview"]["business_results"]


def test_user_content_escaped():
    doc = read_document(sample_bytes("CRE_2021_annual_consolidated"))
    doc["company_id"] = "<script>alert(1)</script>"
    row = extract_preview(doc)
    assert row["overall_status"] == "PREVIEW"
    assert not info(row)[2]
    assert "<script>" not in exports(row, False, "")[0]


def test_no_extractor_no_live_m3(monkeypatch):
    monkeypatch.setenv("TV2_CHECKPOINT", str(ROOT / "missing.ckpt"))
    assert not {"M3", "M4"}.intersection(available_models())


def test_ui_flow():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=25).run()
    assert not app.exception and len(app.tabs) == 3
    app.segmented_control[2].set_value("Rút gọn").run()
    assert not app.exception
    app.selectbox[0].select("DHC").run()
    app.segmented_control[1].set_value("2022").run()
    assert not app.exception and "248" in app.warning[0].value
    assert len(app.get("download_button")) == 1
    app.segmented_control[0].set_value("Tải tệp lên").run()
    assert not app.exception and len(app.get("file_uploader")) == 1
