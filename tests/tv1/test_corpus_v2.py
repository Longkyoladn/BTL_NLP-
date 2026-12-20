from pathlib import Path

from src.data.corpus_v2 import fact_sheet, report_identity_errors
from src.data.manifest import read_json
from src.preprocess.financial_tables import financial_headers, page_section
from src.preprocess.table_extractor import structure_table
from src.preprocess.text_reader import read_ocr_text


def test_locked_v2_splits_and_source_revisions():
    manifest = read_json(Path("configs/data/corpus_v2_manifest.json"))
    split_companies = manifest["split_companies"]
    assert not set(split_companies["train"]) & set(split_companies["validation"])
    assert not set(split_companies["test"]) & (
        set(split_companies["train"]) | set(split_companies["validation"])
    )
    groups = {}
    assert len({i["sample_key"] for i in manifest["items"]}) == len(manifest["items"])
    for item in manifest["items"]:
        assert item["company_id"] in split_companies[item["split"]]
        assert groups.setdefault(item["leakage_group"], item["split"]) == item["split"]
        assert item["source_revision"] == manifest["source_revisions"][item["source_id"]]
        assert "annotator_a" not in item and "annotator_b" not in item


def test_multirow_financial_headers_keep_physical_numbers_and_evidence():
    text = """BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT
<table><tr><td rowspan="2">Chỉ tiêu</td><td colspan="2">Năm tài chính</td></tr>
<tr><td>2024 triệu VND</td><td>2023 triệu VND</td></tr>
<tr><td>Doanh thu thuần</td><td>1.234,56</td><td>(23)</td></tr>
<tr><td>Chi phí lãi vay</td><td colspan="2">-</td></tr></table>"""
    assert page_section("MỤC LỤC\n" + text) == "unknown"
    section = page_section(text)
    assert section == "income_statement"
    raw = read_ocr_text(text, preserve_grid=True)[0]["tables"][0]
    table = structure_table(financial_headers(raw, text, section, 2024), "test-id", 1, 1, "vi")
    sheet = fact_sheet(
        {
            "document_id": "test-id",
            "source_url": "https://example.invalid/fixture",
            "metadata": {"report_scope": "consolidated"},
            "provenance": {"sha256": "unit-test"},
            "tables": [table],
            "sentences": [],
        }
    )
    assert [(row["normalized_value"], row["period"], row["unit"]) for row in sheet["facts"]] == [
        ("1234560000.00", "2024-FY", "VND"),
        ("-23000000", "2023-FY", "VND"),
    ]
    assert all(row["evidence_ids"] == [row["cell_id"]] for row in sheet["facts"])
    assert sheet["counts"]["resolved"] == 2


def test_report_identity_uses_the_declared_fiscal_close():
    record = {
        "period_end": "2025-09-30",
        "pages": [{"text": "Báo cáo tài chính hợp nhất cho năm kết thúc ngày 30 tháng 9 năm 2025"}],
    }
    assert report_identity_errors(record) == []
    assert report_identity_errors({**record, "period_end": "2025-12-31"}) == [
        "ANNUAL_PERIOD_END_NOT_FOUND"
    ]
