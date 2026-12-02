"""All tests use synthetic artifacts and mocked HTTP; no live corpus counts."""

from pathlib import Path

import pytest

from src.data.dataset_importer import import_file
from src.data.manifest import read_json
from src.preprocess.processor import process_document

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def source():
    return read_json(FIXTURES / "source.json")


@pytest.fixture
def metadata():
    return {
        "company_id": "SYNTHETIC",
        "exchange": None,
        "index_group": None,
        "sector_type": None,
        "report_type": "annual_consolidated",
        "period_end": "2024-12-31",
        "source_url": "https://example.invalid/synthetic-fixture",
        "number_locale": "vi",
        "synthetic": True,
    }


@pytest.fixture
def raw_row(tmp_path, source, metadata):
    return import_file(FIXTURES / "extracted.json", metadata, source, tmp_path)


@pytest.fixture
def record(raw_row, tmp_path):
    return process_document(raw_row, tmp_path, {})
