from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.data.annotation import prepare_annotation
from src.data.dataset_importer import current_manifest, import_file, verify_raw
from src.data.deduplication import find_duplicates, shingles
from src.data.manifest import (
    atomic_write,
    checksum,
    digest,
    read_json,
    safe_path,
    write_json,
)
from src.data.source_registry import authorize
from src.data.splitter import create_splits, leakage_report
from src.data.statistics import dataset_statistics, describe, eda_svg
from src.data.validator import validate_record
from src.data.versioning import load_version, run_preprocessing
from src.preprocess.processor import corpus_eligibility


@pytest.mark.parametrize("relative", ["../escape", "/escape", "C:/Windows", "a\\b", ""])
def test_unsafe_paths(tmp_path, relative):
    with pytest.raises(ValueError):
        safe_path(tmp_path, relative)


def test_atomic_immutable_and_raw_alias(tmp_path, source, metadata, raw_row):
    path = tmp_path / "artifact.json"
    atomic_write(path, b"abc", immutable=True)
    atomic_write(path, b"abc", immutable=True)
    with pytest.raises(FileExistsError):
        atomic_write(path, b"def", immutable=True)
    renamed = tmp_path / "renamed.json"
    renamed.write_bytes((tmp_path / raw_row["relative_path"]).read_bytes())
    another = import_file(renamed, metadata, source, tmp_path)
    assert another["sha256"] == raw_row["sha256"]
    assert len(current_manifest(tmp_path)) == 1
    assert checksum(verify_raw(tmp_path, raw_row)) == raw_row["sha256"]
    conflicting = dict(metadata, company_id="OTHER_SYNTHETIC")
    import_file(renamed, conflicting, source, tmp_path)
    with pytest.raises(ValueError, match="Conflicting metadata"):
        current_manifest(tmp_path)


def test_import_limits_and_auth(tmp_path, source, metadata):
    path = tmp_path / "test.pdf"
    path.write_bytes(b"html")
    with pytest.raises(ValueError, match="signature"):
        import_file(path, metadata, source, tmp_path)
    path = tmp_path / "test.txt"
    path.write_text("abc")
    with pytest.raises(ValueError, match="oversized"):
        import_file(path, metadata, source, tmp_path, max_bytes=2)
    with pytest.raises(PermissionError):
        import_file(path, metadata, dict(source, use_status="pending"), tmp_path)
    with pytest.raises(PermissionError):
        import_file(path, metadata, dict(source, allowed_formats=["pdf"]), tmp_path)
    with pytest.raises(PermissionError):
        import_file(path, metadata, dict(source, max_documents=0), tmp_path)
    path = tmp_path / "file.csv"
    path.write_text("abc")
    with pytest.raises(ValueError, match="formats"):
        import_file(path, metadata, source, tmp_path)
    with pytest.raises(PermissionError):
        authorize(dict(source, terms_url=None))
    for url in ("http://example.invalid/a", "https://user:password@example.invalid/a"):
        with pytest.raises(ValueError):
            authorize(source, url)
    with pytest.raises(PermissionError):
        authorize(source, "https://unapproved.invalid/a")
    with pytest.raises(PermissionError):
        authorize(
            dict(source, allowed_url_path_prefix="/reports/"), "https://example.invalid/questions/x"
        )


@pytest.mark.parametrize(
    "mutation",
    [
        {"schema_version": "2"},
        {"document_id": "bad"},
        {"period_end": "2024-02-31"},
        {"company_id": None},
        {"report_type": "unknown"},
        {"pages": []},
        {"pages": "bad"},
        {"provenance": None},
        {"annotation_status": "reviewed"},
        {"gold_summary": "fake"},
        {"processing_status": "UNREADABLE"},
        {"training_ready": True},
        {"sentences": ["bad"]},
    ],
)
def test_invalid_schema(record, mutation):
    record.update(mutation)
    assert validate_record(record)


def test_nested_validation(record, tmp_path):
    assert not validate_record(record, tmp_path)
    for change in (
        lambda r: r["sentences"][0].update(page=999),
        lambda r: r["sentences"][0].update(source_span=[999999, 9999999]),
        lambda r: r["sentences"][1].update(sentence_id=r["sentences"][0]["sentence_id"]),
        lambda r: r["tables"][0]["cells"][0].update(table_id="missing"),
        lambda r: r["facts"][0].update(evidence_ids=["missing"]),
        lambda r: r["facts"][0].update(value=1.5),
        lambda r: r["facts"][0].update(value="NaN"),
        lambda r: r["pages"][0].update(page=0),
        lambda r: r["pages"][0].update(text=None),
        lambda r: r["tables"][0]["cells"][0].update(row_index=-1),
    ):
        bad = copy.deepcopy(record)
        change(bad)
        assert validate_record(bad)


def make_records(record, count=10):
    records = []
    for index in range(count):
        item = copy.deepcopy(record)
        item.update(
            document_id=f"sha256:{index:064x}",
            company_id=f"SYNTHETIC{index}",
            training_ready=True,
            corpus_status="main_eligible",
            normalized_checksum=f"text{index}",
        )
        item["provenance"]["sha256"] = f"{index:064x}"
        item["metadata"] = {}
        records.append(item)
    return records


def test_exact_and_near_duplicates(record):
    records = make_records(record, 3)
    duplicate = find_duplicates(records)
    assert len(duplicate["pairs"]) == 3  # Different IDs but identical source text.
    assert all(p["reason"] == "near_jaccard" for p in duplicate["pairs"])
    records[1]["normalized_checksum"] = records[0]["normalized_checksum"]
    records[2]["provenance"]["sha256"] = records[0]["provenance"]["sha256"]
    reasons = {pair["reason"] for pair in find_duplicates(records)["pairs"]}
    assert reasons == {"raw_checksum", "normalized_checksum", "near_jaccard"}
    assert shingles({"pages": [{"text": ""}]}) == set()
    assert find_duplicates([])["groups"] == []
    with pytest.raises(ValueError):
        find_duplicates(records, threshold=0)
    with pytest.raises(ValueError):
        find_duplicates([record, record])
    with pytest.raises(ValueError):
        find_duplicates([record] * 501)


def test_company_and_connected_splits(record):
    records = make_records(record)
    records[1]["company_id"] = records[0]["company_id"]
    records[3]["metadata"]["parent_company_id"] = records[2]["company_id"]
    records[5]["metadata"]["report_revision_group"] = "revision"
    records[6]["metadata"]["report_revision_group"] = "revision"
    records[7]["metadata"]["related_document_ids"] = [records[8]["document_id"]]
    duplicates = {
        "groups": [
            {
                "group_id": "dup",
                "document_ids": [records[4]["document_id"], records[9]["document_id"]],
            }
        ]
    }
    split = create_splits(records, duplicates)
    assert split == create_splits(list(reversed(records)), duplicates)
    for first, second in ((0, 1), (2, 3), (5, 6), (7, 8), (4, 9)):
        assert (
            split["assignments"][records[first]["document_id"]]
            == split["assignments"][records[second]["document_id"]]
        )
    assert set(split["assignments"].values()) == {"train", "validation", "test"}
    assert split["leakage_report"]["passed"]


def test_leakage_gates(record):
    records = make_records(record, 3)
    assignments = {r["document_id"]: s for r, s in zip(records, ("train", "validation", "test"))}
    records[1]["company_id"] = records[0]["company_id"]
    assert not leakage_report(records, assignments, {"groups": []})["passed"]
    records[2]["exchange"] = "HNX"
    assert any(
        v["field"] == "external_hnx_test"
        for v in leakage_report(records, assignments, {})["violations"]
    )
    assert not leakage_report(records, {}, {})["passed"]
    with pytest.raises(ValueError, match="TOO_FEW"):
        create_splits(records, {})
    with pytest.raises(ValueError, match="NO_ELIGIBLE"):
        create_splits([record], {})
    with pytest.raises(ValueError):
        create_splits([], {}, ratios=[0.5, 0.5, 0.5])


def test_snapshot_validation(tmp_path):
    metadata = {
        "exchange": "HOSE",
        "sector_type": "non_financial",
        "index_group": "VN30",
        "company_id": "SYNTHETIC",
        "period_end": "2024-12-31",
    }
    assert corpus_eligibility(metadata, tmp_path) == ["INDEX_SNAPSHOT_MISSING"]
    path = tmp_path / "snapshots/synthetic.json"
    write_json(
        path,
        {
            "source_url": "https://example.invalid/synthetic",
            "index_group": "VN30",
            "effective_from": "2024-01-01",
            "effective_to": "2024-12-31",
            "company_ids": ["SYNTHETIC"],
        },
    )
    metadata["index_snapshot"] = {
        "relative_path": "snapshots/synthetic.json",
        "sha256": checksum(path),
    }
    assert corpus_eligibility(metadata, tmp_path) == []
    metadata["period_end"] = "2025-12-31"
    assert corpus_eligibility(metadata, tmp_path) == ["INDEX_SNAPSHOT_INVALID"]


def test_version_resume_and_corrupt_output(tmp_path, raw_row):
    directory = run_preprocessing(tmp_path, {})
    manifest = read_json(directory / "manifest.json")
    assert run_preprocessing(tmp_path, {}) == directory
    _, records, _ = load_version(tmp_path)
    assert len(records) == 1
    assert records[0]["data_version"] == directory.name
    assert run_preprocessing(tmp_path, {"min_text_chars": 31}) != directory
    record_path = directory / manifest["record_artifacts"][0]["relative_path"]
    record_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="CHECKSUM"):
        load_version(tmp_path, directory.name)
    with pytest.raises(ValueError, match="preserved"):
        run_preprocessing(tmp_path, {})
    assert read_json(directory / "manifest.json") == manifest


def test_statistics_annotation_and_failures(record):
    manifest = {
        "data_version": "test",
        "input_count": 2,
        "outcomes": [
            {"status": "success", "training_ready": False},
            {"status": "failed", "error": "UNREADABLE", "training_ready": False},
        ],
    }
    statistics = dataset_statistics([record], manifest)
    assert statistics["schema_pass_rate_created"] == 1
    assert statistics["schema_success_rate_all_inputs"] == 0.5
    assert statistics["unreadable_documents"] == 1
    assert "<svg" in eda_svg(statistics)
    assert describe([])["mean"] is None
    result = prepare_annotation([record])
    assert result["summary"]["human_reviewed"] == 0
    assert result["summary"]["selected"] == 3
    assert result["summary"]["shortfall"] == 97
    assert result == prepare_annotation([record])
    assert result["annotation_inputs"][0]["gold_summary"] is None
    with pytest.raises(ValueError):
        prepare_annotation([], sample_size=0)
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})


def test_serialized_handoff_fixture():
    fixture_dir = Path(__file__).parent / "fixtures"
    record = read_json(fixture_dir / "document_record_v1.json")
    assert not validate_record(record)
    assert record["provenance"]["sha256"] == checksum(fixture_dir / "extracted.json")
    assert record["metadata"]["synthetic"] is True
    assert record["annotation_status"] == "unlabeled"
    assert record["training_ready"] is False
