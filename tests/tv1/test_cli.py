from __future__ import annotations

from unittest.mock import Mock

import pytest

from src.data.cli import main, write_analysis
from src.data.manifest import checksum, read_json, write_json
from src.data.source_registry import audit_huggingface
from src.data.versioning import load_version, run_preprocessing


@pytest.fixture
def cli_config(tmp_path, source):
    sources = tmp_path / "sources.json"
    config = tmp_path / "config.json"
    write_json(sources, [source])
    write_json(
        config,
        {
            "root": str(tmp_path),
            "sources_file": str(sources),
            "preprocessing": {},
            "annotation": {"sample_size": 100, "seed": 42},
        },
    )
    return config


def test_cli_build_and_analysis(raw_row, cli_config, tmp_path):
    assert main(["build", "--config", str(cli_config), "--exploratory"]) == 0
    directory, _, _ = load_version(tmp_path)
    assert read_json(directory / "main_corpus_gate.json")["status"] == "BLOCKED"
    for command in ("validate", "deduplicate", "stats", "prepare-annotation"):
        assert main([command, "--config", str(cli_config)]) == 0
    assert main(["split", "--config", str(cli_config)]) == 1
    assert main(["preprocess", "--config", str(cli_config), "--limit", "0"]) == 1
    assert main(["preprocess", "--config", str(cli_config), "--limit", "1"]) == 0


def test_cli_import_and_download_dry_run(cli_config, tmp_path, metadata):
    path = tmp_path / "synthetic.txt"
    path.write_text("Synthetic local document for CLI test only.", encoding="utf-8")
    meta = tmp_path / "metadata.json"
    write_json(meta, metadata)
    assert (
        main(
            [
                "import",
                "--config",
                str(cli_config),
                "--file",
                str(path),
                "--metadata",
                str(meta),
                "--source-id",
                "synthetic_fixture",
            ]
        )
        == 0
    )
    items = tmp_path / "items.json"
    write_json(
        items,
        [
            dict(
                metadata,
                source_id="synthetic_fixture",
                source_url="https://example.invalid/another",
            )
        ],
    )
    config = read_json(cli_config)
    config["items_file"] = str(items)
    write_json(cli_config, config)
    assert main(["download", "--config", str(cli_config), "--dry-run"]) == 0
    assert main(["download", "--config", str(cli_config), "--limit", "0"]) == 1


def test_cli_download_resume_and_failure(cli_config, tmp_path, metadata, monkeypatch):
    config = read_json(cli_config)
    items = tmp_path / "items.json"
    write_json(items, [dict(metadata, source_id="synthetic_fixture")])
    config["items_file"] = str(items)
    write_json(cli_config, config)
    mock = Mock(side_effect=ValueError("synthetic failure"))
    monkeypatch.setattr("src.data.cli.Downloader.download", mock)
    assert main(["download", "--config", str(cli_config)]) == 1
    assert mock.call_count == 1


def test_source_audit_mock(cli_config, tmp_path, monkeypatch):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = b'{"sha":"revision", "siblings":[{"rfilename":"financial_statements/AAA/2024/report.txt"}], "cardData":{}}'
    monkeypatch.setattr("src.data.source_registry.urllib.request.urlopen", lambda *a, **k: response)
    assert audit_huggingface("owner/repo")["report_text_file_count"] == 1
    assert main(["audit-sources", "--config", str(cli_config)]) == 0
    assert len(read_json(tmp_path / "metadata/source_audit.json")) == 4
    for bad in ("invalid", "a/b/c", "a/b?injected"):
        with pytest.raises(ValueError):
            audit_huggingface(bad)
    monkeypatch.setattr("src.data.cli.audit_huggingface", Mock(side_effect=OSError("unavailable")))
    assert main(["audit-sources", "--config", str(cli_config)]) == 0
    assert read_json(tmp_path / "metadata/source_audit.json")[0]["status"] == "unverified"


def test_cli_split_complete_synthetic(tmp_path, source, metadata, cli_config):
    from src.data.dataset_importer import import_file
    from src.data.manifest import write_jsonl

    # Explicit synthetic membership snapshot permits exercising the data gate.
    snapshot = tmp_path / "metadata/synthetic-index.json"
    write_json(
        snapshot,
        {
            "source_url": "https://example.invalid/synthetic-index",
            "index_group": "VN30",
            "effective_from": "2024-01-01",
            "effective_to": "2024-12-31",
            "company_ids": [f"SYNTHETIC{i}" for i in range(5)],
        },
    )
    for i, text in enumerate(
        (
            "alpha beta gamma delta epsilon",
            "one two three four five",
            "red blue green black white",
            "jan feb mar apr may",
            "spring summer autumn winter season",
        )
    ):
        path = tmp_path / f"synthetic{i}.json"
        write_json(
            path,
            {
                "pages": [
                    {
                        "page": 1,
                        "raw_text": f"SYNTHETIC{i} {text}. This is a unit test fixture.",
                        "extraction_method": "imported_structured",
                    }
                ]
            },
        )
        meta = dict(
            metadata,
            company_id=f"SYNTHETIC{i}",
            exchange="HOSE",
            sector_type="non_financial",
            index_group="VN30",
            index_snapshot={
                "relative_path": "metadata/synthetic-index.json",
                "sha256": checksum(snapshot),
            },
        )
        import_file(path, meta, source, tmp_path)
    directory = run_preprocessing(tmp_path, {})
    write_analysis(tmp_path, {"deduplication": {"threshold": 1}}, "split", directory.name, False)
    files = list((directory / "splits").glob("*/test.jsonl"))
    assert len(files) == 1
    original = files[0].read_bytes()
    write_analysis(tmp_path, {"deduplication": {"threshold": 1}}, "split", directory.name, False)
    assert files[0].read_bytes() == original
    # Mutation must not overwrite an already published artifact.
    with pytest.raises(FileExistsError):
        write_jsonl(files[0], [{"not": "original"}], immutable=True)


def test_failed_document_denominator(tmp_path, source, metadata, cli_config):
    from src.data.dataset_importer import import_file

    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff invalid UTF8")
    import_file(path, metadata, source, tmp_path)
    assert main(["build", "--config", str(cli_config), "--exploratory"]) == 1
    directory, records, manifest = load_version(tmp_path)
    assert records == []
    assert len(manifest["outcomes"]) == 1 and manifest["input_count"] == 1
    assert read_json(directory / "statistics.json")["schema_success_rate_all_inputs"] == 0
