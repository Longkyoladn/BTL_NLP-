import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.contracts import EvidenceBundleV1Contract
from src.data.manifest import checksum
from src.models.extractor.bartpho import BartphoCounter
from src.models.extractor.export import export_bundles
from src.models.generator.config import GeneratorConfig
from src.models.generator.inputs import render_evidence

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "artifact_manifest.synthetic.json"


@pytest.fixture
def export(tmp_path, monkeypatch):
    loaded = []

    def model(path, device):
        loaded.append(path.name)
        return SimpleNamespace(
            model=SimpleNamespace(use_structural_features=path.name == "m3b"),
            logits=lambda record, batch_size: {s["sentence_id"]: 0.0 for s in record["sentences"]},
        )

    monkeypatch.setattr("src.models.extractor.export.ExtractorInference", model)
    paths = [tmp_path / variant for variant in ("m3a", "m3b")]
    for path in paths:
        path.write_bytes(path.name.encode())
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [0, *text.split(), 1])
    counter = BartphoCounter("synthetic", tokenizer)
    out = tmp_path / "export"
    return (
        lambda manifest=MANIFEST: export_bundles(manifest, out, *paths, counter),
        out,
        loaded,
        tokenizer,
    )


def test_all_rows_round_trip_and_retry_preserves_output(export):
    run, out, loaded, tokenizer = export
    summary = run()
    assert loaded == ["m3a", "m3b"]
    assert summary["documents_per_split"] == {"train": 1, "validation": 2}
    assert summary["input_status_counts"] == {"OK": 8, "NO_EVIDENCE": 4}
    docs = json.loads(MANIFEST.read_text())["documents"]
    for split in ("train", "validation"):
        for method in ("lead-k", "textrank", "M3a", "M3b"):
            filename = f"{split}/{method}.jsonl"
            path = out / filename
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            assert summary["files"][filename] == {"sha256": checksum(path), "rows": len(rows)}
            assert [r["document_id"] for r in rows] == [
                d["document_id"] for d in docs if d["split"] == split
            ]
            for row in rows:
                EvidenceBundleV1Contract.model_validate(row)
                assert row["split"] == split and row["requested_method"] == method
                audit = row["input_audit"]
                if row["document_id"] == "synthetic-empty":
                    assert row["status"] == "NO_EVIDENCE" and audit["input_tokens"] == 0
                    continue
                rendered = render_evidence(row, tokenizer, GeneratorConfig())
                assert rendered.input_tokens == audit["input_tokens"] <= 1024
                assert rendered.sentence_ids == audit["input_sentence_ids"]
                assert rendered.fact_ids == audit["input_fact_ids"]
                if split == "train":
                    assert "p1-t1-r1-c1" in audit["input_cell_ids"]
    with pytest.raises(FileExistsError):
        run()
    assert json.loads((out / "export_summary.json").read_bytes()) == summary


@pytest.mark.parametrize("failure", ["duplicate", "checksum", "split", "path"])
def test_invalid_manifest_never_publishes_partial_files(export, tmp_path, failure):
    run, out, _, _ = export
    inventory = json.loads(MANIFEST.read_bytes())
    for row in inventory["documents"]:
        filename = row["record_path"]
        (tmp_path / filename).write_bytes((FIXTURES / filename).read_bytes())
    row = inventory["documents"][-1]
    if failure == "duplicate":
        inventory["documents"].append(row)
    elif failure == "checksum":
        row["sha256"] = "0" * 64
    elif failure == "split":
        row["split"] = "test"
    else:
        row["record_path"] = "../escape"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(inventory))
    with pytest.raises(ValueError):
        run(manifest)
    assert not out.exists()
