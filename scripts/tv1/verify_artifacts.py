"""Export small measured metadata reports, never raw or processed source text."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.dataset_importer import current_manifest, verify_raw
from src.data.manifest import checksum, digest, read_json, write_json
from src.data.versioning import load_version


def export_reports(root: Path, label: str, output: Path = Path("reports/tv1")) -> None:
    """Validate all artifact hashes before copying aggregate reports for review."""
    directory, records, manifest = load_version(root)
    rows = current_manifest(root)
    for row in rows:
        verify_raw(root, row)
    for name in ("statistics", "validation_report", "duplicate_report", "main_corpus_gate"):
        path = directory / (name + ".json")
        if path.exists():
            write_json(output / f"{label}_{name}.json", read_json(path))
    annotation = directory / "annotation/summary.json"
    if annotation.exists():
        write_json(output / f"{label}_annotation_summary.json", read_json(annotation))
    write_json(
        output / f"{label}_integrity.json",
        {
            "data_version": manifest["data_version"],
            "raw_artifacts_verified": len(rows),
            "processed_artifacts_verified": len(records),
            "input_count": manifest["input_count"],
            "raw_total_bytes": sum(row["file_size_bytes"] for row in rows),
            "manifest_sha256": checksum(directory / "manifest.json"),
            "input_manifest_checksum": manifest["input_manifest_checksum"],
            "output_manifest_checksum": manifest["output_manifest_checksum"],
            "source_tree_hash": manifest["source_tree_hash"],
            "git_commit": manifest["git_commit"],
            "config_hash": manifest["config_hash"],
            "processing_version": manifest["processing_version"],
            "raw_checksums": sorted(row["sha256"] for row in rows),
            "record_ids_checksum": digest(sorted(row["document_id"] for row in records)),
            "content_exported": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/data/pilot.json"))
    parser.add_argument("--label", default="pilot100")
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use an alphanumeric report label")
    export_reports(Path(read_json(args.config)["root"]), args.label)
