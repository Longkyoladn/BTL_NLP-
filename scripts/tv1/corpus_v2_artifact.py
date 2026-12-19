"""Pack or verify local preparation ZIPs with separate train/validation and test inputs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from src.data.manifest import checksum, read_json, safe_path, write_json

MANIFEST = "artifact_manifest.json"


def package(root: Path, config: Path, output: Path) -> list[dict[str, Any]]:
    report = read_json(root / "corpus_v2_build_report.json")
    items = {r["sample_key"]: r for r in read_json(config)["items"]}
    if report["leakage_status"] != "clean":
        raise ValueError("Resolve split leakage before packaging")
    duplicate_ids = {
        d
        for g in report["deduplication"]["groups"]
        for d in g["document_ids"]
        if d != g["canonical_document_id"]
    }
    artifacts = []
    for name, splits in (("preparation", {"train", "validation"}), ("test-inputs", {"test"})):
        rows = [
            r
            for r in report["records"]
            if r["split"] in splits
            and r["document_id"] not in duplicate_ids
            and r["fact_sheet"].get("resolved", 0)
        ]
        if not rows:
            raise ValueError(f"No records with resolved facts for {name}")
        files = {}
        for row in rows:
            record = safe_path(root, row["record_path"])
            if checksum(record) != row["sha256"]:
                raise ValueError("Processed record changed after validation")
            files[row["record_path"]] = record
            packet = row["packet_dir"]
            for filename in (
                "reading_guide.md",
                "fact_sheet.json",
                "annotation_template.json",
                "annotator_a.json",
                "annotator_b.json",
            ):
                p = safe_path(root, f"{packet}/{filename}")
                if p.is_file():
                    if filename in {
                        "annotation_template.json",
                        "annotator_a.json",
                        "annotator_b.json",
                    }:
                        a = read_json(p)
                        if (
                            a["annotation_status"] != "unlabeled"
                            or any(a["gold_summary"].values())
                            or a["gold_extractive_ids"]
                            or any(
                                f["value"] or f["evidence_ids"] or f["formula"] for f in a["facts"]
                            )
                            or a["document_id"] != row["document_id"]
                        ):
                            raise ValueError("Unexpected annotation content")
                    files[f"{packet}/{filename}"] = p
            slots = (
                ("annotation_template.json",)
                if row["split"] == "train"
                else ("annotator_a.json", "annotator_b.json")
            )
            required = (*slots, "fact_sheet.json", "reading_guide.md")
            if any(f"{packet}/{filename}" not in files for filename in required):
                raise ValueError("Incomplete annotation packet")
        metadata = {
            "dataset_version": report["dataset_version"],
            "schema_version": "1",
            "status": "preparation_only_eligibility_pending",
            "splits": sorted(splits),
            "documents": [{**r, "source": items[r["sample_key"]]} for r in rows],
            "file_sha256": {n: checksum(p) for n, p in sorted(files.items())},
            "source_revisions": report["source_revisions"],
            "license": "CC BY-NC 4.0",
            "attribution": "ViFinQA contributors and TiniX AI, TiniX Vietnam OCR Annual Financial Statements (2015–2025)",
        }
        output.mkdir(parents=True, exist_ok=True)
        target = output / f"{report['dataset_version']}-{name}.zip"
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            archive = Path(tmp) / "archive.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
                for path, p in sorted(files.items()):
                    entry = zipfile.ZipInfo(path)
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    with p.open("rb") as source, z.open(entry, "w") as target_stream:
                        shutil.copyfileobj(source, target_stream)
                z.writestr(zipfile.ZipInfo(MANIFEST), json.dumps(metadata, ensure_ascii=False))
                z.writestr(
                    zipfile.ZipInfo("README.md"),
                    "Local preparation corpus. Extract and load processed records and corresponding Fact Sheets. Eligibility and labels are pending. No raw download or preprocessing required.\n",
                )
                z.writestr(
                    zipfile.ZipInfo("SHA256SUMS"),
                    "".join(f"{h}  {n}\n" for n, h in metadata["file_sha256"].items()),
                )
            if target.exists():
                if checksum(target) != checksum(archive):
                    raise FileExistsError(f"Release already exists: {target}")
            else:
                archive.rename(target)
        artifacts.append(
            {
                "file": target.name,
                "size_bytes": target.stat().st_size,
                "sha256": checksum(target),
                "documents": len(rows),
                "splits": sorted(splits),
            }
        )
    write_json(output / f"{report['dataset_version']}-archives.json", artifacts, immutable=True)
    return artifacts


def receive(archive: Path, expected_sha256: str, destination: Path) -> dict[str, Any]:
    if archive.is_symlink() or checksum(archive) != expected_sha256 or destination.exists():
        raise ValueError("Expected unchanged archive and a fresh destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read(MANIFEST))
            expected = manifest["file_sha256"]
            names = z.namelist()
            if len({n.casefold() for n in names}) != len(names) or set(names) != set(expected) | {
                MANIFEST,
                "README.md",
                "SHA256SUMS",
            }:
                raise ValueError("Archive inventory mismatch")
            for name in names:
                if ".." in PurePosixPath(name).parts or not re.fullmatch(
                    r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name
                ):
                    raise ValueError("Unsafe archive path")
                target = safe_path(stage, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as s, target.open("xb") as t:
                    shutil.copyfileobj(s, t)
                if name in expected and checksum(target) != expected[name]:
                    raise ValueError("Internal checksum mismatch")
        stage.rename(destination)
    return {
        "dataset_version": manifest["dataset_version"],
        "status": manifest["status"],
        "verified_files": len(expected),
        "documents": len(manifest["documents"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/corpus-v2"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("configs/data/corpus_v2_manifest.json")
    )
    parser.add_argument("--output", type=Path, default=Path("data/releases"))
    parser.add_argument("--receive", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.receive:
        if not args.sha256:
            parser.error("--receive requires --sha256")
        print(json.dumps(receive(args.receive, args.sha256, args.output)))
    else:
        print(json.dumps(package(args.root, args.manifest, args.output)))


if __name__ == "__main__":
    main()
