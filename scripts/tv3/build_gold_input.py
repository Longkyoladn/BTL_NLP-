"""Package reviewed source code and frozen-test source pages, without Gold labels or weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def build_gold_input(docs_dir: Path, manifest: Path, output: Path) -> str:
    if output.exists():
        raise FileExistsError("Use a fresh Gold input archive")
    root = Path(__file__).resolve().parents[2]
    frozen = json.loads(manifest.read_text("utf-8"))
    entries = frozen["samples"]
    ids = [entry["document_id"] for entry in entries]
    if frozen.get("split") != "test" or len(ids) < 30 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least 30 unique frozen test documents")
    if frozen.get("total_samples") != len(ids):
        raise ValueError("Frozen manifest total_samples mismatch")
    documents = {}
    for path in sorted(docs_dir.glob("*.json")):
        doc = json.loads(path.read_text("utf-8"))
        if doc.get("document_id") not in ids:
            continue
        if doc["document_id"] in documents:
            raise ValueError("Duplicate source document")
        documents[doc["document_id"]] = doc
    rows = []
    for entry in entries:
        doc = documents.get(entry["document_id"])
        if doc is None or doc.get("company_id") != entry["company_id"]:
            raise ValueError(f"Missing/mismatched source document: {entry['document_id']}")
        rows.append(
            {
                "schema_version": "1",
                "document_id": doc["document_id"],
                "company_id": doc["company_id"],
                "split": "test",
                "document": {
                    "document_id": doc["document_id"],
                    "pages": [{"page": p["page"], "text": p["text"]} for p in doc["pages"]],
                },
            }
        )
    files = {
        "src/__init__.py": b"",
        "src/models/__init__.py": b"",
        "frozen_test_v2_manifest.json": manifest.read_bytes(),
        "checkpoint_manifest.json": (root / "docs/tv3/checkpoint_manifest.json").read_bytes(),
        "TV3_Gold30_pages.jsonl": "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ).encode(),
    }
    paths = [root / "schemas/__init__.py", root / "schemas/contracts.py"]
    paths.extend(sorted((root / "src/models/generator").glob("*.py")))
    for path in paths:
        files[path.relative_to(root).as_posix()] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("SOURCE_SHA256SUMS.json", json.dumps(hashes, indent=2))
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, required=True)
    parser.add_argument(
        "--frozen-manifest", type=Path, default=Path("reports/tv4/frozen_test_v2_manifest.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = build_gold_input(args.docs_dir, args.frozen_manifest, args.output)
    print(json.dumps({"archive": str(args.output), "sha256": digest}))


if __name__ == "__main__":
    main()
