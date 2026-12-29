"""Export M5 evidence from frozen annotations without copying reference summaries."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from schemas.contracts import EvidenceBundleV1Contract
from src.evaluation.adjudicator import verify_frozen_test
from src.models.extractor.evidence import build_evidence_bundle


def annotations(path: Path):
    if path.is_dir():
        for file in path.rglob("*.json"):
            yield json.loads(file.read_text("utf-8-sig"))
    elif path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".json") and not name.startswith("__MACOSX/"):
                    yield json.loads(archive.read(name))
    else:
        raise ValueError("Provide a directory or ZIP of frozen JSON annotations")


def oracle(doc: dict, label: dict) -> dict:
    ids = set(label["gold_extractive_ids"])
    sentences = [{**s, "salience_score": 1.0} for s in doc["sentences"] if s["sentence_id"] in ids]
    cells = {c["cell_id"] for t in doc.get("tables", []) for c in t.get("cells", [])}
    if not sentences or ids - cells - {s["sentence_id"] for s in sentences}:
        raise ValueError(f"Missing gold sentences or cells in {doc['document_id']}")
    bundle = build_evidence_bundle(
        doc,
        sentences,
        method="gold",
        tokens_used=sum(len(s["text"].split()) for s in sentences),
        include_page_table_facts=True,
    )
    bundle["facts"] = [f for f in label["facts"] if f.get("value") not in ("", None)]
    EvidenceBundleV1Contract.model_validate(bundle)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    manifest = Path("reports/tv4/frozen_test_v2_manifest.json")
    entries = json.loads(manifest.read_text("utf8"))["samples"]
    ids = [e["document_id"] for e in entries]
    if len(ids) != 30 or len(set(ids)) != 30:
        raise ValueError("Expected 30 unique frozen document IDs")
    labels = {}
    for row in annotations(args.labels):
        if not isinstance(row, dict) or row.get("document_id") not in ids:
            continue
        key = row["document_id"]
        if key in labels:
            raise ValueError(f"Duplicate annotation for {key}")
        labels[key] = row
    if len(labels) != len(ids):
        parser.error(f"Only {len(labels)}/30 matching IDs. Provide all frozen annotations.")
    verify_frozen_test([labels[i] for i in ids], manifest)
    docs = {}
    with ZipFile("data/incoming/tv1-v2-fe90287adcf47561-test-inputs.zip") as z:
        for name in z.namelist():
            if name.startswith("processed/test/") and name.endswith(".json"):
                doc = json.loads(z.read(name))
                key = doc["document_id"]
                if key in labels:
                    if key in docs or doc["company_id"] != labels[key]["company_id"]:
                        raise ValueError(f"Ambiguous source document {key}")
                    docs[key] = doc
    lines = [json.dumps(oracle(docs[i], labels[i]), ensure_ascii=False) for i in ids]
    output = Path("artifacts/tv3-final/gold/oracle.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Exported {len(lines)} frozen M5 bundles to {output}")


if __name__ == "__main__":
    main()
