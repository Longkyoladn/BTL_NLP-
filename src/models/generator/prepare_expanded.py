"""Convert the pinned TV1 expanded release into isolated TV3 pilot inputs."""

import argparse
import hashlib
import json
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.models.extractor.baselines import score_baseline
from src.models.extractor.evidence import extract_ranked

from .training_data import sha256

RELEASE = "69b3e9b2b967999ce560d6413e5d3d583e667c751d84b829d00d39e0671ba665"


def source_baseline(doc: dict[str, Any], name: str) -> dict[str, Any]:
    if name == "textrank":
        # OCR tables have their own Fact Sheet and must not dominate the sentence graph.
        doc = {
            **doc,
            "sentences": [
                s
                for s in doc["sentences"]
                if "<table" not in s["text"].lower() and len(s["text"]) <= 600
            ],
        }
    method, scores = score_baseline(name, doc["sentences"], neighbors=8)
    if method != name:
        raise ValueError(f"Unexpected baseline fallback: {method}")
    return extract_ranked(
        doc,
        scores,
        method=method,
        top_k=12,
        token_budget=1024,
        counter=None,
        fact_policy="canonical_fact_sheet",
    )


def convert(task: tuple[Path, Path, str, str]) -> str:
    archive, out, split, line = task
    row = json.loads(line)
    key = row["sample_key"]
    if not re.fullmatch(r"[A-Za-z0-9_]+", key) or row["split"] != split:
        raise ValueError(key)
    rel = f"records/{split}/{key}.json"
    with zipfile.ZipFile(archive) as z:
        raw = z.read("official/" + rel)
    doc = json.loads(raw)
    if (
        doc["document_id"] != row["document_id"]
        or doc["company_id"] != row["company_id"]
        or doc["training_ready"] is not True
    ):
        raise ValueError(key)
    (out / rel).write_bytes(raw)
    row.pop("baseline_evidence_bundle")
    gold = row.pop("gold_evidence_bundle")
    row.update(
        document_path=rel,
        document_sha256=hashlib.sha256(raw).hexdigest(),
        evidence_bundles={
            "M1": source_baseline(doc, "lead-k"),
            "M2": source_baseline(doc, "textrank"),
            "M5": gold,
        },
        source_annotation_status=row["annotation_status"],
        annotation_status="ai_checked",
    )
    return json.dumps(row, ensure_ascii=False)


def prepare(archive: Path, out: Path, workers: int) -> None:
    if sha256(archive) != RELEASE:
        raise ValueError("Expected TV1 expanded release 205/32")
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z, ProcessPoolExecutor(max_workers=workers) as pool:
        info = json.loads(z.read("official_manifest.json"))
        for name, digest in info["sha256"].items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(name)
        manifest: dict[str, Any] = dict(
            schema_version="1",
            dataset_version=info["dataset_version"],
            source_sha256=RELEASE,
            review_provenance=info["provenance"],
            status="pilot_ai_checked",
            eligibility_approved=False,
            splits={},
        )
        for split, count in [("train", 205), ("validation", 32)]:
            (out / "records" / split).mkdir(parents=True)
            lines = z.read(f"official/tv3_generator_{split}.jsonl").decode("utf8").splitlines()
            if len(lines) != count:
                raise ValueError(split)
            target = out / f"{split}.jsonl"
            with target.open("w", encoding="utf8", newline="\n") as f:
                for n, row in enumerate(
                    pool.map(convert, ((archive, out, split, x) for x in lines)), 1
                ):
                    f.write(row + "\n")
                    if n % 25 == 0 or n == count:
                        print(split, n, flush=True)
            manifest["splits"][split] = dict(path=target.name, sha256=sha256(target))
        (out / "tv3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.workers)
