"""Step 5: Export reviewed annotations into TV2 (BiLSTM) and TV3 (BARTpho) training datasets.

Usage:
    python -m scripts.annotation.export_model_datasets \
        --root data/corpus-v2 \
        --annotations-dir annotations/reviewed \
        --output-dir data/corpus-v2/exports
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from scripts.annotation.validate_annotations import (
    _load_source_record,
    validate_single_annotation,
)
from src.data.manifest import read_json, write_json
from src.models.extractor.baselines import score_baseline
from src.models.extractor.evidence import build_evidence_bundle, canonical_source_facts
from src.models.extractor.selection import select_sentences
from src.models.extractor.training_data import load_training_data


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def export_model_datasets(
    *,
    root: Path,
    annotations_dir: Path,
    output_dir: Path,
    require_reviewed: bool = True,
    verify_tv2_loader: bool = True,
    baseline_top_k: int = 12,
    baseline_token_budget: int = 1024,
) -> dict[str, Any]:
    """Build TV2 extractor manifest + TV3 generator JSONL splits from reviewed annotations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ann_files = sorted(annotations_dir.rglob("*.json"))
    if not ann_files:
        raise ValueError(f"No annotation JSON files found in {annotations_dir}")

    tv2_documents: list[dict[str, Any]] = []
    tv2_labels: list[dict[str, Any]] = []
    tv3_splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    validation_errors: list[dict[str, Any]] = []

    for path in ann_files:
        ann = read_json(path)
        source_rec = _load_source_record(root, ann)
        if source_rec is None:
            validation_errors.append(
                {"path": path.as_posix(), "errors": ["Source DocumentRecordV1 not found"]}
            )
            continue

        check = validate_single_annotation(ann, source_rec, require_reviewed=require_reviewed)
        if not check["valid"]:
            validation_errors.append({"path": path.as_posix(), "errors": check["errors"]})
            continue

        split = str(ann["split"])
        sample_key = str(ann["sample_key"])
        doc_id = str(source_rec["document_id"])
        rec_path = (root / "processed" / split / f"{sample_key}.json").resolve()
        if not rec_path.is_file():
            raise FileNotFoundError(f"Processed record missing: {rec_path}")

        gold_ids = set(ann["gold_extractive_ids"])
        # TV2 official manifest accepts train and validation only (test stays frozen!)
        if split in ("train", "validation"):
            rel_record_path = Path(
                Path(rec_path).relative_to(output_dir.resolve())
                if rec_path.is_relative_to(output_dir.resolve())
                else Path("..") / "processed" / split / f"{sample_key}.json"
            ).as_posix()
            # Ensure output_dir / rel_record_path actually resolves to rec_path
            if not (output_dir / rel_record_path).resolve().is_file():
                copied = output_dir / "records" / split / f"{sample_key}.json"
                write_json(copied, source_rec)
                rel_record_path = copied.relative_to(output_dir).as_posix()

            tv2_documents.append({"split": split, "path": rel_record_path})
            for sentence in source_rec.get("sentences", []):
                if not sentence.get("text", "").strip():
                    continue
                sid = sentence["sentence_id"]
                tv2_labels.append(
                    {
                        "document_id": doc_id,
                        "sentence_id": sid,
                        "value": 1 if sid in gold_ids else 0,
                        "status": "reviewed",
                    }
                )

        # Build TV3 generator sample with BOTH gold evidence bundle and lead-k baseline bundle
        gold_sentences = [
            {**s, "salience_score": 1.0}
            for s in source_rec.get("sentences", [])
            if s["sentence_id"] in gold_ids
        ]
        gold_tokens = sum(len(s["text"].split()) for s in gold_sentences)
        gold_bundle = build_evidence_bundle(
            source_rec,
            gold_sentences,
            method="gold",
            tokens_used=gold_tokens,
            include_page_table_facts=True,
        )
        gold_bundle["facts"] = [f for f in ann["facts"] if f.get("value") not in ("", None)]

        method, scores = score_baseline("lead-k", source_rec["sentences"], neighbors=8)
        base_sents, base_tokens = select_sentences(
            source_rec["sentences"],
            scores,
            top_k=baseline_top_k,
            token_budget=baseline_token_budget,
        )
        baseline_bundle = build_evidence_bundle(
            source_rec,
            base_sents,
            method=method,
            tokens_used=base_tokens,
            include_page_table_facts=True,
        )
        baseline_bundle["facts"] = canonical_source_facts(source_rec)

        tv3_splits[split].append(
            {
                "schema_version": "1",
                "sample_key": sample_key,
                "split": split,
                "document_id": doc_id,
                "company_id": ann["company_id"],
                "period": ann["period"],
                "report_type": ann["report_type"],
                "gold_extractive_ids": ann["gold_extractive_ids"],
                "gold_evidence_bundle": gold_bundle,
                "baseline_evidence_bundle": baseline_bundle,
                "facts": gold_bundle["facts"],
                "gold_summary": ann["gold_summary"],
                "annotation_status": ann["annotation_status"],
            }
        )

    if validation_errors:
        raise ValueError(
            "Annotation validation failed before export:\n"
            + json.dumps(validation_errors, ensure_ascii=False, indent=2)
        )

    tv2_manifest_path = output_dir / "tv2_extractor_manifest.json"
    write_json(tv2_manifest_path, {"documents": tv2_documents, "labels": tv2_labels})

    tv2_fingerprint: str | None = None
    if verify_tv2_loader and tv2_documents:
        has_train = any(d["split"] == "train" for d in tv2_documents)
        has_val = any(d["split"] == "validation" for d in tv2_documents)
        if has_train and has_val:
            loaded = load_training_data(
                tv2_manifest_path, window_size=128, overlap=32, max_tokens=128
            )
            tv2_fingerprint = loaded.fingerprint

    jsonl_hashes: dict[str, str] = {}
    for split, rows in tv3_splits.items():
        out_path = output_dir / f"tv3_generator_{split}.jsonl"
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        if text:
            text += "\n"
        out_path.write_text(text, encoding="utf-8")
        jsonl_hashes[split] = hashlib.sha256(out_path.read_bytes()).hexdigest()

    summary = {
        "tv2_manifest": tv2_manifest_path.as_posix(),
        "tv2_documents": len(tv2_documents),
        "tv2_sentence_labels": len(tv2_labels),
        "tv2_positive_labels": sum(1 for lbl in tv2_labels if lbl["value"] == 1),
        "tv2_fingerprint": tv2_fingerprint,
        "tv3_counts": {sp: len(rows) for sp, rows in tv3_splits.items()},
        "tv3_sha256": jsonl_hashes,
    }
    write_json(output_dir / "export_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m scripts.annotation.export_model_datasets",
        description="Export reviewed annotations into TV2 BiLSTM manifest and TV3 BARTpho JSONL.",
    )
    parser.add_argument("--root", type=Path, default=Path("data/corpus-v2"))
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/corpus-v2/exports"))
    parser.add_argument("--baseline-token-budget", type=int, default=1024)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--skip-tv2-loader-check", action="store_true")
    args = parser.parse_args(argv)

    summary = export_model_datasets(
        root=args.root,
        annotations_dir=args.annotations_dir,
        output_dir=args.output_dir,
        require_reviewed=not args.allow_draft,
        verify_tv2_loader=not args.skip_tv2_loader_check,
        baseline_token_budget=args.baseline_token_budget,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
