"""Validation-only comparison with explicit reviewed labels and shared selection."""

import csv
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .bartpho import BartphoCounter
from .baselines import score_baseline
from .evidence import extract_ranked
from .infer import ExtractorInference, salience_scores
from .records import JsonObject, load_document
from .training_data import synthetic_examples

METHODS = ("lead-k", "textrank", "bilstm")


@dataclass
class EvaluationDocument:
    record: JsonObject
    labels: dict[str, int] = field(default_factory=dict)
    gold_facts: dict[str, set[str]] = field(default_factory=dict)


def ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def sentence_metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    recall = ratio(tp, tp + fn)
    return {
        "precision": ratio(tp, tp + fp),
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "recall_at_token_budget": recall,
    }


def measure_document(example: EvaluationDocument, bundle: JsonObject) -> JsonObject:
    valid_ids = {s["sentence_id"] for s in example.record["sentences"] if s["text"].strip()}
    selected = {s["sentence_id"] for s in bundle["sentences"]}
    labels = {key: value for key, value in example.labels.items() if key in valid_ids}
    positives = {key for key, value in labels.items() if value == 1}
    negatives = labels.keys() - positives
    tp, fp, fn = len(positives & selected), len(negatives & selected), len(positives - selected)
    selected_reviewed = len(selected & labels.keys())
    cell_ids = {c["cell_id"] for table in example.record.get("tables", []) for c in table["cells"]}
    fact_refs = {ref for fact in bundle.get("facts", []) for ref in fact.get("evidence_ids", [])}
    available = selected | (cell_ids & fact_refs)
    covered = sum(ids <= available for ids in example.gold_facts.values())
    return {
        "document_id": example.record["document_id"],
        "actual_method": bundle["method"],
        "status": bundle["status"],
        "valid_sentences": len(valid_ids),
        "reviewed_sentences": len(labels),
        "positive_sentences": len(positives),
        "negative_sentences": len(negatives),
        "unreviewed_sentences": len(valid_ids - labels.keys()),
        "excluded_blank_labels": len(example.labels.keys() - valid_ids),
        "selected_sentences": len(selected),
        "selected_ids": [s["sentence_id"] for s in bundle["sentences"]],
        "selected_unreviewed_ids": sorted(selected - labels.keys()),
        "selected_unreviewed": len(selected - labels.keys()),
        "selected_reviewed": selected_reviewed,
        "selected_reviewed_rate": ratio(selected_reviewed, len(selected)),
        "tokens_used": bundle["tokens_used"],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **sentence_metrics(tp, fp, fn),
        "gold_facts": len(example.gold_facts),
        "covered_facts": covered,
        "fact_coverage": ratio(covered, len(example.gold_facts)),
    }


def compare(
    examples: Iterable[EvaluationDocument],
    extractor: ExtractorInference,
    *,
    top_k: int,
    token_budget: int,
    batch_size: int = 4,
    neighbors: int = 8,
    counter: BartphoCounter | None = None,
) -> JsonObject:
    if type(neighbors) is not int or neighbors < 1:
        raise ValueError("neighbors must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if any(type(value) is not int or value < 0 for value in (top_k, token_budget)):
        raise ValueError("top_k and token_budget must be non-negative integers")
    rows: dict[str, list[JsonObject]] = {method: [] for method in METHODS}
    seen = set()
    for example in examples:
        document = example.record
        identifier = document["document_id"]
        if identifier in seen:
            raise ValueError(f"Duplicate evaluation document: {identifier}")
        seen.add(identifier)
        for method in METHODS:
            start = time.perf_counter()
            if method == "bilstm":
                actual = method
                scores = salience_scores(extractor.logits(document, batch_size))
            else:
                actual, scores = score_baseline(method, document["sentences"], neighbors)
            bonus = (
                float(extractor.config.get("selection_section_bonus", 0.0))
                if method == "bilstm"
                else 0.0
            )
            bundle = extract_ranked(
                document,
                scores,
                method=actual,
                top_k=top_k,
                token_budget=token_budget,
                counter=counter,
                section_bonus=bonus,
            )
            elapsed = time.perf_counter() - start
            rows[method].append({**measure_document(example, bundle), "inference_seconds": elapsed})

    summaries = {}
    for method, documents in rows.items():
        totals = {
            key: sum(row[key] for row in documents)
            for key in (
                "valid_sentences",
                "reviewed_sentences",
                "positive_sentences",
                "negative_sentences",
                "unreviewed_sentences",
                "excluded_blank_labels",
                "selected_unreviewed",
                "selected_reviewed",
                "selected_sentences",
                "tokens_used",
                "inference_seconds",
                "tp",
                "fp",
                "fn",
                "gold_facts",
                "covered_facts",
            )
        }
        micro = sentence_metrics(totals["tp"], totals["fp"], totals["fn"])
        defined = {key: [row[key] for row in documents if row[key] is not None] for key in micro}
        no_evidence = sum(row["status"] == "NO_EVIDENCE" for row in documents)
        summaries[method] = {
            **totals,
            "documents": documents,
            "document_count": len(documents),
            "micro": micro,
            "macro": {key: ratio(sum(vals), len(vals)) for key, vals in defined.items()},
            "macro_document_counts": {key: len(vals) for key, vals in defined.items()},
            "selected_reviewed_rate": ratio(
                totals["selected_reviewed"], totals["selected_sentences"]
            ),
            "no_evidence": no_evidence,
            "no_evidence_rate": ratio(no_evidence, len(documents)),
            "fact_coverage": ratio(totals["covered_facts"], totals["gold_facts"]),
            "documents_with_gold_facts": sum(row["gold_facts"] > 0 for row in documents),
        }
    return {
        "split": "validation",
        "config": {
            "top_k": top_k,
            "token_budget": token_budget,
            "token_counter": counter.name if counter else "whitespace",
            "textrank_neighbors": neighbors,
            "bilstm_batch_size": batch_size,
            "salience_thresholds": dict.fromkeys(METHODS),
            "eligible_sentences": "nonblank",
            "device": extractor.device.type,
            "checkpoint_epoch": extractor.epoch,
            "checkpoint_config": extractor.config,
        },
        "metric_scope": "Reviewed eligible sentences only; synthetic labels in synthetic mode",
        "precision_scope": "Conditional on selected sentences with known labels; unknown selections are excluded",
        "methods": summaries,
    }


def load_validation_examples(manifest: Path | None) -> list[EvaluationDocument]:
    if manifest is None:
        records, splits, labels = synthetic_examples()
        examples = {
            r["document_id"]: EvaluationDocument(r)
            for r in records
            if splits[r["document_id"]] == "validation"
        }
        for (doc, sent), label in labels.items():
            if doc in examples:
                examples[doc].labels[sent] = label.value
        return list(examples.values())

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(key), list)
        or any(not isinstance(row, dict) for row in payload[key])
        for key in ("documents", "labels")
    ):
        raise ValueError("Evaluation manifest must contain documents and labels arrays")
    if any(row.get("split") not in ("train", "validation") for row in payload["documents"]):
        raise ValueError(
            "Evaluation accepts validation only; train rows are ignored and test is locked"
        )
    examples = {}
    source_ids = {}
    sentence_ids = {}
    for row in payload["documents"]:
        if row["split"] == "train":
            continue
        record = load_document(manifest.parent / row["path"])
        identifier = record["document_id"]
        if identifier in examples or (record.get("metadata") or {}).get("synthetic") is True:
            raise ValueError(f"Duplicate or synthetic record in validation manifest: {identifier}")
        examples[identifier] = EvaluationDocument(record)
        sentence_ids[identifier] = {s["sentence_id"] for s in record["sentences"]}
        source_ids[identifier] = sentence_ids[identifier] | {
            cell["cell_id"] for table in record.get("tables", []) for cell in table.get("cells", [])
        }
    if not examples:
        raise ValueError("No validation documents in manifest")
    for row in payload["labels"]:
        doc, sent = row["document_id"], row["sentence_id"]
        if doc not in examples or row.get("status") != "reviewed":
            continue
        value = row.get("value")
        reviewed = examples[doc].labels
        if (
            sent not in sentence_ids[doc]
            or sent in reviewed
            or type(value) is not int
            or value not in (0, 1)
        ):
            raise ValueError(f"Invalid reviewed label for {doc}/{sent}")
        reviewed[sent] = value
    gold_facts = payload.get("gold_facts", [])
    if not isinstance(gold_facts, list) or any(not isinstance(row, dict) for row in gold_facts):
        raise ValueError("gold_facts must be an array of objects")
    for row in gold_facts:
        doc = row["document_id"]
        if (
            doc not in examples
            or row.get("status") != "reviewed"
            or row.get("evidence_status") != "reviewed"
        ):
            continue
        refs, fact_id = row["evidence_ids"], row["fact_id"]
        facts = examples[doc].gold_facts
        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(ref, str) or ref not in source_ids[doc] for ref in refs)
            or not isinstance(fact_id, str)
            or not fact_id
            or fact_id in facts
        ):
            raise ValueError(f"Invalid reviewed gold fact for {doc}/{fact_id}")
        facts[fact_id] = set(refs)
    return list(examples.values())


def write_csv(path: Path, report: JsonObject) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        fields = [
            "method",
            "document_id",
            "actual_method",
            "status",
            "selected_sentences",
            "tokens_used",
            "inference_seconds",
            "reviewed_sentences",
            "selected_unreviewed",
            "selected_reviewed",
            "selected_reviewed_rate",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "recall_at_token_budget",
            "fact_coverage",
        ]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for method, summary in report["methods"].items():
            writer.writerows({"method": method, **row} for row in summary["documents"])
