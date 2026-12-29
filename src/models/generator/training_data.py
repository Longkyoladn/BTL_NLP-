"""TV3 v2 manifests, experiment inputs, and fail-closed data readiness checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from schemas.contracts import SummaryDraftV1Contract

from .config import GeneratorConfig
from .formatting import serialize_summary
from .inputs import Tokenizer, render_evidence

EXPERIMENTS = ("M0", "M1", "M2", "M3", "M5")
_FIELDS = {"M1": "baseline_evidence_bundle", "M5": "gold_evidence_bundle"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_manifest(
    path: Path, *, include_test: bool = True
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1":
        raise ValueError("Expected TV3 manifest schema_version=1")
    if not isinstance(manifest.get("splits"), dict):
        raise ValueError("Manifest splits must be an object")
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation", "test") if include_test else ("train", "validation"):
        entry = manifest.get("splits", {}).get(split)
        if not isinstance(entry, dict) or not entry.get("path"):
            raise ValueError(f"Missing splits.{split}.path")
        source = (path.parent / entry["path"]).resolve()
        if not source.is_file():
            raise ValueError(f"Missing {split} JSONL: {source}")
        if sha256(source) != entry.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {split}")
        rows = []
        for number, line in enumerate(source.read_text("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{source}:{number}: expected an object")
            row = dict(row)
            row["_base_dir"] = str(source.parent)
            rows.append(row)
        splits[split] = rows
    return manifest, splits


def source_document(row: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(row.get("document"), dict):
        return row["document"]
    if row.get("document_path"):
        path = Path(row["_base_dir"]) / row["document_path"]
        if not row.get("document_sha256") or sha256(path) != row["document_sha256"]:
            raise ValueError("Missing or incorrect document_sha256 for document_path")
        return read_json(path)
    return None


def experiment_input(
    row: dict[str, Any], experiment: str, tokenizer: Any, config: GeneratorConfig
) -> dict[str, Any]:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment}")
    if experiment == "M0":
        document = source_document(row)
        if document is None or document.get("document_id") != row.get("document_id"):
            raise ValueError("M0 requires the matching original document/document_path")
        text = "\n".join(p.get("text", "") for p in document.get("pages", []))
        if not text.strip():
            raise ValueError("M0 document has no page text")
        ids = tokenizer.encode(text, add_special_tokens=False)
        room = config.max_input_tokens - tokenizer.num_special_tokens_to_add(pair=False)
        if room < 1:
            raise ValueError("M0 budget cannot fit source tokens")
        input_ids = tokenizer.build_inputs_with_special_tokens(ids[:room])
        return {
            "source_text": tokenizer.decode(ids[:room], skip_special_tokens=True),
            "input_ids": input_ids,
            "input_tokens": len(input_ids),
            "omitted_sentence_ids": [],
            "omitted_fact_ids": [],
            "source_truncated": len(ids) > room,
        }
    bundles = row.get("evidence_bundles", {})
    if not isinstance(bundles, dict):
        raise ValueError("evidence_bundles must be an object")
    bundle = bundles.get(experiment)
    if bundle is None and experiment in _FIELDS:
        bundle = row.get(_FIELDS[experiment])
    if not isinstance(bundle, dict) or bundle.get("document_id") != row.get("document_id"):
        raise ValueError(f"Missing matching EvidenceBundleV1 for {experiment}")
    method = str(bundle.get("method", "")).lower()
    allowed = {
        "M1": ("lead",),
        "M2": ("textrank",),
        "M3": ("bilstm", "m3b"),
        "M5": ("gold", "oracle"),
    }
    if not any(name in method for name in allowed[experiment]):
        raise ValueError(f"{experiment} evidence method is incompatible: {method}")
    rendered = render_evidence(bundle, tokenizer, config).to_dict()
    if config.use_fact_slots:
        from .slots import mapping

        rendered["slots"] = mapping(bundle, rendered["fact_ids"], config.use_year_slots)
    rendered["input_ids"] = tokenizer.encode(rendered["source_text"], add_special_tokens=True)
    return rendered


def check_source_evidence(bundle: dict[str, Any], doc: dict[str, Any], row: dict[str, Any]) -> None:
    from src.models.extractor.evidence import canonical_source_facts

    sentences = {s["sentence_id"]: s["text"] for s in doc["sentences"]}
    for item in bundle.get("sentences", []):
        if sentences.get(item["sentence_id"]) != item["text"]:
            raise ValueError("Evidence sentence differs from source")
    facts = bundle.get("facts", [])
    if facts and facts == row.get("facts"):
        raise ValueError("Gold facts copied to non-oracle evidence")
    if facts:
        available = canonical_source_facts(doc) + doc.get("facts", [])
        if any(f not in available for f in facts):
            raise ValueError("Evidence facts must come from source or canonical Fact Sheet")


def audit_manifest(
    path: Path,
    tokenizer: Tokenizer | Any,
    config: GeneratorConfig,
    *,
    experiments: tuple[str, ...] = EXPERIMENTS,
    development: bool = False,
    include_test: bool = True,
    pilot: bool = False,
    for_prediction: bool = False,
) -> dict[str, Any]:
    """Check actual labels/inputs; a preparation report alone can never pass this gate."""
    report: dict[str, Any] = {
        "ready": False,
        "manifest": str(path),
        "errors": [],
        "warnings": [],
        "counts": {},
        "experiments": list(experiments),
        "token_lengths": {},
        "include_test": include_test,
        "mode": "pilot_ai_checked" if pilot else "development" if development else "official_v2",
    }
    errors = report["errors"]
    try:
        if config.use_fact_slots and (
            not (pilot or (for_prediction and include_test))
            or (
                experiments != ("M5",)
                and not (config.use_year_slots and set(experiments) <= {"M1", "M2", "M3", "M5"})
            )
        ):
            raise ValueError("Fact slots require an evidence pilot or frozen-test prediction")
        manifest, splits = load_manifest(path, include_test=include_test)
        if pilot:
            if development or include_test or manifest.get("status") != "pilot_ai_checked":
                raise ValueError("Pilot accepts only AI-checked Train/Validation without test")
            report["warnings"].append("Pilot only: AI review does not establish human approval")
        elif manifest.get("status") == "pilot_ai_checked":
            raise ValueError("Use --pilot for the AI-checked release")
        report["dataset_version"] = manifest.get("dataset_version")
        if not manifest.get("dataset_version"):
            errors.append("Missing dataset_version")
        if not pilot and manifest.get("eligibility_approved") is not True:
            errors.append("Corpus eligibility policy has not been approved by the team")
        if str(manifest.get("status", "")).startswith("preparation"):
            errors.append("Preparation-only corpus is not supervised training data")
        if manifest.get("synthetic") and not development:
            errors.append("Synthetic data cannot pass official v2 readiness")
        companies: dict[str, set[str]] = {}
        document_sets: dict[str, set[str]] = {}
        target_sets: dict[str, set[str]] = {}
        silver_ids: set[str] = set()
        for split, rows in splits.items():
            report["counts"][split] = len(rows)
            companies[split], document_sets[split], target_sets[split] = set(), set(), set()
            lengths: dict[str, Any] = {
                m: {"input": [], "target": [], "omitted_facts": 0} for m in experiments
            }
            for index, row in enumerate(rows):
                label = f"{split}[{index}] {row.get('sample_key', '')}"
                try:
                    if row.get("schema_version") != "1" or row.get("split") != split:
                        raise ValueError("schema_version or split mismatch")
                    document_id, company = row.get("document_id"), row.get("company_id")
                    if not document_id or not company:
                        raise ValueError("Missing document_id/company_id")
                    if document_id in document_sets[split]:
                        raise ValueError("Duplicate document_id")
                    document_sets[split].add(document_id)
                    companies[split].add(company)
                    if row.get("training_ready") is False:
                        raise ValueError("Record still has training_ready=false")
                    quality = row.get("annotation_status")
                    is_silver = quality == "verified_silver"
                    if pilot and quality == "ai_checked":
                        pass
                    elif is_silver:
                        if split != "train" or row.get("verifier_status") != "VERIFIED":
                            raise ValueError("Silver is allowed only in train with VERIFIED status")
                        silver_ids.add(document_id)
                    elif quality not in {"reviewed", "adjudicated", "frozen", "frozen_test"}:
                        raise ValueError("Missing reviewed target or verified_silver annotation")
                    if split != "test" and quality in {"frozen", "frozen_test"}:
                        raise ValueError("Frozen test record outside test split")
                    if split == "test":
                        if quality not in {"frozen", "frozen_test"}:
                            raise ValueError("Test labels are not frozen")
                        annotators = row.get("annotator_ids", [])
                        if len(set(annotators)) < 2 or not row.get("adjudicator_id"):
                            raise ValueError("Gold test requires two annotators and adjudicator")
                    SummaryDraftV1Contract.model_validate(row["gold_summary"])
                    document = source_document(row)
                    if document is None or document.get("document_id") != document_id:
                        raise ValueError(
                            "Missing matching original document for evidence validation"
                        )
                    from scripts.annotation.validate_annotations import validate_single_annotation

                    validation = validate_single_annotation(row, document)
                    if not validation["valid"]:
                        raise ValueError(f"Annotation/verifier gate failed: {validation['errors']}")
                    if document.get("training_ready") is False:
                        raise ValueError("Source DocumentRecordV1 still has training_ready=false")
                    source_ids = {s["sentence_id"] for s in document.get("sentences", [])}
                    source_ids.update(
                        c["cell_id"] for t in document.get("tables", []) for c in t.get("cells", [])
                    )
                    for fact in row.get("facts", []):
                        references = set(fact.get("evidence_ids", []))
                        if not references or not references <= source_ids:
                            raise ValueError(
                                "Annotation fact has missing/dangling source evidence IDs"
                            )
                    target = serialize_summary(row["gold_summary"])
                    target_ids = tokenizer.encode(target, add_special_tokens=True)
                    target_sets[split].add(" ".join(target.lower().split()))
                    if len(target_ids) > config.max_new_tokens:
                        raise ValueError(
                            f"Target has {len(target_ids)} tokens > {config.max_new_tokens}; no silent truncation"
                        )
                    for experiment in experiments:
                        if not development and experiment in {"M1", "M2", "M3"}:
                            bundle = row.get("evidence_bundles", {}).get(experiment) or row.get(
                                _FIELDS.get(experiment, ""), {}
                            )
                            check_source_evidence(bundle, document, row)
                        rendered = experiment_input(row, experiment, tokenizer, config)
                        if config.use_fact_slots:
                            from .slots import AMOUNT, mask, restore

                            masked = mask(target, rendered["slots"])
                            if restore(masked, rendered["slots"]).split() != target.split():
                                raise ValueError("Slot round-trip mismatch")
                            target_ids = tokenizer.encode(masked, add_special_tokens=True)
                            if len(target_ids) > config.max_new_tokens:
                                raise ValueError("Slot target too long")
                            report["masked_mentions"] = (
                                report.get("masked_mentions", 0)
                                + len(AMOUNT.findall(target))
                                - len(AMOUNT.findall(masked))
                            )
                            report["numeric_mentions"] = report.get("numeric_mentions", 0) + len(
                                AMOUNT.findall(target)
                            )
                        if len(rendered["input_ids"]) > config.max_input_tokens:
                            raise ValueError(f"{experiment} input exceeds token budget")
                        lengths[experiment]["input"].append(rendered["input_tokens"])
                        lengths[experiment]["target"].append(len(target_ids))
                        lengths[experiment]["omitted_facts"] += len(rendered["omitted_fact_ids"])
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    errors.append(f"{label}: {exc}")
            report["token_lengths"][split] = {
                m: {
                    "samples": len(v["input"]),
                    "max_input": max(v["input"], default=0),
                    "max_target": max(v["target"], default=0),
                    "omitted_facts": v["omitted_facts"],
                }
                for m, v in lengths.items()
            }
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if right not in splits:
                continue
            for name, sets in (
                ("company", companies),
                ("document", document_sets),
                ("target text", target_sets),
            ):
                if sets[left] & sets[right]:
                    errors.append(f"{name} leakage: {left}/{right}")
        if not development:
            if not 200 <= report["counts"]["train"] <= 300:
                errors.append("Official train must contain 200-300 reports")
            if report["counts"]["validation"] < 30 or (
                include_test and report["counts"]["test"] < 30
            ):
                errors.append("Official validation/test each require at least 30 reports")
        if any(not rows for rows in splits.values()):
            errors.append("Empty split")
        frozen_path = manifest.get("frozen_test_manifest")
        if include_test and not frozen_path:
            errors.append("Missing frozen_test_manifest")
        elif include_test and frozen_path:
            from src.evaluation.adjudicator import verify_frozen_test

            test_rows = [
                {k: v for k, v in row.items() if k != "_base_dir"} for row in splits["test"]
            ]
            verify_frozen_test(test_rows, path.parent / frozen_path)
        if silver_ids:
            audit_path = manifest.get("silver_audit_path")
            if not audit_path:
                errors.append("Verified Silver requires a human audit report")
            else:
                audit = read_json(path.parent / audit_path)
                sampled = set(audit.get("sampled_document_ids", []))
                if not sampled <= silver_ids or not audit.get("reviewer_ids"):
                    errors.append("Invalid Silver audit IDs/reviewers")
                if (
                    not math.ceil(0.15 * len(silver_ids))
                    <= len(sampled)
                    <= math.ceil(0.20 * len(silver_ids))
                ):
                    errors.append("Silver audit must cover 15-20% of Silver train")
                if (
                    not isinstance(audit.get("noise_rate"), (int, float))
                    or not 0 <= audit["noise_rate"] <= 1
                ):
                    errors.append("Silver audit requires measured noise_rate in [0,1]")
        report["warnings"].append(
            "Check omitted_facts: model sees only evidence retained under the token budget"
        )
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        errors.append(str(exc))
    report["ready"] = not errors
    return report


def prepared_split(
    path: Path, split: str, experiment: str, tokenizer: Any, config: GeneratorConfig
) -> list[dict[str, Any]]:
    _, splits = load_manifest(path, include_test=split == "test")
    records = []
    for row in splits[split]:
        rendered = experiment_input(row, experiment, tokenizer, config)
        target = serialize_summary(row["gold_summary"])
        if config.use_fact_slots:
            from .slots import mask

            target = mask(target, rendered["slots"])
        extra = {}
        if config.use_fact_slots and split == "validation":
            extra = {
                "slots": rendered["slots"],
                "reference": row["gold_summary"],
                "facts": row["facts"],
                "period": row["period"],
            }
        records.append(
            {
                **extra,
                "document_id": row["document_id"],
                "input_ids": rendered["input_ids"],
                "labels": tokenizer.encode(target, add_special_tokens=True),
            }
        )
    return records
