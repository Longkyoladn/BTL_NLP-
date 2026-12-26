"""Export TV1 artifact manifests as split-specific JSONL EvidenceBundleV1 files."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from schemas.contracts import EvidenceBundleV1Contract
from src.data.manifest import canonical, checksum, safe_path

from .bartpho import BartphoCounter
from .budget_report import audited_bundles
from .evidence import FactPolicy
from .infer import ExtractorInference
from .records import JsonObject, validate_document


def _manifest_entries(
    inventory: JsonObject,
) -> tuple[list[JsonObject], list[str], dict[str, str], str]:
    if "documents" in inventory:
        rows = inventory["documents"]
        splits = inventory["splits"]
        if inventory.get("schema_version") != "1" or not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty TV1 V1 artifact manifest")
        if not isinstance(splits, list) or not set(splits) <= {"train", "validation", "test"}:
            raise ValueError("Invalid artifact splits")
        return rows, splits, inventory["file_sha256"], str(inventory["status"])
    sha_map = inventory.get("sha256")
    if not isinstance(sha_map, dict) or not sha_map:
        raise ValueError("Expected a nonempty TV1 V1 artifact or official manifest")
    rows = []
    splits_found: set[str] = set()
    for rel, digest in sorted(sha_map.items()):
        parts = Path(rel).parts
        if (
            len(parts) >= 4
            and parts[0] == "official"
            and parts[1] == "records"
            and rel.endswith(".json")
        ):
            split = parts[2]
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Invalid official manifest split: {split}")
            splits_found.add(split)
            rows.append(
                {
                    "split": split,
                    "record_path": rel,
                    "sha256": digest,
                    "sample_key": Path(rel).stem,
                }
            )
    if not rows:
        raise ValueError("Official manifest contains no record entries")
    return rows, sorted(splits_found), sha_map, str(inventory.get("release_scope", "official"))


def _filter_frozen_test_rows(
    rows: list[JsonObject],
    manifest_dir: Path,
    file_sha256: dict[str, str],
    frozen_manifest: Path,
) -> tuple[list[JsonObject], dict[str, str], str]:
    frozen_bytes = frozen_manifest.read_bytes()
    frozen = json.loads(frozen_bytes)
    samples = frozen.get("samples")
    if (
        frozen.get("split") != "test"
        or not isinstance(samples, list)
        or not samples
        or frozen.get("total_samples") != len(samples)
    ):
        raise ValueError("Invalid frozen test manifest structure")
    expected_companies: dict[str, str] = {}
    for sample in samples:
        doc_id = sample.get("document_id")
        company_id = sample.get("company_id")
        if (
            not isinstance(doc_id, str)
            or not doc_id
            or not isinstance(company_id, str)
            or not company_id
        ):
            raise ValueError("Frozen test sample requires document_id and company_id")
        if doc_id in expected_companies:
            raise ValueError(f"Duplicate document_id in frozen test manifest: {doc_id}")
        expected_companies[doc_id] = company_id

    non_test = [row for row in rows if row["split"] != "test"]
    test_by_doc: dict[str, JsonObject] = {}
    for row in rows:
        if row["split"] != "test":
            continue
        doc_id = row.get("document_id")
        if doc_id is None:
            rel = row["record_path"]
            raw = safe_path(manifest_dir, rel).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != row["sha256"] or digest != file_sha256.get(rel):
                raise ValueError(f"Record checksum mismatch: {rel}")
            doc_id = json.loads(raw).get("document_id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in test_by_doc:
            raise ValueError(f"Duplicate or invalid test document_id in manifest: {doc_id}")
        test_by_doc[doc_id] = row

    missing = [doc_id for doc_id in expected_companies if doc_id not in test_by_doc]
    if missing:
        raise ValueError(f"Frozen test manifest documents missing from test split: {missing[:3]}")

    selected_test = [test_by_doc[doc_id] for doc_id in expected_companies]
    return (
        [*non_test, *selected_test],
        expected_companies,
        hashlib.sha256(frozen_bytes).hexdigest(),
    )


def export_bundles(
    manifest: Path,
    output: Path,
    m3a_path: Path,
    m3b_path: Path,
    counter: BartphoCounter,
    *,
    device: str = "cpu",
    top_k: int = 5,
    token_budget: int = 1024,
    batch_size: int = 4,
    fact_policy: FactPolicy = "raw",
    m3b_section_bonus: float | None = None,
    frozen_test_manifest: Path | None = None,
) -> JsonObject:
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    manifest_bytes = manifest.read_bytes()
    inventory = json.loads(manifest_bytes)
    rows, splits, file_sha256, source_status = _manifest_entries(inventory)
    frozen_companies: dict[str, str] = {}
    frozen_sha256: str | None = None
    if frozen_test_manifest is not None:
        rows, frozen_companies, frozen_sha256 = _filter_frozen_test_rows(
            rows, manifest.parent, file_sha256, frozen_test_manifest
        )
    checkpoint_paths = {"M3a": m3a_path, "M3b": m3b_path}
    checkpoint_hashes = {key: checksum(path) for key, path in checkpoint_paths.items()}
    m3a = ExtractorInference(m3a_path, device)
    m3b = ExtractorInference(m3b_path, device)
    if any(checksum(path) != checkpoint_hashes[key] for key, path in checkpoint_paths.items()):
        raise ValueError("Checkpoint changed while loading models")
    seen: set[str] = set()
    company_splits: dict[str, str] = {}
    counts: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        with ExitStack() as stack:
            streams: dict[str, BinaryIO] = {}
            for row in rows:
                split, relative = row["split"], row["record_path"]
                if split not in splits:
                    raise ValueError(f"Undeclared split {split} for {relative}")
                raw = safe_path(manifest.parent, relative).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest != row["sha256"] or digest != file_sha256[relative]:
                    raise ValueError(f"Record checksum mismatch: {relative}")
                record = validate_document(json.loads(raw))
                doc = record["document_id"]
                expected_doc = row.get("document_id")
                record_split = record.get("split")
                if (
                    (expected_doc is not None and doc != expected_doc)
                    or doc in seen
                    or (record_split is not None and record_split != split)
                ):
                    raise ValueError(
                        f"Duplicate or inconsistent document identity/split: {relative}"
                    )
                if doc in frozen_companies and record.get("company_id") != frozen_companies[doc]:
                    raise ValueError(f"Frozen test company_id mismatch for {doc}")
                seen.add(doc)
                company = record.get("company_id")
                if company and company_splits.setdefault(company, split) != split:
                    raise ValueError(f"Company appears in multiple splits: {company}")
                counts[split] += 1
                for method, bundle, audit in audited_bundles(
                    record,
                    m3a,
                    m3b,
                    counter,
                    token_budget=token_budget,
                    top_k=top_k,
                    batch_size=batch_size,
                    fact_policy=fact_policy,
                    m3b_section_bonus=m3b_section_bonus,
                ):
                    bundle.update(
                        split=split,
                        requested_method=method,
                        input_audit=audit,
                        synthetic=(record.get("metadata") or {}).get("synthetic") is True,
                    )
                    if "sample_key" in row:
                        bundle["sample_key"] = row["sample_key"]
                    EvidenceBundleV1Contract.model_validate(bundle)
                    filename = f"{split}/{method}.jsonl"
                    if filename not in streams:
                        path = stage / filename
                        path.parent.mkdir(exist_ok=True)
                        streams[filename] = stack.enter_context(path.open("xb"))
                    streams[filename].write(canonical(bundle) + b"\n")
                    statuses[audit["input_status"]] += 1
        summary = {
            "dataset_version": inventory["dataset_version"],
            "source_status": source_status,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "checkpoint_sha256": checkpoint_hashes,
            "tokenizer": counter.name,
            "token_budget": token_budget,
            "top_k": top_k,
            "fact_policy": fact_policy,
            "documents_per_split": dict(counts),
            "input_status_counts": dict(statuses),
            "files": {
                name: {"rows": counts[name.split("/")[0]], "sha256": checksum(stage / name)}
                for name in sorted(streams)
            },
        }
        if frozen_sha256 is not None:
            summary["frozen_test_manifest_sha256"] = frozen_sha256
        (stage / "export_summary.json").write_bytes(canonical(summary) + b"\n")
        stage.rename(output)
    return summary
