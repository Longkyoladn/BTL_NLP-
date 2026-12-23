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
from .infer import ExtractorInference
from .records import JsonObject, validate_document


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
) -> JsonObject:
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    manifest_bytes = manifest.read_bytes()
    inventory = json.loads(manifest_bytes)
    rows = inventory["documents"]
    splits = inventory["splits"]
    if inventory["schema_version"] != "1" or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty TV1 V1 artifact manifest")
    if not isinstance(splits, list) or not set(splits) <= {"train", "validation", "test"}:
        raise ValueError("Invalid artifact splits")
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
                if digest != row["sha256"] or digest != inventory["file_sha256"][relative]:
                    raise ValueError(f"Record checksum mismatch: {relative}")
                record = validate_document(json.loads(raw))
                doc = record["document_id"]
                if doc != row["document_id"] or doc in seen or record.get("split", split) != split:
                    raise ValueError(
                        f"Duplicate or inconsistent document identity/split: {relative}"
                    )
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
                ):
                    EvidenceBundleV1Contract.model_validate(bundle)
                    filename = f"{split}/{method}.jsonl"
                    if filename not in streams:
                        path = stage / filename
                        path.parent.mkdir(exist_ok=True)
                        streams[filename] = stack.enter_context(path.open("xb"))
                    bundle.update(
                        split=split,
                        requested_method=method,
                        input_audit=audit,
                        synthetic=(record.get("metadata") or {}).get("synthetic") is True,
                    )
                    if "sample_key" in row:
                        bundle["sample_key"] = row["sample_key"]
                    streams[filename].write(canonical(bundle) + b"\n")
                    statuses[audit["input_status"]] += 1
        summary = {
            "dataset_version": inventory["dataset_version"],
            "source_status": inventory["status"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "checkpoint_sha256": checkpoint_hashes,
            "tokenizer": counter.name,
            "token_budget": token_budget,
            "top_k": top_k,
            "documents_per_split": dict(counts),
            "input_status_counts": dict(statuses),
            "files": {
                name: {"rows": counts[name.split("/")[0]], "sha256": checksum(stage / name)}
                for name in sorted(streams)
            },
        }
        (stage / "export_summary.json").write_bytes(canonical(summary) + b"\n")
        stage.rename(output)
    return summary
