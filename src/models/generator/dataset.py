"""Consume TV5's reviewed TV3 JSONL exports without changing their format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from .config import GeneratorConfig
from .formatting import serialize_summary
from .inputs import Tokenizer, render_evidence


def prepare_dataset(
    path: Path,
    tokenizer: Tokenizer,
    config: GeneratorConfig,
    *,
    evidence: Literal["gold", "baseline"] = "gold",
) -> list[dict[str, Any]]:
    """Prepare reviewed train/validation examples; test remains with TV4."""
    if evidence not in {"gold", "baseline"}:
        raise ValueError("evidence must be gold or baseline")
    prepared = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            sample = json.loads(line)
            if sample.get("schema_version") != "1":
                raise ValueError("Expected TV3 export schema_version=1")
            if sample.get("split") not in {"train", "validation"}:
                raise ValueError(
                    "Only train/validation preparation is supported; test stays frozen"
                )
            if sample.get("annotation_status") not in {"reviewed", "adjudicated", "frozen"}:
                raise ValueError("Training targets must be reviewed or adjudicated by the team")
            document_id = sample["document_id"]
            if document_id in seen:
                raise ValueError(f"Duplicate document_id: {document_id}")
            seen.add(document_id)
            bundle = sample[f"{evidence}_evidence_bundle"]
            if bundle["document_id"] != document_id:
                raise ValueError("Sample and evidence bundle document_id differ")
            rendered = render_evidence(bundle, tokenizer, config)
            target = serialize_summary(sample["gold_summary"])
            target_tokens = len(tokenizer.encode(target, add_special_tokens=True))
            if target_tokens > config.max_new_tokens:
                raise ValueError(
                    f"Target needs {target_tokens} tokens, above max_new_tokens={config.max_new_tokens}; "
                    "the four-section target will not be truncated"
                )
            prepared.append(
                {
                    "schema_version": "1",
                    "sample_key": sample["sample_key"],
                    "split": sample["split"],
                    "document_id": document_id,
                    "evidence_mode": evidence,
                    **rendered.to_dict(),
                    "target_text": target,
                    "target_tokens": target_tokens,
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not prepared:
        raise ValueError(f"No reviewed samples found in {path}")
    return prepared
