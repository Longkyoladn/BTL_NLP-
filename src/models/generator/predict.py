"""Batch inference for M0/M1/M2/M3/M5, retaining format failures and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import GeneratorConfig
from .formatting import parse_summary
from .infer import BartphoGenerator, load_tokenizer
from .training_data import audit_manifest, experiment_input, load_manifest


def generate_predictions(
    rows: list[dict[str, Any]],
    config: GeneratorConfig,
    experiment: str,
    metadata: dict[str, Any],
    *,
    split: str,
    tokenizer: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shared generation for audited manifests and source-only frozen-test inputs."""
    import torch

    if not rows:
        raise ValueError("Prediction split must be non-empty")
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(config)
    generator = BartphoGenerator(config, tokenizer=tokenizer)
    generator._load()
    model = generator.model
    if config.use_fact_slots and model.get_input_embeddings().num_embeddings < len(tokenizer):
        raise ValueError("Use the new slot checkpoint, not the baseline model")
    results = []
    for row in rows:
        rendered = experiment_input(row, experiment, tokenizer, config)
        if config.max_input_tokens > model.config.max_position_embeddings:
            raise ValueError("Input budget exceeds model context")
        ids = torch.tensor([rendered["input_ids"]], device=model.device)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        kwargs: dict[str, Any] = dict(config.generation_kwargs())
        if config.use_fact_slots:
            from .slots import unavailable

            kwargs["suppress_tokens"] = unavailable(tokenizer, rendered["slots"])
        start = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - start
        text = tokenizer.decode(tokens[0], skip_special_tokens=True)
        result = {
            "schema_version": "1",
            "document_id": row["document_id"],
            "company_id": row["company_id"],
            "experiment": experiment,
            "split": split,
            "raw_text": text,
            "latency_sec": latency,
            "input_tokens": len(rendered["input_ids"]),
            "dataset_version": metadata["dataset_version"],
            "model": config.model_name_or_path,
        }
        try:
            if config.use_fact_slots:
                from .slots import ground, restore

                if config.use_year_slots:
                    result["before_grounding"] = restore(text, rendered["slots"])
                    text = ground(text, rendered["slots"], hybrid_v4=config.hybrid_v4)
                    result["grounded_text"] = text

                result["used_slots"] = {
                    key: v for key, v in rendered["slots"].items() if key in text
                }
                text = restore(text, rendered["slots"])
                result["restored_text"] = text
            result["summary_draft"] = parse_summary(text)
            result["status"] = "VALID_DRAFT"
        except ValueError as exc:
            result.update(status="INVALID_FORMAT", summary_draft=None, format_error=str(exc))
        results.append(result)
    summary = {
        "samples": len(results),
        "experiment": experiment,
        "format_compliance_rate": sum(r["status"] == "VALID_DRAFT" for r in results) / len(results),
        "latency_sec": sum(r["latency_sec"] for r in results) / len(results),
        "generation_config": config.model_dump(mode="json"),
    }
    return results, summary


def predict_manifest(
    manifest: Path,
    config: GeneratorConfig,
    output: Path,
    experiment: str,
    *,
    split: str = "validation",
    development: bool = False,
    pilot: bool = False,
) -> dict[str, Any]:
    if split not in {"validation", "test"}:
        raise ValueError("Predict only validation or frozen test")
    if config.num_beams != 4 or (
        config.no_repeat_ngram_size != 3
        and not (config.use_fact_slots and (pilot or split == "test"))
    ):
        raise ValueError("V2 evaluation requires num_beams=4 and no_repeat_ngram_size=3")
    if output.exists():
        raise FileExistsError("Use a fresh prediction output to preserve prior results")
    tokenizer = load_tokenizer(config)
    audit = audit_manifest(
        manifest,
        tokenizer,
        config,
        experiments=(experiment,),
        development=development,
        pilot=pilot,
        include_test=split == "test",
        for_prediction=True,
    )
    if not audit["ready"]:
        raise ValueError("Data audit failed: " + json.dumps(audit["errors"], ensure_ascii=False))
    metadata, splits = load_manifest(manifest, include_test=split == "test")
    results, summary = generate_predictions(
        splits[split], config, experiment, metadata, split=split, tokenizer=tokenizer
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), "utf-8"
    )
    if split == "validation":
        from schemas.contracts import REQUIRED_SUMMARY_SECTIONS
        from scripts.annotation.validate_annotations import validate_single_annotation
        from src.evaluation.metrics import _rouge_l_f1, _rouge_n_f1

        # Invalid drafts stay in the denominator with zero overlap.
        scores: dict[str, list[float]] = {"rouge1": [], "rouge2": [], "rougeL": []}
        import re

        raw_l = 0.0
        checks = []
        verified = 0
        before_valid = before_verified = 0
        for result, row in zip(results, splits[split], strict=True):
            draft = result["summary_draft"] or {}
            pred = " ".join(draft.get(key, "") for key in REQUIRED_SUMMARY_SECTIONS).lower().split()
            ref = (
                " ".join(row["gold_summary"][key] for key in REQUIRED_SUMMARY_SECTIONS)
                .lower()
                .split()
            )
            raw_text = result.get(
                "before_grounding", result.get("restored_text", result["raw_text"])
            )
            if config.use_year_slots and "before_grounding" in result:
                try:
                    before = parse_summary(raw_text)
                except ValueError:
                    pass
                else:
                    before_valid += 1
                    raw_verdict = validate_single_annotation({**row, "gold_summary": before}, None)
                    before_verified += int(raw_verdict["verifier_status"] == "VERIFIED")
            raw_l += _rouge_l_f1(re.sub(r"\[[^\]]+\]", " ", raw_text).lower().split(), ref)
            scores["rouge1"].append(_rouge_n_f1(pred, ref, 1))
            scores["rouge2"].append(_rouge_n_f1(pred, ref, 2))
            scores["rougeL"].append(_rouge_l_f1(pred, ref))
            if draft:
                verdict = validate_single_annotation({**row, "gold_summary": draft}, None)
                checks.append(
                    {
                        "document_id": row["document_id"],
                        "verifier_status": verdict["verifier_status"],
                        "failed_claims": verdict["failed_claims"],
                    }
                )
                verified += int(verdict["verifier_status"] == "VERIFIED")
        summary.update({key: sum(values) / len(results) for key, values in scores.items()})
        output.with_suffix(".checks.json").write_text(
            json.dumps(checks, ensure_ascii=False, indent=2), "utf8"
        )
        summary["diagnostic_raw_rougeL"] = raw_l / len(results)
        if config.use_year_slots:
            summary["before_grounding"] = {
                "valid_drafts": before_valid,
                "verified_drafts": before_verified,
                "verified_draft_rate": before_verified / len(results),
            }
        summary["valid_drafts"] = len(checks)
        summary["verified_drafts"] = verified
        summary["verified_draft_rate"] = verified / len(results)
    output.with_suffix(".metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), "utf-8"
    )
    return summary
