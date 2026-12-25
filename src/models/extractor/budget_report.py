"""Compare TV2 bundles and the evidence retained by the TV3 input renderer."""

import csv
import json
from collections.abc import Iterator
from typing import TextIO

from src.models.generator.config import GeneratorConfig
from src.models.generator.inputs import render_evidence

from .bartpho import BartphoCounter
from .baselines import score_baseline
from .evidence import FactPolicy, extract_ranked
from .infer import ExtractorInference, salience_scores
from .records import JsonObject


def audit_bundle(
    document: JsonObject, bundle: JsonObject, counter: BartphoCounter, config: GeneratorConfig
) -> JsonObject:
    sentences = [s["sentence_id"] for s in bundle["sentences"]]
    facts = {f["fact_id"]: f for f in bundle["facts"]}
    source_cells = {c["cell_id"] for table in document.get("tables", []) for c in table["cells"]}

    def cells(fact_ids: list[str]) -> list[str]:
        return sorted(
            {ref for fid in fact_ids for ref in facts[fid]["evidence_ids"]} & source_cells
        )

    input_tokens = 0
    kept_sentences: list[str] = []
    kept_facts: list[str] = []
    status = "NO_EVIDENCE"
    if sentences:
        try:
            rendered = render_evidence(bundle, counter.tokenizer, config)
        except ValueError as error:
            if not str(error).startswith("Input budget cannot fit"):
                raise
            status = "INPUT_DOES_NOT_FIT"
        else:
            if rendered.input_tokens > config.max_input_tokens:
                raise ValueError("Input budget overflow in rendered evidence")
            status = "OK"
            input_tokens = rendered.input_tokens
            kept_sentences = rendered.sentence_ids
            kept_facts = rendered.fact_ids
    return {
        "actual_method": bundle["method"],
        "tokenizer": counter.name,
        "budget": config.max_input_tokens,
        "selected_ids": sentences,
        "sentence_tokens": bundle["tokens_used"],
        "bundle_fact_ids": list(facts),
        "bundle_cell_ids": cells(list(facts)),
        "input_status": status,
        "input_tokens": input_tokens,
        "input_sentence_ids": kept_sentences,
        "input_fact_ids": kept_facts,
        "input_cell_ids": cells(kept_facts),
        "omitted_sentence_ids": [sid for sid in sentences if sid not in kept_sentences],
        "omitted_fact_ids": [fid for fid in facts if fid not in kept_facts],
    }


def audited_bundles(
    document: JsonObject,
    m3a: ExtractorInference,
    m3b: ExtractorInference,
    counter: BartphoCounter,
    *,
    token_budget: int = 1024,
    top_k: int = 5,
    batch_size: int = 4,
    neighbors: int = 8,
    fact_policy: FactPolicy = "raw",
    m3b_section_bonus: float | None = None,
) -> Iterator[tuple[str, JsonObject, JsonObject]]:
    if m3a.model.use_structural_features or not m3b.model.use_structural_features:
        raise ValueError("Expected an M3a (plain) checkpoint and an M3b (structural) checkpoint")
    config = GeneratorConfig(max_input_tokens=token_budget, model_name_or_path=counter.name)
    actual: str
    for method in ("lead-k", "textrank", "M3a", "M3b"):
        if method in ("M3a", "M3b"):
            model = m3a if method == "M3a" else m3b
            actual, scores = method, salience_scores(model.logits(document, batch_size))
            bonus = (
                m3b_section_bonus
                if method == "M3b" and m3b_section_bonus is not None
                else float(getattr(model, "config", {}).get("selection_section_bonus", 0.0))
            )
        else:
            actual, scores = score_baseline(method, document["sentences"], neighbors)
            bonus = 0.0
        bundle = extract_ranked(
            document,
            scores,
            method=actual,
            top_k=top_k,
            token_budget=token_budget,
            counter=counter,
            section_bonus=bonus,
            fact_policy=fact_policy,
        )
        yield method, bundle, audit_bundle(document, bundle, counter, config)


def budget_report(
    document: JsonObject,
    m3a: ExtractorInference,
    m3b: ExtractorInference,
    counter: BartphoCounter,
    *,
    token_budget: int = 1024,
    top_k: int = 5,
    batch_size: int = 4,
    neighbors: int = 8,
    fact_policy: FactPolicy = "raw",
    m3b_section_bonus: float | None = None,
) -> list[JsonObject]:
    return [
        {"document_id": document["document_id"], "method": method, **audit}
        for method, _, audit in audited_bundles(
            document,
            m3a,
            m3b,
            counter,
            token_budget=token_budget,
            top_k=top_k,
            batch_size=batch_size,
            neighbors=neighbors,
            fact_policy=fact_policy,
            m3b_section_bonus=m3b_section_bonus,
        )
    ]


def write_report(stream: TextIO, rows: list[JsonObject]) -> None:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                for k, v in row.items()
            }
        )
