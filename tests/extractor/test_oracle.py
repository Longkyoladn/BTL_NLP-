import json
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.contracts import REQUIRED_SUMMARY_SECTIONS
from src.evaluation.metrics import _rouge_l_f1
from src.models.extractor.__main__ import main
from src.models.extractor.oracle import _rouge_l, greedy_oracle
from src.models.extractor.records import JsonObject, load_document

FIXTURES = Path(__file__).parent / "fixtures"
RECORD = FIXTURES / "document_record_v1.json"
ANNOTATION = FIXTURES / "oracle_annotation.synthetic.json"


def run_oracle(document, text, facts, budget):
    reference = dict.fromkeys(REQUIRED_SUMMARY_SECTIONS, "")
    reference["business_results"] = text
    return greedy_oracle(
        document, reference, facts, token_budget=budget, count_tokens=lambda s: 2 + len(s.split())
    )


def sample(*texts: str) -> JsonObject:
    return {
        "schema_version": "1",
        "document_id": "synthetic",
        "pages": [{"page": 1, "text": ""}, {"page": 2, "text": ""}],
        "sentences": [
            {"sentence_id": f"s{i}", "source_order": i, "page": min(i + 1, 2), "text": text}
            for i, text in enumerate(texts)
        ],
        "tables": [{"page": i, "cells": [{"cell_id": f"c{i}"}]} for i in (1, 2)],
    }


def test_cell_fact_changes_winner_and_preserves_reference():
    record = sample("khác", "doanh thu giảm")
    fact = {"fact_id": "f", "evidence_ids": ["c1"]}
    assert run_oracle(record, "doanh thu", [], 5)["gold_extractive_ids"] == ["s1"]
    result = run_oracle(record, "doanh thu", [fact], 5)
    assert result["gold_extractive_ids"] == ["s0"]
    assert result["fact_coverage"] == 1
    assert result["covered_fact_evidence"] == {"f": ["c1"]}


def test_all_cited_cells_and_sentences_required_in_source_order():
    record = sample("lãi", "thu thuần")
    record["sentences"].reverse()
    refs = ["c1", "s1", "c2"]
    facts = [{"fact_id": "f", "evidence_ids": refs}]
    partial = run_oracle(record, "lãi thu thuần", facts, 4)
    assert partial["gold_extractive_ids"] == ["s1"]
    assert partial["fact_coverage"] == 0
    complete = run_oracle(record, "lãi thu thuần", facts, 5)
    assert complete["gold_extractive_ids"] == ["s0", "s1"]
    assert complete["tokens_used"] == 5
    assert complete["rouge_l_f1"] == 1
    assert complete["covered_fact_evidence"] == {"f": refs}


def test_skip_oversize_candidate_break_ties_by_source_order_and_stop_at_no_gain():
    record = sample("a b c", "a", "a", " ")
    record["sentences"].reverse()
    result = run_oracle(record, "a b c", [], 4)
    assert result["gold_extractive_ids"] == ["s1"]
    assert result["tokens_used"] == 3
    assert result["total_facts"] == 0


@pytest.mark.parametrize(("text", "budget"), [("a", 0), ("a", 2), ("unrelated", 1024)])
def test_no_evidence(text, budget):
    result = run_oracle(sample("a"), text, [], budget)
    assert result["status"] == "NO_EVIDENCE"
    assert result["gold_extractive_ids"] == []
    assert result["tokens_used"] == result["fact_coverage"] == 0


@pytest.mark.parametrize(
    "facts",
    [
        [{"fact_id": "x", "evidence_ids": []}],
        [{"fact_id": "x", "evidence_ids": ["p1-t1-missing"], "page": 1}],
        [{"fact_id": "x", "evidence_ids": ["s0"], "document_id": "other"}],
        [{"fact_id": "x", "evidence_ids": ["s0"]}] * 2,
    ],
)
def test_invalid_fact_evidence_fails(facts):
    with pytest.raises(ValueError):
        run_oracle(sample("a"), "a", facts, 4)


def test_lcs_matches_project_rouge_including_repetition_and_reordering():
    reference = ["a", "b", "a", "b"]
    for size in range(6):
        for words in product(("a", "b", "z"), repeat=size):
            assert _rouge_l(list(words), {"a": 5, "b": 10}, 4) == pytest.approx(
                _rouge_l_f1(list(words), reference)
            )


def test_cli_labels_tv1_fixture_and_counts_special_tokens(monkeypatch, capsys):
    class Tokenizer:
        @staticmethod
        def from_pretrained(name):
            assert name == "vinai/bartpho-syllable"
            return Tokenizer()

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens
            return [0, *text.split(), 1]

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer))
    monkeypatch.setattr(sys, "argv", ["extractor", "oracle", str(RECORD), str(ANNOTATION)])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["document_id"] == load_document(RECORD)["document_id"]
    assert result["gold_extractive_ids"] == ["p1-s2"]
    assert result["covered_fact_evidence"] == {"synthetic-revenue-2024": ["p1-t1-r1-c1"]}
    assert result["total_facts"] == 1
    assert result["tokens_used"] == 6
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--token-budget", "2"])
    assert main() == 3
    assert json.loads(capsys.readouterr().out)["status"] == "NO_EVIDENCE"
