from pathlib import Path

from src.models.extractor.bartpho import BartphoCounter
from src.models.extractor.budget_report import audit_bundle
from src.models.extractor.evidence import extract_ranked
from src.models.extractor.records import load_document
from src.models.extractor.selection import select_sentences
from src.models.generator.config import GeneratorConfig


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens=True):
        return [0, *map(ord, text), 1]


def test_exact_selection_and_renderer_boundaries_keep_traceable_cell_ids():
    document = load_document(Path("tests/tv1/fixtures/document_record_v1.json"))
    document["facts"] = document["facts"][:1]
    counter = BartphoCounter("fixture", CharacterTokenizer())
    sentence = document["sentences"][1]
    cost = counter(sentence["text"])

    def extract(limit):
        return extract_ranked(
            document,
            {sentence["sentence_id"]: 1.0},
            method="lead-k",
            top_k=1,
            token_budget=limit,
            counter=counter,
        )

    assert extract(cost - 1)["status"] == "NO_EVIDENCE"
    bundle = extract(cost)
    assert bundle["tokens_used"] == cost
    config = GeneratorConfig(max_input_tokens=1024)
    full = audit_bundle(document, bundle, counter, config)
    assert full["input_cell_ids"] == ["p1-t1-r1-c1"]
    for delta in (0, -1):
        limit = full["input_tokens"] + delta
        row = audit_bundle(document, bundle, counter, GeneratorConfig(max_input_tokens=limit))
        assert row["input_tokens"] <= limit
        assert row["input_sentence_ids"] == [sentence["sentence_id"]]
        assert row["input_cell_ids"] == ([] if delta else full["bundle_cell_ids"])
        assert row["omitted_fact_ids"] == (full["bundle_fact_ids"] if delta else [])


def test_select_sentences_stops_immediately_when_exact_budget_is_filled():
    sentences = [
        {"sentence_id": f"s{i}", "source_order": i, "page": 1, "text": "mot hai ba"}
        for i in range(10)
    ]
    scores = {f"s{i}": 10.0 - i for i in range(10)}
    calls = 0

    def count(text: str) -> int:
        nonlocal calls
        calls += 1
        return len(text.split())

    selected, used = select_sentences(
        sentences, scores, top_k=10, token_budget=3, count_tokens=count
    )
    assert len(selected) == 1 and used == 3 and calls == 1


def test_extract_ranked_explicit_include_page_table_facts_overrides_counter_default():
    document = load_document(Path("tests/tv1/fixtures/document_record_v1.json"))
    document["facts"] = document["facts"][:1]
    sentence = document["sentences"][1]
    counter = BartphoCounter("fixture", CharacterTokenizer())
    scores = {sentence["sentence_id"]: 1.0}

    with_facts_ws = extract_ranked(
        document,
        scores,
        method="lead-k",
        top_k=1,
        token_budget=100,
        counter=None,
        include_page_table_facts=True,
    )
    without_facts_bartpho = extract_ranked(
        document,
        scores,
        method="lead-k",
        top_k=1,
        token_budget=1024,
        counter=counter,
        include_page_table_facts=False,
    )
    assert len(with_facts_ws["facts"]) == 1
    assert without_facts_bartpho["facts"] == []


def test_select_sentences_section_bonus_promotes_uncovered_core_section():
    sentences = [
        {"sentence_id": "s0", "source_order": 0, "page": 1, "section": "KQKD", "text": "a b"},
        {"sentence_id": "s1", "source_order": 1, "page": 1, "section": "KQKD", "text": "c d"},
        {"sentence_id": "s2", "source_order": 2, "page": 2, "section": "LCTT", "text": "e f"},
    ]
    scores = {"s0": 0.90, "s1": 0.85, "s2": 0.80}
    plain, _ = select_sentences(sentences, scores, top_k=2, token_budget=20, section_bonus=0.0)
    balanced, _ = select_sentences(sentences, scores, top_k=2, token_budget=20, section_bonus=0.1)
    assert [s["sentence_id"] for s in plain] == ["s0", "s1"]
    assert [s["sentence_id"] for s in balanced] == ["s0", "s2"]
