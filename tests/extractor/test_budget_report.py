from pathlib import Path

import pytest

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


def test_render_budget_aware_preserves_late_lctt_and_fits_verifier_feedback():
    from src.models.generator.inputs import render_evidence

    document = load_document(Path("tests/tv1/fixtures/document_record_v1.json"))
    document["sentences"] = [
        {
            "document_id": document["document_id"],
            "sentence_id": "p1-s1",
            "page": 1,
            "section": "CĐKT",
            "source_order": 0,
            "text": "Tổng tài sản cuối kỳ ổn định theo bảng cân đối kế toán hợp nhất.",
        },
        {
            "document_id": document["document_id"],
            "sentence_id": "p1-s2",
            "page": 1,
            "section": "CĐKT",
            "source_order": 1,
            "text": "Các khoản mục tài sản dài hạn khác.",
        },
        {
            "document_id": document["document_id"],
            "sentence_id": "p2-s1",
            "page": 2,
            "section": "LCTT",
            "source_order": 2,
            "text": "Lưu chuyển tiền thuần từ hoạt động kinh doanh đạt 450 tỷ đồng.",
        },
    ]
    scores = {"p1-s1": 0.90, "p1-s2": 0.55, "p2-s1": 0.98}
    counter = BartphoCounter("fixture", CharacterTokenizer())

    # Compute exact rendered size of keeping the two high-salience sentences (p1-s1 + p2-s1).
    two_best = extract_ranked(
        document,
        {"p1-s1": 0.90, "p2-s1": 0.98},
        method="bilstm",
        top_k=2,
        token_budget=1024,
        counter=counter,
        min_salience=0.1,
    )
    tight_budget = render_evidence(
        two_best, counter.tokenizer, GeneratorConfig(max_input_tokens=1024)
    ).input_tokens

    # Legacy selection ignores prefix overhead, picks all 3, and render_evidence truncates late LCTT p2-s1!
    legacy = extract_ranked(
        document,
        scores,
        method="bilstm",
        top_k=3,
        token_budget=tight_budget,
        counter=counter,
    )
    legacy_rendered = render_evidence(
        legacy, counter.tokenizer, GeneratorConfig(max_input_tokens=tight_budget)
    )
    assert "p2-s1" in legacy_rendered.omitted_sentence_ids

    # Render-budget-aware selection drops low-salience p1-s2, preserves top LCTT p2-s1 in source_order, 0 drops.
    aware = extract_ranked(
        document,
        scores,
        method="bilstm",
        top_k=3,
        token_budget=tight_budget,
        counter=counter,
        render_budget_aware=True,
    )
    assert [s["sentence_id"] for s in aware["sentences"]] == ["p1-s1", "p2-s1"]
    aware_rendered = render_evidence(
        aware, counter.tokenizer, GeneratorConfig(max_input_tokens=tight_budget)
    )
    assert aware_rendered.omitted_sentence_ids == []
    assert aware_rendered.input_tokens == aware["tokens_used"] <= tight_budget

    # With retry verifier_feedback, budget shrinks automatically without overflowing tight_budget.
    feedback = [{"claim_text": "Sai lệch số liệu dòng tiền", "status": "unsupported"}]
    retry_bundle = extract_ranked(
        document,
        scores,
        method="bilstm",
        top_k=3,
        token_budget=tight_budget,
        counter=counter,
        render_budget_aware=True,
        verifier_feedback=feedback,
    )
    assert [s["sentence_id"] for s in retry_bundle["sentences"]] == ["p2-s1"]
    retry_rendered = render_evidence(
        retry_bundle,
        counter.tokenizer,
        GeneratorConfig(max_input_tokens=tight_budget),
        feedback,
    )
    assert retry_rendered.omitted_sentence_ids == []
    assert retry_rendered.input_tokens <= tight_budget


@pytest.mark.parametrize("probe_case", ["multiline", "after_three"])
def test_render_budget_aware_keeps_a_complete_fitting_sentence(probe_case):
    from src.models.generator.inputs import render_evidence

    document = load_document(Path("tests/tv1/fixtures/document_record_v1.json"))
    document["facts"] = []
    target_text = "Dòng đầu\nDòng cuối" if probe_case == "multiline" else "Câu hợp lệ"
    fitting_sentence = {
        "sentence_id": "p1-s1",
        "page": 1,
        "source_order": 3,
        "text": target_text,
    }
    document["sentences"] = [fitting_sentence]
    counter = BartphoCounter("fixture", CharacterTokenizer())
    baseline = extract_ranked(
        document,
        {"p1-s1": 0.5},
        method="bilstm",
        top_k=1,
        token_budget=1024,
        counter=counter,
    )
    cap = render_evidence(
        baseline, counter.tokenizer, GeneratorConfig(max_input_tokens=1024)
    ).input_tokens

    scores = {"p1-s1": 0.5}
    if probe_case == "after_three":
        for i in range(3):
            # The renderer counts provenance labels as well as sentence text.
            sentence_id = f"p1-s{i}-" + "x" * cap
            document["sentences"].insert(
                i, {"sentence_id": sentence_id, "page": 1, "source_order": i, "text": "a"}
            )
            scores[sentence_id] = 1.0

    bundle = extract_ranked(
        document,
        scores,
        method="bilstm",
        top_k=1,
        token_budget=cap,
        counter=counter,
        render_budget_aware=True,
    )
    assert bundle["status"] == "OK"
    assert [s["sentence_id"] for s in bundle["sentences"]] == ["p1-s1"]
    assert bundle["sentences"][0]["text"] == target_text
    assert bundle["tokens_used"] == cap


def test_cost_alpha_and_source_role_bonus_preserve_source_order_without_gold_labels():
    sentences = [
        {
            "sentence_id": "s_tiny_header",
            "source_order": 0,
            "page": 1,
            "section": "KQKD",
            "text": "BÁO CÁO",
        },
        {
            "sentence_id": "s_long_dump",
            "source_order": 1,
            "page": 1,
            "section": "KQKD",
            "text": " ".join(["chi tiết khoản mục doanh thu"] * 12),
        },
        {
            "sentence_id": "s_compact_biz",
            "source_order": 2,
            "page": 1,
            "section": "KQKD",
            "text": "Doanh thu thuần năm nay tăng trưởng tích cực 18%.",
        },
        {
            "sentence_id": "s_driver",
            "source_order": 3,
            "page": 4,
            "section": "Thuyết minh",
            "text": "Lợi nhuận tăng chủ yếu do tiết giảm chi phí nguyên vật liệu.",
        },
        {
            "sentence_id": "s_other_note",
            "source_order": 4,
            "page": 5,
            "section": "Thuyết minh",
            "text": "Chính sách kế toán áp dụng nhất quán trong năm tài chính.",
        },
    ]
    scores = {
        "s_tiny_header": 0.25,
        "s_long_dump": 0.84,
        "s_compact_biz": 0.80,
        "s_driver": 0.72,
        "s_other_note": 0.76,
    }
    picked, _ = select_sentences(
        sentences,
        scores,
        top_k=2,
        token_budget=80,
        cost_alpha=0.25,
        role_bonus=0.10,
    )
    # s_compact_biz beats s_long_dump on cost density while 0.5*median floor blocks s_tiny_header;
    # role_bonus promotes s_driver (uncovered main_drivers role) over s_other_note; output stays in source_order.
    assert [s["sentence_id"] for s in picked] == ["s_compact_biz", "s_driver"]
