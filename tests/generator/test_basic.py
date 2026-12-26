"""TV3 contracts, real token budgets and integration with existing producers/consumers."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.contracts import REQUIRED_SUMMARY_SECTIONS, SummaryDraftV1Contract
from scripts.annotation.export_model_datasets import export_model_datasets
from src.models.extractor.evidence import build_evidence_bundle
from src.models.generator import BartphoGenerator, GenerationError, GeneratorConfig
from src.models.generator.__main__ import main
from src.models.generator.dataset import prepare_dataset
from src.models.generator.formatting import parse_summary, serialize_summary
from src.models.generator.inputs import render_evidence
from src.pipeline.runner import (
    PipelineConfig,
    build_golden_demo_document,
    default_mock_generator,
    run_pipeline,
)


class CountingTokenizer:
    """A test tokenizer that counts punctuation and two special tokens as well as words."""

    def encode(self, text, *, add_special_tokens=True):
        return list(range(len(re.findall(r"\w+|[^\w\s]", text)) + 2 * add_special_tokens))


@pytest.fixture
def bundle():
    document = build_golden_demo_document()
    return build_evidence_bundle(
        document,
        [{**sentence, "salience_score": 1.0} for sentence in document["sentences"]],
        method="lead-k",
        tokens_used=50,
        include_page_table_facts=True,
    )


def test_target_roundtrip_matches_tv4_contract(bundle):
    original = default_mock_generator(bundle)
    restored = parse_summary(serialize_summary(original))
    assert restored == original
    SummaryDraftV1Contract.model_validate(restored)
    assert parse_summary(json.dumps(original, ensure_ascii=False)) == original


@pytest.mark.parametrize(
    "text",
    [
        "Một bản tóm tắt tự do không đúng định dạng.",
        "[business_results] Ngắn.",
        "[main_drivers] A [business_results] B [financial_position_and_cash_flow] C "
        "[risks_and_watch_items] D",
        "[business_results] A [business_results] B [financial_position_and_cash_flow] C "
        "[main_drivers] D [risks_and_watch_items] E",
    ],
)
def test_invalid_output_is_rejected_without_padding(text):
    with pytest.raises(ValueError):
        parse_summary(text)


def test_budget_preserves_complete_sentences_and_decimal_table_facts(bundle):
    tokenizer = CountingTokenizer()
    config = GeneratorConfig()
    rendered = render_evidence(bundle, tokenizer, config)
    assert rendered.input_tokens == len(tokenizer.encode(rendered.source_text))
    assert rendered.input_tokens <= config.max_input_tokens
    assert rendered.sentence_ids == [s["sentence_id"] for s in bundle["sentences"]]
    assert "1000" in rendered.source_text
    assert "tr.1" in rendered.source_text
    assert rendered.fact_ids

    # One very long sentence is omitted atomically; later shorter sentences still fit.
    bundle["sentences"][1]["text"] = "Bằng chứng dài " * 2000
    truncated = render_evidence(bundle, tokenizer, config)
    assert "p1-s2" in truncated.omitted_sentence_ids
    assert "Bằng chứng dài" not in truncated.source_text
    assert "p1-s3" in truncated.sentence_ids
    assert truncated.input_tokens <= config.max_input_tokens


def test_budget_counts_prefix_special_tokens_and_retry_feedback(bundle):
    with pytest.raises(ValueError, match="budget"):
        render_evidence(bundle, CountingTokenizer(), GeneratorConfig(max_input_tokens=2))
    feedback = [{"claim_text": "Số liệu sai", "status": "conflict", "reason": "Không khớp"}]
    rendered = render_evidence(bundle, CountingTokenizer(), GeneratorConfig(), feedback)
    assert "[verifier_feedback]" in rendered.source_text
    assert "Không khớp" in rendered.source_text
    assert rendered.input_tokens == len(CountingTokenizer().encode(rendered.source_text))


def test_tv1_normalized_values_are_not_scaled_again():
    document = json.loads(Path("tests/tv1/fixtures/document_record_v1.json").read_text("utf-8"))
    bundle = build_evidence_bundle(
        document,
        [{**s, "salience_score": 1.0} for s in document["sentences"]],
        method="gold",
        tokens_used=40,
        include_page_table_facts=True,
    )
    rendered = render_evidence(bundle, CountingTokenizer(), GeneratorConfig())
    assert "1234560000.00 VND" in rendered.source_text


def test_unknown_fact_is_omitted_but_float_and_wrong_document_are_rejected(bundle):
    bundle["facts"][0]["metric"] = None
    rendered = render_evidence(bundle, CountingTokenizer(), GeneratorConfig())
    assert bundle["facts"][0]["fact_id"] in rendered.omitted_fact_ids
    bundle["facts"][0]["metric"] = "revenue"
    bundle["facts"][0]["value"] = 1000.0
    with pytest.raises(ValueError, match="Float"):
        render_evidence(bundle, CountingTokenizer(), GeneratorConfig())
    bundle["facts"][0]["value"] = "1000"
    bundle["sentences"][0]["document_id"] = "another-document"
    with pytest.raises(ValueError, match="belong"):
        render_evidence(bundle, CountingTokenizer(), GeneratorConfig())


def test_no_evidence_does_not_load_or_download_model(bundle, monkeypatch):
    bundle["status"] = "NO_EVIDENCE"

    def fail_load(*args):
        pytest.fail("Backend must not load for NO_EVIDENCE")

    monkeypatch.setattr("src.models.generator.infer.load_tokenizer", fail_load)
    with pytest.raises(GenerationError, match="NO_EVIDENCE"):
        BartphoGenerator()(bundle)


def test_prepare_consumes_real_exporter_format(tmp_path, bundle):
    document = build_golden_demo_document()
    root = tmp_path / "corpus"
    processed = root / "processed/train/demo.json"
    processed.parent.mkdir(parents=True)
    processed.write_text(json.dumps(document), "utf-8")
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    annotation = {
        "schema_version": "1",
        "sample_key": "demo",
        "split": "train",
        "document_id": document["document_id"],
        "company_id": document["company_id"],
        "period": "2025-FY",
        "report_type": document["report_type"],
        "annotation_status": "reviewed",
        "gold_extractive_ids": ["p1-s1", "p1-t1-r1-c1"],
        "facts": document["facts"],
        "gold_summary": default_mock_generator(bundle),
    }
    (annotations / "demo.json").write_text(json.dumps(annotation), "utf-8")
    output = root / "exports"
    export_model_datasets(
        root=root, annotations_dir=annotations, output_dir=output, verify_tv2_loader=False
    )
    for mode in ("gold", "baseline"):
        rows = prepare_dataset(
            output / "tv3_generator_train.jsonl",
            CountingTokenizer(),
            GeneratorConfig(),
            evidence=mode,
        )
        assert len(rows) == 1
        assert rows[0]["evidence_mode"] == mode
        assert rows[0]["document_id"] == document["document_id"]
        SummaryDraftV1Contract.model_validate(parse_summary(rows[0]["target_text"]))


@pytest.mark.parametrize("field,value", [("split", "test"), ("annotation_status", "unlabeled")])
def test_prepare_blocks_test_and_unreviewed_labels(tmp_path, bundle, field, value):
    sample = {
        "schema_version": "1",
        "split": "train",
        "annotation_status": "reviewed",
        field: value,
    }
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps(sample) + "\n", "utf-8")
    with pytest.raises(ValueError, match=r"samples.jsonl:1:"):
        prepare_dataset(path, CountingTokenizer(), GeneratorConfig())


def test_target_is_not_silently_truncated(tmp_path, bundle):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "split": "train",
                "annotation_status": "reviewed",
                "document_id": bundle["document_id"],
                "gold_evidence_bundle": bundle,
                "gold_summary": default_mock_generator(bundle),
            }
        ),
        "utf-8",
    )
    with pytest.raises(ValueError, match="will not be truncated"):
        prepare_dataset(path, CountingTokenizer(), GeneratorConfig(max_new_tokens=10))


def test_cli_reports_configuration_failure_without_changing_input(tmp_path):
    source = tmp_path / "bundle.json"
    source.write_text("{}", "utf-8")
    output = tmp_path / "draft.json"
    assert (
        main(
            [
                "infer",
                "--input",
                str(source),
                "--output",
                str(output),
                "--config",
                str(tmp_path / "missing.json"),
            ]
        )
        == 1
    )
    assert source.read_text("utf-8") == "{}"
    assert not output.exists()
    assert json.loads((tmp_path / "draft.json.error.json").read_text("utf-8"))["status"] == "ERROR"


def test_default_pipeline_does_not_import_heavy_generator_dependencies():
    code = (
        "import sys; from src.pipeline.runner import build_golden_demo_document, run_pipeline; "
        "run_pipeline(build_golden_demo_document()); "
        "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


class ScriptedTokenizer(CountingTokenizer):
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def __call__(self, text, **kwargs):
        import torch

        return {"input_ids": torch.tensor([self.encode(text)])}

    def decode(self, *args, **kwargs):
        return next(self.outputs)


class ScriptedModel:
    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=1024)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        import torch

        assert not torch.is_grad_enabled()
        assert kwargs["do_sample"] is False
        return torch.tensor([[1, 2]])


def test_bartpho_adapter_retries_through_real_tv4_and_audits_config(bundle):
    pytest.importorskip("torch")
    valid = default_mock_generator(bundle)
    invalid = copy.deepcopy(valid)
    invalid["business_results"] = invalid["business_results"].replace("1000", "9999")
    generator = BartphoGenerator(
        GeneratorConfig(),
        tokenizer=ScriptedTokenizer([serialize_summary(invalid), serialize_summary(valid)]),
        model=ScriptedModel(),
    )
    result = run_pipeline(
        build_golden_demo_document(),
        config=PipelineConfig(reference_period="2025-FY"),
        generator=generator,
    )
    assert result.overall_status == "VERIFIED"
    assert result.retries_used == 1
    assert "generator:bartpho:" in result.audit["model_version"]
    assert "[verifier_feedback]" in result.audit["generator"]["input"]["source_text"]


def test_invalid_generated_text_is_preserved_for_diagnostics(bundle):
    pytest.importorskip("torch")
    generator = BartphoGenerator(
        tokenizer=ScriptedTokenizer(["Thiếu cấu trúc bốn mục."]), model=ScriptedModel()
    )
    with pytest.raises(GenerationError) as error:
        generator(bundle)
    assert error.value.to_dict()["raw_text"] == "Thiếu cấu trúc bốn mục."


def test_tiny_local_mbart_checkpoint_runs_real_generate_and_stays_offline(tmp_path, bundle):
    from src.pipeline.__main__ import main as pipeline_main

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    torch.manual_seed(42)
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}, unk_token="<unk>"
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    model = transformers.MBartForConditionalGeneration(
        transformers.MBartConfig(
            vocab_size=4,
            d_model=8,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=1,
            decoder_attention_heads=1,
            encoder_ffn_dim=16,
            decoder_ffn_dim=16,
            max_position_embeddings=1024,
            decoder_start_token_id=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    checkpoint = tmp_path / "tiny-mbart"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    config = GeneratorConfig(
        model_name_or_path=str(checkpoint), local_files_only=True, max_new_tokens=4
    )
    generator = BartphoGenerator(config)
    with pytest.raises(GenerationError) as error:
        generator(bundle)
    # Random weights exercise the actual HF loader/generate, not summarization quality.
    assert "raw_text" in error.value.details
    assert error.value.details["input"]["input_tokens"] <= 1024

    # Exercise CLI backend selection and failure output with the same real local checkpoint.
    config_path = tmp_path / "generator.json"
    config_path.write_text(config.model_dump_json(), "utf-8")
    output_dir = tmp_path / "pipeline"
    assert (
        pipeline_main(
            [
                "--demo",
                "--generator",
                "bartpho",
                "--generator-config",
                str(config_path),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 1
    )
    diagnostic = json.loads((output_dir / "generation_error.json").read_text("utf-8"))
    assert diagnostic["stage"] == "generator"
    assert "raw_text" in diagnostic
    assert not (output_dir / "verified_summary.json").exists()


def test_all_contract_sections_are_present_in_task_prefix():
    assert all(f"[{key}]" in GeneratorConfig().task_prefix for key in REQUIRED_SUMMARY_SECTIONS)


def test_renderer_never_overflows_1024_when_section_headers_push_first_sentence_over_budget(
    bundle,
):
    class WhitespaceMockTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    tok = WhitespaceMockTokenizer()
    cfg = GeneratorConfig(max_input_tokens=1024)
    # Compute exact header + sentence marker overhead so [header, first_line] == 1024 tokens,
    # while adding "[Số liệu tài chính]" and "[Ngữ cảnh nguồn]" would have produced >= 1025.
    probe_bundle = copy.deepcopy(bundle)
    probe_bundle["sentences"] = [probe_bundle["sentences"][0]]
    probe_bundle["sentences"][0]["text"] = "x"
    probe_bundle["facts"] = []
    base_tokens = render_evidence(probe_bundle, tok, cfg).input_tokens
    section_header_tokens = len("[Số liệu tài chính]\n[Ngữ cảnh nguồn]".split())
    # Fill p1-s1 so header + sentence (without section headers) hits 1024, i.e. overflows with headers
    pad_words = 1024 - (base_tokens - section_header_tokens) + 1
    over_bundle = copy.deepcopy(bundle)
    over_bundle["sentences"] = [over_bundle["sentences"][0]]
    over_bundle["sentences"][0]["text"] = " ".join(["từ"] * pad_words)
    with pytest.raises(ValueError, match="Input budget cannot fit"):
        render_evidence(over_bundle, tok, cfg)

    # If a second shorter sentence exists, renderer skips the overflowing first sentence and stays <= 1024
    fallback_bundle = copy.deepcopy(bundle)
    fallback_bundle["sentences"][0]["text"] = " ".join(["từ"] * pad_words)
    rendered = render_evidence(fallback_bundle, tok, cfg)
    assert rendered.input_tokens <= 1024
    assert "p1-s1" in rendered.omitted_sentence_ids
    assert "p1-s2" in rendered.sentence_ids
