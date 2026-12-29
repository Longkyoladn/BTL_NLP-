"""Offline mBART optimization/resume and fail-closed TV3 data gates."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from src.evaluation.adjudicator import freeze_test_manifest
from src.models.extractor.evidence import build_evidence_bundle
from src.models.generator.config import GeneratorConfig
from src.models.generator.train import (
    TrainConfig,
    collate,
    load_checkpoint,
    train_loop,
    verify_export,
)
from src.models.generator.training_data import audit_manifest, experiment_input, sha256
from src.pipeline.runner import build_golden_demo_document, default_mock_generator


@pytest.fixture
def tiny_backend():
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    tok = pytest.importorskip("tokenizers")
    torch.set_num_threads(1)
    backend = tok.Tokenizer(
        tok.models.WordLevel(
            {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5}, unk_token="<unk>"
        )
    )
    backend.pre_tokenizer = tok.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    config = hf.MBartConfig(
        vocab_size=6,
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
        dropout=0.1,
    )
    torch.manual_seed(19)
    return tokenizer, hf.MBartForConditionalGeneration(config)


def test_real_optimization_resume_and_greedy_output_are_identical(tmp_path, tiny_backend):
    import torch

    tokenizer, initial = tiny_backend
    rows = [
        {"input_ids": [1, 4, 2], "labels": [4, 5, 2]},
        {"input_ids": [1, 5, 4, 2], "labels": [5, 2]},
        {"input_ids": [1, 5, 2], "labels": [4, 2]},
    ]
    config = TrainConfig(
        generator=GeneratorConfig(device="cpu", num_beams=4),
        precision="fp32",
        epochs=2,
        gradient_accumulation_steps=2,
        learning_rate=0.01,
        scheduler="linear",
        warmup_ratio=0.5,
        early_stopping_patience=2,
        save_every_steps=1,
        gradient_checkpointing=True,
    )
    full, interrupted = copy.deepcopy(initial), copy.deepcopy(initial)
    full_result = train_loop(
        full,
        tokenizer,
        rows,
        rows[:1],
        config,
        tmp_path / "full",
        experiment="M3",
        data_fingerprint="synthetic",
    )
    train_loop(
        interrupted,
        tokenizer,
        rows,
        rows[:1],
        config,
        tmp_path / "resume",
        experiment="M3",
        data_fingerprint="synthetic",
        stop_after_steps=1,
    )
    resumed = copy.deepcopy(initial)
    resumed_result = train_loop(
        resumed,
        tokenizer,
        rows,
        rows[:1],
        config,
        tmp_path / "resume",
        experiment="M3",
        data_fingerprint="synthetic",
        resume=tmp_path / "resume/last.pt",
    )
    assert full_result["history"] == resumed_result["history"]
    assert full_result["global_step"] == 4  # Includes the final partial accumulation group.
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    assert any(not torch.equal(v, full.state_dict()[k]) for k, v in initial.state_dict().items())
    assert all(torch.isfinite(torch.tensor(row["val_loss"])) for row in full_result["history"])
    inputs = collate(rows[:1], tokenizer.pad_token_id, "cpu")
    assert collate(rows[:2], tokenizer.pad_token_id, "cpu")["labels"][1, -1] == -100
    with torch.inference_mode():
        kwargs = {k: v for k, v in inputs.items() if k != "labels"}
        assert torch.equal(
            full.generate(**kwargs, max_new_tokens=4, do_sample=False),
            resumed.generate(**kwargs, max_new_tokens=4, do_sample=False),
        )
    restored = type(initial).from_pretrained(tmp_path / "resume/best_model", local_files_only=True)
    restored.eval()
    verify_export(tmp_path / "resume/best_model")
    exported_config = GeneratorConfig.from_json(
        tmp_path / "resume/best_model/tv3_generation_config.json"
    )
    assert exported_config.model_name_or_path == str((tmp_path / "resume/best_model").resolve())
    assert exported_config.local_files_only
    with torch.inference_mode():
        assert torch.equal(
            full.generate(**kwargs, max_new_tokens=4, do_sample=False),
            restored.generate(**kwargs, max_new_tokens=4, do_sample=False),
        )
    with pytest.raises(ValueError, match="fingerprint"):
        train_loop(
            copy.deepcopy(initial),
            tokenizer,
            rows,
            rows[:1],
            config,
            tmp_path / "resume",
            experiment="M3",
            data_fingerprint="changed",
            resume=tmp_path / "resume/last.pt",
        )
    checkpoint = tmp_path / "resume/last.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(checkpoint)


@pytest.fixture
def tiny_manifest(tmp_path):
    manifest = {
        "schema_version": "1",
        "dataset_version": "synthetic-test-only",
        "eligibility_approved": True,
        "synthetic": True,
        "splits": {},
        "frozen_test_manifest": "frozen.json",
    }
    rows = {}
    for index, split in enumerate(("train", "validation", "test")):
        doc = build_golden_demo_document()
        document_id = "sha256:" + hashlib.sha256(split.encode()).hexdigest()
        doc["document_id"], doc["company_id"] = document_id, f"SYNTH_{split}"
        for value in [*doc["sentences"], *doc["pages"], *doc["tables"], *doc["facts"]]:
            value["document_id"] = document_id
        bundle = build_evidence_bundle(
            doc,
            [{**s, "salience_score": 1.0} for s in doc["sentences"]],
            method="gold",
            tokens_used=50,
            include_page_table_facts=True,
        )
        summary = default_mock_generator(bundle)
        summary["business_results"] += f" Doanh nghiệp giả lập {split}."
        bundles = {
            m: {**bundle, "method": method}
            for m, method in {
                "M1": "lead-k",
                "M2": "textrank",
                "M3": "bilstm-structural",
                "M5": "gold",
            }.items()
        }
        rows[split] = {
            "schema_version": "1",
            "sample_key": split,
            "split": split,
            "document_id": document_id,
            "company_id": doc["company_id"],
            "document": doc,
            "annotation_status": "frozen_test" if split == "test" else "reviewed",
            "annotator_ids": ["human-a", "human-b"],
            "adjudicator_id": "TV4",
            "gold_extractive_ids": ["p1-s1", "p1-t1-r1-c1", "p1-t1-r2-c1"],
            "facts": doc["facts"],
            "gold_summary": summary,
            "evidence_bundles": bundles,
        }
    path = tmp_path / "manifest.json"

    def write():
        for split, row in rows.items():
            source = tmp_path / f"{split}.jsonl"
            source.write_text(json.dumps(row, ensure_ascii=False) + "\n", "utf-8")
            manifest["splits"][split] = {"path": source.name, "sha256": sha256(source)}
        freeze_test_manifest([rows["test"]], tmp_path / "frozen.json")
        path.write_text(json.dumps(manifest), "utf-8")

    write()
    return path, manifest, rows, write


def test_ready_development_manifest_and_exact_m0_budget(tiny_manifest, tiny_backend):
    path, _, rows, _ = tiny_manifest
    tokenizer, _ = tiny_backend
    config = GeneratorConfig(max_new_tokens=1024)
    audit = audit_manifest(path, tokenizer, config, development=True)
    assert audit["ready"], audit["errors"]
    assert not audit_manifest(path, tokenizer, config)["ready"]
    row = rows["train"]
    row["document"]["pages"][0]["text"] = "a b " * 3000
    rendered = experiment_input(row, "M0", tokenizer, GeneratorConfig(max_input_tokens=32))
    assert rendered["input_tokens"] == 32
    assert rendered["source_truncated"] is True
    assert "[fact]" not in rendered["source_text"]


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("unlabeled", "Missing reviewed"),
        ("preparation", "policy"),
        ("company_leak", "company leakage"),
        ("target_length", "no silent truncation"),
        ("wrong_number", "verifier gate"),
        ("missing_m3", "Missing matching"),
        ("m3_is_gold", "method is incompatible"),
        ("silver_no_audit", "human audit"),
    ],
)
def test_data_audit_rejects_bad_inputs(tiny_manifest, tiny_backend, mutation, expected):
    path, manifest, rows, write = tiny_manifest
    tokenizer, _ = tiny_backend
    config = GeneratorConfig(max_new_tokens=1024)
    if mutation == "unlabeled":
        rows["train"]["annotation_status"] = "unlabeled"
    elif mutation == "preparation":
        manifest["eligibility_approved"] = False
    elif mutation == "company_leak":
        rows["validation"]["company_id"] = rows["train"]["company_id"]
    elif mutation == "target_length":
        config = GeneratorConfig(max_new_tokens=5)
    elif mutation == "wrong_number":
        rows["train"]["gold_summary"]["business_results"] = rows["train"]["gold_summary"][
            "business_results"
        ].replace("1000", "9999")
    elif mutation == "missing_m3":
        rows["train"]["evidence_bundles"].pop("M3")
    elif mutation == "m3_is_gold":
        rows["train"]["evidence_bundles"]["M3"]["method"] = "gold"
    elif mutation == "silver_no_audit":
        rows["train"].update(annotation_status="verified_silver", verifier_status="VERIFIED")
    write()
    report = audit_manifest(path, tokenizer, config, development=True)
    assert not report["ready"]
    assert any(expected in item for item in report["errors"]), report["errors"]


def test_manifest_checksum_and_frozen_test_tampering_are_rejected(tiny_manifest, tiny_backend):
    path, manifest, rows, write = tiny_manifest
    tokenizer, _ = tiny_backend
    rows["test"]["sample_key"] = "tampered"
    source = path.parent / "test.jsonl"
    source.write_text(json.dumps(rows["test"]), "utf-8")
    config = GeneratorConfig(max_new_tokens=1024)
    assert not audit_manifest(path, tokenizer, config, development=True)["ready"]
    manifest["splits"]["test"]["sha256"] = sha256(source)
    path.write_text(json.dumps(manifest), "utf-8")
    report = audit_manifest(path, tokenizer, config, development=True)
    assert any("FROZEN_TEST_INTEGRITY" in e for e in report["errors"])


def test_actual_train_and_predict_cli_keep_invalid_outputs(tmp_path, tiny_manifest, tiny_backend):
    from src.models.generator.__main__ import main

    manifest, _, _, _ = tiny_manifest
    tokenizer, model = tiny_backend
    base = tmp_path / "local-base"
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    cfg = TrainConfig(
        generator=GeneratorConfig(
            model_name_or_path=str(base),
            device="cpu",
            local_files_only=True,
            max_new_tokens=512,
            num_beams=4,
        ),
        epochs=1,
        precision="fp32",
        gradient_checkpointing=False,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(cfg.model_dump_json(), "utf-8")
    output = tmp_path / "run"
    common = [
        "--manifest",
        str(manifest),
        "--config",
        str(config_path),
        "--experiment",
        "M3",
        "--development",
    ]
    assert main(["audit", *common, "--output", str(tmp_path / "audit.json")]) == 0
    assert main(["train", *common, "--output", str(output)]) == 0
    prediction = tmp_path / "predictions.jsonl"
    assert (
        main(
            [
                "predict",
                *common,
                "--checkpoint",
                str(output / "best_model"),
                "--split",
                "test",
                "--output",
                str(prediction),
            ]
        )
        == 0
    )
    val_output = tmp_path / "validation_predictions.jsonl"
    assert (
        main(
            [
                "predict",
                *common,
                "--checkpoint",
                str(output / "best_model"),
                "--split",
                "validation",
                "--output",
                str(val_output),
            ]
        )
        == 0
    )
    metrics = json.loads(val_output.with_suffix(".metrics.json").read_text("utf8"))
    assert metrics["rougeL"] == metrics["verified_draft_rate"] == 0
    results = [json.loads(line) for line in prediction.read_text("utf-8").splitlines()]
    assert len(results) == 1
    assert results[0]["status"] == "INVALID_FORMAT"
    assert results[0]["summary_draft"] is None
    assert "raw_text" in results[0] and results[0]["latency_sec"] >= 0
    assert (
        json.loads(prediction.with_suffix(".metrics.json").read_text("utf-8"))[
            "format_compliance_rate"
        ]
        == 0
    )


def test_bartpho_compact_marker_roundtrip(tiny_manifest):
    from src.models.generator.formatting import parse_summary, serialize_summary

    target = tiny_manifest[2]["train"]["gold_summary"]
    decoded = serialize_summary(target).replace("_", "")
    assert parse_summary(decoded)["business_results"] == target["business_results"]
    with pytest.raises(ValueError):
        parse_summary(decoded.replace("[maindrivers]", ""))


def test_train_validation_without_test(tiny_manifest, tiny_backend):
    path, manifest, rows, write = tiny_manifest
    tokenizer, _ = tiny_backend
    cfg = GeneratorConfig(max_new_tokens=1024)
    manifest["splits"].pop("test")
    manifest.pop("frozen_test_manifest")
    path.write_text(json.dumps(manifest), "utf8")
    assert audit_manifest(path, tokenizer, cfg, development=True, include_test=False)["ready"]
    assert not audit_manifest(path, tokenizer, cfg, development=True)["ready"]
    assert not audit_manifest(path, tokenizer, cfg, pilot=True)["ready"]


def test_warmup_decay_and_gold_leakage(tiny_manifest):
    from src.models.generator.train import step_lr
    from src.models.generator.training_data import check_source_evidence

    cfg = TrainConfig(scheduler="linear", warmup_ratio=0.2, learning_rate=1)
    assert [step_lr(cfg, i, 10) for i in [0, 1, 6, 9, 10]] == [0.5, 1, 0.5, 0.125, 0]
    row = tiny_manifest[2]["train"]
    with pytest.raises(ValueError, match="Gold facts"):
        check_source_evidence({"facts": row["facts"]}, row["document"], row)


def test_patience_stops_and_resume_stays_stopped(tmp_path, tiny_backend):
    tokenizer, model = tiny_backend
    rows = [dict(input_ids=[1, 4, 2], labels=[4, 5, 2])]
    cfg = TrainConfig(
        generator=GeneratorConfig(device="cpu"),
        precision="fp32",
        epochs=5,
        learning_rate=1e-50,
        early_stopping_patience=2,
        gradient_checkpointing=False,
    )
    for resume in (None, tmp_path / "last.pt"):
        result = train_loop(
            copy.deepcopy(model),
            tokenizer,
            rows,
            rows,
            cfg,
            tmp_path,
            experiment="M0",
            data_fingerprint="example",
            resume=resume,
        )
        assert result["stopped_early"] and len(result["history"]) == 3
        verify_export(tmp_path / "best_model")
        receipt = json.loads((tmp_path / "best_model/SHA256SUMS.json").read_text("utf-8"))
        assert "SHA256SUMS.json" not in receipt


def test_weighted_slot_step(tmp_path, tiny_backend):
    from src.models.generator.slots import init_tokens, register
    from src.models.generator.train import slot_weights

    tok, model = tiny_backend
    register(tok, True)
    init_tokens(model, tok, True)
    cfg = TrainConfig(
        generator=GeneratorConfig(use_fact_slots=True, use_year_slots=True, hybrid_v4=True),
        precision="fp32",
        epochs=1,
        slot_loss_weight=2,
    )
    weights = slot_weights(cfg, model, tok, "cpu")
    target = tok.convert_tokens_to_ids("<revenue_now>")
    assert weights[target].item() == 2 and weights[4].item() == 1
    rows = [{"input_ids": [1, 4, 2], "labels": [4, target, 2]}]
    result = train_loop(
        model, tok, rows, rows, cfg, tmp_path, experiment="M3", data_fingerprint="tiny"
    )
    assert result["global_step"] == 1
    verify_export(tmp_path / "best_model")
    assert GeneratorConfig.from_json(tmp_path / "best_model/tv3_generation_config.json").hybrid_v4


@pytest.mark.parametrize("experiment", ["M1", "M2", "M3", "M5"])
def test_frozen_slot_prediction_preserves_training_and_pilot_gates(
    tiny_manifest, tiny_backend, experiment
):
    from src.models.generator.slots import register

    path, _, _, _ = tiny_manifest
    tokenizer, _ = tiny_backend
    use_years = experiment != "M5"
    register(tokenizer, use_years)
    cfg = GeneratorConfig(
        max_new_tokens=1024, use_fact_slots=True, use_year_slots=use_years, num_beams=4
    )
    kwargs = dict(experiments=(experiment,), development=True)
    assert not audit_manifest(path, tokenizer, cfg, **kwargs)["ready"]
    report = audit_manifest(path, tokenizer, cfg, for_prediction=True, **kwargs)
    assert report["ready"], report["errors"]
    assert not audit_manifest(path, tokenizer, cfg, for_prediction=True, pilot=True, **kwargs)[
        "ready"
    ]
    test_file = path.parent / "test.jsonl"
    test_file.write_text(test_file.read_text("utf-8") + " ", "utf-8")
    report = audit_manifest(path, tokenizer, cfg, for_prediction=True, **kwargs)
    assert not report["ready"] and any("SHA-256" in error for error in report["errors"])
