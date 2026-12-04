"""Integration and metric checks on labeled synthetic documents only."""

import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import pytest
import torch
from torch import nn

from src.models.extractor.checkpoint import load_checkpoint, save_checkpoint
from src.models.extractor.dataset import SentenceWindow
from src.models.extractor.evaluate import (
    METHODS,
    EvaluationDocument,
    compare,
    load_validation_examples,
    measure_document,
)
from src.models.extractor.infer import ExtractorInference, score_windows
from src.models.extractor.train import TrainConfig, run_training
from src.models.extractor.training_data import load_training_data

CONFIG = TrainConfig(
    epochs=2,
    embedding_dim=32,
    hidden_size=16,
    window_size=4,
    overlap=2,
    max_tokens=16,
    selection_metric="recall_at_token_budget",
    selection_top_k=2,
    selection_token_budget=9,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    output = tmp_path_factory.mktemp("validation-checkpoint")
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    history = list(run_training(data, CONFIG, output))
    return output, history


def test_checkpoint_selection_matches_validation_and_compare(trained):
    output, history = trained
    expected = min(
        history,
        key=lambda row: (
            -row["validation_recall_at_token_budget"],
            row["validation_loss"],
            row["epoch"],
        ),
    )
    checkpoint = load_checkpoint(output / "best.ckpt")
    assert checkpoint["epoch"] == expected["epoch"]
    assert checkpoint["config"]["selection_metric"] == "recall_at_token_budget"
    assert checkpoint["best_validation_recall"] == expected["validation_recall_at_token_budget"]
    extractor = ExtractorInference(output / "best.ckpt")
    report = compare(load_validation_examples(None), extractor, top_k=2, token_budget=9)
    assert report["split"] == "validation"
    assert (
        report["methods"]["bilstm"]["micro"]["recall_at_token_budget"]
        == checkpoint["best_validation_recall"]
    )
    assert set(report["methods"]) == set(METHODS)
    for method in report["methods"].values():
        assert method["document_count"] == 4
        assert method["reviewed_sentences"] == 12
        assert method["unreviewed_sentences"] == 4
        assert method["fact_coverage"] is None
        for row in method["documents"]:
            assert row["tokens_used"] <= 9
            assert row["selected_sentences"] <= 2


def test_recall_takes_priority_over_bce_when_selecting_best(tmp_path, monkeypatch):
    values = iter([0.75, 0.25])
    monkeypatch.setattr("src.models.extractor.train.validation_recall", lambda *args: next(values))
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    first, second = run_training(data, CONFIG, tmp_path)
    assert second["validation_loss"] < first["validation_loss"]
    assert load_checkpoint(tmp_path / "best.ckpt")["epoch"] == 1


def test_inference_owns_each_sentence_and_is_batch_invariant(trained):
    output, _ = trained
    extractor = ExtractorInference(output / "best.ckpt")
    document = load_validation_examples(None)[0].record
    document["pages"][0]["page_provenance"] = "synthetic_fixture"
    document["provenance"] = {"source_id": "synthetic-fixture"}
    before = {key: value.clone() for key, value in extractor.model.state_dict().items()}
    state = torch.random.get_rng_state().clone()
    one = extractor.logits(document, batch_size=1)
    many = extractor.logits({**document, "gold_extractive_ids": ["s4"]}, batch_size=8)
    assert one.keys() == many.keys() == {"s0", "s1", "s3", "s4"}
    assert one == pytest.approx(many, abs=1e-7)
    torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
    torch.testing.assert_close(before, extractor.model.state_dict(), rtol=0, atol=0)
    assert not extractor.model.training

    bundle = extractor.extract(document, top_k=2, token_budget=9)
    assert bundle["tokens_used"] <= 9
    assert bundle["provenance"] == document["provenance"]
    rows = bundle["sentences"]
    assert [row["source_order"] for row in rows] == sorted(row["source_order"] for row in rows)
    for row in rows:
        original = next(s for s in document["sentences"] if s["sentence_id"] == row["sentence_id"])
        assert row["text"] == original["text"] and row["page"] == original["page"]
        assert row["document_id"] == bundle["document_id"] == document["document_id"]
        assert row["page_provenance"] == "synthetic_fixture"
    assert extractor.extract(document, top_k=2, token_budget=0)["status"] == "NO_EVIDENCE"


def test_inference_checkpoints_fail_explicitly_and_ignore_training_device(trained, tmp_path):
    output, _ = trained
    state = load_checkpoint(output / "best.ckpt")
    path = tmp_path / "checkpoint"
    # Emulate the metadata written by a CUDA run. Actual GPU execution is not required to load it.
    state["device_type"] = "cuda"
    save_checkpoint(path, state)
    assert ExtractorInference(path).device.type == "cpu"

    malformed = {**state, "architecture": "other"}
    save_checkpoint(path, malformed)
    with pytest.raises(ValueError, match="metadata"):
        ExtractorInference(path)
    save_checkpoint(path, {**state, "model": {}})
    with pytest.raises(ValueError, match="weights"):
        ExtractorInference(path)
    for version in (-1, True, 1.0):
        save_checkpoint(path, {**state, "checkpoint_version": version})
        with pytest.raises(ValueError, match="version"):
            ExtractorInference(path)
    payload = b"not torch state"
    path.write_bytes(hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload)
    with pytest.raises(ValueError, match="payload"):
        ExtractorInference(path)
    path.write_bytes(b"bad payload")
    with pytest.raises(ValueError, match="checksum"):
        ExtractorInference(path)


def test_sentence_and_fact_metrics_by_hand():
    example = load_validation_examples(None)[0]
    example.gold_facts = {"with_sentence": {"s0"}, "needs_cell": {"s0", "table-cell"}}
    # TP, FP and unknown respectively. The second positive s3 is FN.
    bundle = {
        "sentences": [{"sentence_id": key} for key in ("s0", "s1", "s4")],
        "method": "bilstm",
        "tokens_used": 12,
        "status": "OK",
    }
    row = measure_document(example, bundle)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 1)
    assert row["precision"] == row["recall"] == row["f1"] == row["recall_at_token_budget"] == 0.5
    assert row["selected_unreviewed_ids"] == ["s4"]
    assert row["selected_reviewed"] == 2
    assert row["selected_reviewed_rate"] == pytest.approx(2 / 3)
    assert row["fact_coverage"] == 0.5

    empty = {**bundle, "status": "NO_EVIDENCE", "sentences": [], "tokens_used": 0}
    row = measure_document(example, empty)
    assert row["precision"] is None and row["recall"] == row["f1"] == 0.0
    assert row["selected_reviewed"] == 0 and row["selected_reviewed_rate"] is None
    row = measure_document(EvaluationDocument(example.record), empty)
    assert row["precision"] is row["recall"] is row["f1"] is row["fact_coverage"] is None


def test_reviewed_manifest_filters_pending_and_checks_evidence(tmp_path):
    doc = load_validation_examples(None)[0].record
    doc["metadata"] = {}
    record_path = tmp_path / "document.json"
    record_path.write_text(json.dumps(doc), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    label = {
        "document_id": doc["document_id"],
        "sentence_id": "s0",
        "value": 1,
        "status": "reviewed",
    }
    fact = {
        "document_id": doc["document_id"],
        "fact_id": "f0",
        "status": "reviewed",
        "evidence_status": "reviewed",
        "evidence_ids": ["s0"],
    }
    payload = {
        "documents": [
            {"path": "train-is-not-read.json", "split": "train"},
            {"path": record_path.name, "split": "validation"},
        ],
        "labels": [label, {**label, "sentence_id": "s1", "value": 0, "status": "pending"}],
        "gold_facts": [fact, {**fact, "fact_id": "f1", "evidence_status": "pending"}],
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    [example] = load_validation_examples(manifest)
    assert example.labels == {"s0": 1}
    assert example.gold_facts == {"f0": {"s0"}}
    payload["gold_facts"][0]["evidence_ids"] = ["dangling"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="gold fact"):
        load_validation_examples(manifest)
    payload["documents"][1]["split"] = "test"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="test is locked"):
        load_validation_examples(manifest)


def test_cli_infer_and_evaluate_export(trained, tmp_path):
    output, _ = trained
    command = [sys.executable, "-m", "src.models.extractor"]
    checkpoint = ["--checkpoint", str(output / "best.ckpt")]
    document = tmp_path / "document.json"
    document.write_text(json.dumps(load_validation_examples(None)[0].record), encoding="utf-8")
    result = subprocess.run(
        [*command, "infer", str(document), *checkpoint, "--token-budget", "0"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 3 and json.loads(result.stdout)["status"] == "NO_EVIDENCE"
    json_path, csv_path = tmp_path / "report.json", tmp_path / "report.csv"
    subprocess.run(
        [
            *command,
            "evaluate",
            "--synthetic",
            *checkpoint,
            "--token-budget",
            "9",
            "--output",
            str(json_path),
            "--csv",
            str(csv_path),
        ],
        check=True,
    )
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["data_mode"] == "synthetic"
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert {"selected_reviewed", "selected_reviewed_rate"} <= rows[0].keys()
    assert report["methods"]["bilstm"]["selected_reviewed"] == 4
    assert report["methods"]["bilstm"]["selected_reviewed_rate"] == 0.5
    assert "Conditional" in report["precision_scope"]


def test_window_inference_takes_owning_logit_even_if_other_window_scores_higher():
    class WindowSum(nn.Module):
        def forward(self, token_ids, token_mask, sentence_mask):
            assert not self.training and torch.is_inference_mode_enabled()
            score = (token_ids * token_mask).sum(dim=(1, 2), keepdim=False).float()
            return score.unsqueeze(1).expand_as(sentence_mask), None

    sentences = [{"sentence_id": key} for key in ("a", "x", "b", "c")]
    windows = [
        SentenceWindow("doc", 0, sentences[:3], [[2], [3], [4]], [None] * 3),
        SentenceWindow("doc", 1, sentences[1:], [[3], [4], [7]], [None] * 3),
    ]
    assert score_windows(WindowSum(), windows, torch.device("cpu"), 2) == {
        "doc": {"a": 9, "x": 9, "b": 14, "c": 14}
    }


def test_macro_excludes_undefined_metrics_and_no_evidence_is_counted(trained):
    output, _ = trained
    first, second, blank, _ = load_validation_examples(None)
    second.labels = {"s0": 0, "s3": 0}
    blank.record["sentences"] = []
    blank.labels = {}
    report = compare(
        [first, second, blank],
        ExtractorInference(output / "best.ckpt"),
        top_k=2,
        token_budget=9,
    )
    lead = report["methods"]["lead-k"]
    assert lead["micro"]["precision"] == pytest.approx(1 / 3)
    assert lead["macro"]["precision"] == pytest.approx(0.25)
    assert lead["macro"]["recall"] == 0.5 and lead["macro_document_counts"]["recall"] == 1
    assert lead["no_evidence_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("values", "error"),
    [([[float("nan"), 0.0]], "Non-finite"), ([[0.0]], "sentence mask")],
)
def test_inference_rejects_invalid_owning_logits(values, error):
    class BrokenModel(nn.Module):
        def forward(self, token_ids, token_mask, sentence_mask):
            return torch.tensor(values), None

    window = SentenceWindow(
        "doc", 0, [{"sentence_id": "s0"}, {"sentence_id": "blank"}], [[2], []], [None, None]
    )
    with pytest.raises(ValueError, match=error):
        score_windows(BrokenModel(), [window], torch.device("cpu"), 1)


def test_comparison_records_textrank_fallback(trained):
    output, _ = trained
    example = load_validation_examples(None)[0]
    example.record["sentences"] = example.record["sentences"][:1]
    example.labels = {"s0": 1}
    report = compare([example], ExtractorInference(output / "best.ckpt"), top_k=2, token_budget=9)
    row = report["methods"]["textrank"]["documents"][0]
    assert row["actual_method"] == "lead-k"
    assert row["selected_ids"] == report["methods"]["lead-k"]["documents"][0]["selected_ids"]
    assert report["methods"]["textrank"]["selected_reviewed_rate"] == 1


def test_resume_keeps_best_recall_and_earlier_epoch_on_exact_tie(tmp_path, monkeypatch):
    from src.models.extractor import train

    recalls = iter([0.75, 0.25, 0.75])
    original_epoch = train.run_epoch

    def fixed_validation(model, batches, owners, criterion, device, config, scaler, optimizer=None):
        result = original_epoch(
            model, batches, owners, criterion, device, config, scaler, optimizer
        )
        return replace(result, loss=0.5) if optimizer is None else result

    monkeypatch.setattr(train, "validation_recall", lambda *args: next(recalls))
    monkeypatch.setattr(train, "run_epoch", fixed_validation)
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    list(run_training(data, replace(CONFIG, epochs=1), tmp_path))
    resumed = list(run_training(data, replace(CONFIG, epochs=3), tmp_path, resume="last"))
    assert [row["best_validation_recall"] for row in resumed] == [0.75, 0.75]
    assert [row["best_validation_loss"] for row in resumed] == [0.5, 0.5]
    assert load_checkpoint(tmp_path / "best.ckpt")["epoch"] == 1


@pytest.mark.parametrize("option", ["--output", "--csv"])
def test_evaluation_cannot_overwrite_checkpoint(trained, option):
    output, _ = trained
    checkpoint = output / "best.ckpt"
    original = checkpoint.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.models.extractor",
            "evaluate",
            "--synthetic",
            "--checkpoint",
            str(checkpoint),
            option,
            str(checkpoint),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "Output paths must be distinct" in result.stderr
    assert checkpoint.read_bytes() == original
