"""Synthetic-only checks of training, loss ownership and epoch resume."""

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from src.models.extractor.checkpoint import load_checkpoint
from src.models.extractor.dataset import SentenceWindow, collate_windows, owning_windows
from src.models.extractor.model import BiLSTMAttention
from src.models.extractor.records import load_document
from src.models.extractor.tokenizer import Vocabulary
from src.models.extractor.train import (
    TrainConfig,
    loss_mask,
    masked_bce,
    run_epoch,
    run_training,
    train_label_counts,
)
from src.models.extractor.training_data import load_training_data

CPU = torch.device("cpu")
SMOKE = TrainConfig(
    epochs=2, window_size=4, overlap=2, max_tokens=16, embedding_dim=32, hidden_size=16
)


def test_masked_bce_matches_hand_calculation():
    logits = torch.tensor([[0.0, math.log(3), 100.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0), reduction="sum")
    loss = masked_bce(logits, labels, mask, criterion)
    assert loss.item() == pytest.approx(2 * math.log(2) + math.log(4))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-1.0, 0.75, 0.0]]))


@pytest.mark.parametrize("gamma", [0.001, 0.5, 0.999])
def test_fractional_focal_bce_has_finite_gradients_for_saturated_logits(gamma):
    logits = torch.tensor([[200.0, -200.0, math.log(3), 0.0, 500.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, True, True, False]])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0), reduction="sum")

    loss = masked_bce(logits, labels, mask, criterion, focal_gamma=gamma)
    expected = (0.75**gamma) * math.log(4) + (0.5**gamma) * 2 * math.log(2)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2] > 0 > logits.grad[0, 3]
    assert logits.grad[0, 4] == 0


def test_owner_uses_valid_sentence_distance_and_tie_break():
    sentences = [{"sentence_id": f"s{i}"} for i in range(8)]
    ids = [[2], [3], [4], [5], [], [], [6], [7]]
    labels = [None, 1, 0, 1, None, None, 0, 1]
    early = SentenceWindow("doc", 0, sentences[:6], ids[:6], labels[:6])
    late = SentenceWindow("doc", 2, sentences[2:], ids[2:], labels[2:])
    tie_early = SentenceWindow("tie", 0, [{"sentence_id": "s0"}], [[2]], [1])
    tie_late = SentenceWindow("tie", 1, [{"sentence_id": "s0"}], [[2]], [1])
    owners = owning_windows([late, early, tie_late, tie_early])
    assert owners["doc", "s3"] == 2  # Right of this sentence in early are two blanks.
    assert owners["tie", "s0"] == 0
    assert ("doc", "s4") not in owners
    assert owners["doc", "s0"] == 0  # Unknown labels still get owners for inference.
    assert train_label_counts([late, early], owners) == (3, 2)
    batch = collate_windows([late, early])
    assert int(loss_mask(batch, owners).sum()) == 5
    assert batch.sentence_mask[1, 3]  # The other occurrence remains available as context.
    assert not loss_mask(batch, owners)[1, 3]


def test_no_label_batch_does_not_step_or_change_model():
    window = SentenceWindow("d", 0, [{"sentence_id": "s0"}], [[2]], [None])
    model = BiLSTMAttention(3, 8, 4)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters())
    result = run_epoch(
        model,
        [collate_windows([window])],
        owning_windows([window]),
        nn.BCEWithLogitsLoss(reduction="sum"),
        CPU,
        SMOKE,
        torch.amp.GradScaler("cuda", enabled=False),
        optimizer,
    )
    assert result.loss is None and result.steps == 0 and result.skipped_batches == 1
    assert not optimizer.state
    for parameter, prior in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, prior, rtol=0, atol=0)


@pytest.mark.parametrize("with_scaler", [False, True])
def test_accumulation_weights_sentences_and_flushes_partial_step(with_scaler):
    torch.manual_seed(42)
    left = SentenceWindow("a", 0, [{"sentence_id": "s0"}], [[2]], [1])
    right = SentenceWindow(
        "b", 0, [{"sentence_id": "s0"}, {"sentence_id": "s1"}], [[2], [3]], [0, 1]
    )
    unknown = SentenceWindow("c", 0, [{"sentence_id": "s0"}], [[2]], [None])
    owners = owning_windows([left, right, unknown])
    accumulated = BiLSTMAttention(4, 8, 4, dropout=0)
    direct = BiLSTMAttention(4, 8, 4, dropout=0)
    direct.load_state_dict(accumulated.state_dict())
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    results = []
    for model, source, steps in (
        (accumulated, [[left], [unknown], [right]], 3),
        (direct, [[left, right]], 1),
    ):
        results.append(
            run_epoch(
                model,
                [collate_windows(windows) for windows in source],
                owners,
                criterion,
                CPU,
                replace(SMOKE, accumulation_steps=steps, gradient_clip=0.01),
                torch.amp.GradScaler("cpu", init_scale=128, enabled=with_scaler and steps == 3),
                torch.optim.SGD(model.parameters(), lr=0.1),
            )
        )
    assert results[0].steps == results[1].steps == 1
    assert results[0].skipped_batches == 1
    assert results[0].loss == pytest.approx(results[1].loss)
    assert results[0].gradient_norm == pytest.approx(results[1].gradient_norm)
    assert results[0].gradient_norm > 0.01
    torch.testing.assert_close(accumulated.state_dict(), direct.state_dict(), atol=1e-7, rtol=1e-5)


def test_synthetic_smoke_roundtrip_and_exact_resume(tmp_path):
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    rows = list(run_training(data, SMOKE, continuous))
    assert sum(row["train_batches"] for row in rows) == 12
    assert rows[-1]["validation_loss"] < rows[0]["validation_loss"]
    assert all(math.isfinite(row["max_gradient_norm_before_clipping"]) for row in rows)
    assert all(row["train_labeled_sentences"] == 36 for row in rows)
    assert all(row["validation_labeled_sentences"] == 12 for row in rows)
    assert rows[0]["positive_labels"] == 24 and rows[0]["negative_labels"] == 12
    assert rows[0]["pos_weight"] == 0.5
    list(run_training(data, replace(SMOKE, epochs=1), resumed))
    [second] = run_training(data, SMOKE, resumed, resume="last")
    assert second == rows[-1]

    expected = load_checkpoint(continuous / "last.ckpt")
    actual = load_checkpoint(resumed / "last.ckpt")
    for key in ("model", "optimizer", "rng"):
        torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
    assert actual["epoch"] == 2
    assert actual["global_step"] == rows[-1]["global_step"]
    assert load_checkpoint(resumed / "best.ckpt")["best_validation_loss"] == min(
        row["validation_loss"] for row in rows
    )

    batch = collate_windows([data.validation[0], data.validation[1]])
    models = [BiLSTMAttention(len(data.vocabulary), 32, 16).eval() for _ in range(2)]
    for model, state in zip(models, (expected, actual), strict=True):
        model.load_state_dict(state["model"])
    with torch.inference_mode():
        predictions = [
            model(batch.token_ids, batch.token_mask, batch.sentence_mask) for model in models
        ]
    torch.testing.assert_close(*predictions, atol=0, rtol=0)

    with pytest.raises(ValueError, match="incompatible"):
        list(run_training(data, replace(SMOKE, epochs=3, dropout=0.3), resumed, resume="last"))
    with pytest.raises(ValueError, match="incompatible"):
        changed_vocab = Vocabulary([*data.vocabulary.tokens, "new-token"])
        list(
            run_training(
                replace(data, vocabulary=changed_vocab),
                replace(SMOKE, epochs=3),
                resumed,
                resume="last",
            )
        )
    with pytest.raises(ValueError, match="incompatible"):
        list(
            run_training(
                replace(data, fingerprint="different"),
                replace(SMOKE, epochs=3),
                resumed,
                resume="last",
            )
        )
    with pytest.raises(ValueError, match="already has"):
        list(run_training(data, SMOKE, resumed))
    path = resumed / "last.ckpt"
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        list(run_training(data, replace(SMOKE, epochs=3), resumed, resume="last"))
    longer = list(run_training(data, replace(SMOKE, epochs=3), continuous, resume="last"))
    recovered = list(run_training(data, replace(SMOKE, epochs=3), resumed, resume="best"))
    assert recovered == longer
    torch.testing.assert_close(
        load_checkpoint(resumed / "last.ckpt")["model"],
        load_checkpoint(continuous / "last.ckpt")["model"],
        atol=0,
        rtol=0,
    )


def test_one_class_and_no_valid_labels(tmp_path):
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    for window in data.train:
        window.labels[:] = [None if label is None else 1 for label in window.labels]
    [row] = run_training(data, replace(SMOKE, epochs=1), tmp_path / "one-class")
    assert row["negative_labels"] == 0 and row["pos_weight"] == 1
    for window in data.train:
        window.labels[:] = [None] * len(window.labels)
    with pytest.raises(ValueError, match="no valid labeled"):
        list(run_training(data, SMOKE, tmp_path / "empty"))


def test_overfit_one_small_synthetic_batch():
    torch.manual_seed(42)
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    windows = [data.train[0]]
    batch = collate_windows(windows)
    owners = owning_windows(windows)
    model = BiLSTMAttention(len(data.vocabulary), 16, 8, dropout=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    before = run_epoch(model, [batch], owners, criterion, CPU, SMOKE, scaler)
    for _ in range(30):
        update = run_epoch(model, [batch], owners, criterion, CPU, SMOKE, scaler, optimizer)
        assert math.isfinite(update.gradient_norm)
    after = run_epoch(model, [batch], owners, criterion, CPU, SMOKE, scaler)
    assert before.loss is not None and after.loss is not None
    assert after.loss < 0.05 and after.loss < before.loss / 5
    with torch.inference_mode():
        logits, _ = model(batch.token_ids, batch.token_mask, batch.sentence_mask)
    mask = loss_mask(batch, owners)
    assert torch.equal(logits[mask] > 0, batch.labels[mask] == 1)


def test_official_manifest_rejects_fixture_and_pending_labels(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "document_record_v1.json"
    record = load_document(fixture)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [{"path": path.name, "split": "train"}],
                "labels": [
                    {
                        "document_id": record["document_id"],
                        "sentence_id": "p1-s1",
                        "value": 1,
                        "status": "pending",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not eligible"):
        load_training_data(manifest, window_size=4, overlap=2, max_tokens=16)
    # Fake eligibility flags solely to exercise the manifest rejection path.
    record.update(training_ready=True, corpus_status="main_eligible", processing_status="success")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="unique reviewed label"):
        load_training_data(manifest, window_size=4, overlap=2, max_tokens=16)


def test_train_cli_writes_checkpoint(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.models.extractor",
            "train",
            "--synthetic",
            "--config",
            "configs/extractor/smoke_cpu.json",
            "--epochs",
            "1",
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["epoch"] == 1 and summary["train_batches"] == 6
    assert load_checkpoint(tmp_path / "last.ckpt")["global_step"] == summary["global_step"]


def test_validation_runs_without_grad_and_counts_sentences_not_batches():
    short = SentenceWindow("a", 0, [{"sentence_id": "s0"}], [[2]], [1])
    long = SentenceWindow("b", 0, [{"sentence_id": f"s{i}"} for i in range(3)], [[2]] * 3, [0] * 3)
    batches = [collate_windows([short]), collate_windows([long])]
    model = BiLSTMAttention(3, 8, 4)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.fill_(math.log(3))

    def check_forward(module, inputs):
        assert not module.training and not torch.is_grad_enabled()

    model.register_forward_pre_hook(check_forward)
    result = run_epoch(
        model,
        batches,
        owning_windows([short, long]),
        nn.BCEWithLogitsLoss(reduction="sum"),
        CPU,
        SMOKE,
        torch.amp.GradScaler("cuda", enabled=False),
    )
    assert result.loss == pytest.approx((math.log(4 / 3) + 3 * math.log(4)) / 4)
    assert result.labeled_sentences == 4 and result.steps == 0
    assert all(param.grad is None for param in model.parameters())


def test_empty_batch_leaves_active_cpu_scaler_unchanged():
    window = SentenceWindow("d", 0, [{"sentence_id": "s0"}], [[2]], [None])
    model = BiLSTMAttention(3, 8, 4)
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    before = scaler.state_dict()
    optimizer = torch.optim.Adam(model.parameters())
    result = run_epoch(
        model,
        [collate_windows([window])],
        owning_windows([window]),
        nn.BCEWithLogitsLoss(reduction="sum"),
        CPU,
        SMOKE,
        scaler,
        optimizer,
    )
    assert result.steps == result.overflow_steps == 0
    assert scaler.state_dict() == before and not optimizer.state


def test_scaled_gradient_overflow_skips_optimizer_update():
    window = SentenceWindow("d", 0, [{"sentence_id": "s0"}], [[2]], [1])
    model = BiLSTMAttention(3, 8, 4)
    model.classifier.bias.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    optimizer = torch.optim.Adam(model.parameters())
    result = run_epoch(
        model,
        [collate_windows([window])],
        owning_windows([window]),
        nn.BCEWithLogitsLoss(reduction="sum"),
        CPU,
        SMOKE,
        scaler,
        optimizer,
    )
    assert result.steps == 0 and result.overflow_steps == 1
    assert scaler.get_scale() == 64 and not optimizer.state


@pytest.mark.parametrize(
    "problem",
    [
        "valid",
        "missing review",
        "synthetic",
        "test split",
        "company",
        "parent company",
        "related",
        "raw checksum",
        "normalized checksum",
        "revision group",
        "leakage group",
        "text copy",
    ],
)
def test_reviewed_manifest_guards(tmp_path, problem):
    # Temporary synthetic examples simulate the reviewed adapter without training.
    documents, labels = [], []
    for i, split in enumerate(("train", "train", "validation")):
        identifier = f"doc{i}"
        text = f"câu riêng của tài liệu {i}"
        company = f"company{i}"
        metadata = {}
        if i in (0, 2):
            if problem == "raw checksum":
                raw_checksum = "same-raw-checksum"
            else:
                raw_checksum = f"raw{i}"
            if problem == "company":
                company = "same-company"
            if problem == "revision group":
                metadata["report_revision_group"] = "same-revision"
            if problem == "leakage group":
                metadata["leakage_group"] = "same-group"
            if problem == "text copy":
                text = "câu trùng"
        else:
            raw_checksum = f"raw{i}"
        if problem == "parent company" and i == 2:
            metadata["parent_company_id"] = "company0"
        if problem == "related" and i == 2:
            metadata["related_document_ids"] = ["doc0"]
        if problem == "synthetic" and i == 1:
            metadata["synthetic"] = True
        record = {
            "schema_version": "1",
            "document_id": identifier,
            "company_id": company,
            "pages": [{"page": 1, "text": text}],
            "sentences": [{"sentence_id": "s", "page": 1, "source_order": 0, "text": text}],
            "training_ready": True,
            "processing_status": "success",
            "corpus_status": "main_eligible",
            "metadata": metadata,
            "provenance": {"sha256": raw_checksum},
        }
        if problem == "normalized checksum" and i in (0, 2):
            record["normalized_checksum"] = "same-normalized"
        path = tmp_path / f"{identifier}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        documents.append(
            {"path": path.name, "split": "test" if problem == "test split" and i == 2 else split}
        )
        if problem != "missing review" or i != 1:
            labels.append(
                {
                    "document_id": identifier,
                    "sentence_id": "s",
                    "value": i % 2,
                    "status": "reviewed",
                }
            )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"documents": documents, "labels": labels}), encoding="utf-8")
    if problem == "valid":
        data = load_training_data(path, window_size=4, overlap=2, max_tokens=16)
        assert (len(data.train), len(data.validation)) == (2, 1)
        assert "2" not in data.vocabulary.tokens
    else:
        expected = {
            "missing review": "doc1 needs a valid reviewed sentence label",
            "synthetic": "synthetic mode",
            "test split": "accepts only train and validation",
        }.get(problem, "Split overlap")
        with pytest.raises(ValueError, match=expected):
            load_training_data(path, window_size=4, overlap=2, max_tokens=16)


def test_focal_bce_numerical_stability_masking_overlap_and_checkpoint_compat(tmp_path):
    from src.models.extractor.checkpoint import save_checkpoint
    from src.models.extractor.infer import ExtractorInference

    # 1. Exact hand calculation & zero-gamma equivalence with masked_bce
    logits = torch.tensor([[0.0, math.log(3), 500.0, -500.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, False, True]])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0), reduction="sum")

    loss_g0 = masked_bce(logits, labels, mask, criterion, focal_gamma=0.0)
    loss_g2 = masked_bce(logits, labels, mask, criterion, focal_gamma=2.0)
    # At x=0, y=1, pw=2: (1 - 0.5)^2 * 2 * ln(2) = 0.5 * ln(2)
    # At x=ln(3), y=0: p=0.75 -> (0.75)^2 * ln(4) = (9/16) * ln(4)
    # At x=-500, y=0: p=0 -> 0; x=500 is masked out (False)
    expected_g2 = 0.5 * math.log(2) + (9.0 / 16.0) * math.log(4)
    assert loss_g0.item() == pytest.approx(2 * math.log(2) + math.log(4))
    assert loss_g2.item() == pytest.approx(expected_g2)
    loss_g2.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2].item() == 0.0  # Masked slot receives zero gradient
    assert logits.grad[0, 3].item() == pytest.approx(0.0, abs=1e-12)  # Extreme easy negative

    # 2. Overlapping windows + ExtractorInference & resume compatibility
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    focal_dir = tmp_path / "focal_run"
    focal_cfg = replace(SMOKE, epochs=1, focal_gamma=1.0, pos_weight_mode="sqrt")
    [ep1] = list(run_training(data, focal_cfg, focal_dir))
    assert math.isfinite(ep1["train_loss"]) and math.isfinite(ep1["validation_loss"])
    infer = ExtractorInference(focal_dir / "best.ckpt", device="cpu")
    assert (
        len(
            infer.logits(
                load_validation_examples_doc := data.validation[0].sentences
                and {
                    "schema_version": "1",
                    "document_id": "synthetic-12",
                    "metadata": {"synthetic": True},
                    "pages": [{"page": 1, "text": "doanh thu tăng"}],
                    "sentences": data.validation[0].sentences,
                }
            )
        )
        > 0
    )
    assert load_validation_examples_doc["document_id"] == "synthetic-12"

    # Resuming with mismatched focal_gamma is rejected; matching focal_gamma succeeds
    with pytest.raises(ValueError, match="incompatible"):
        list(
            run_training(
                data, replace(focal_cfg, epochs=2, focal_gamma=0.0), focal_dir, resume="last"
            )
        )
    [ep2] = list(run_training(data, replace(focal_cfg, epochs=2), focal_dir, resume="last"))
    assert ep2["epoch"] == 2

    # Legacy checkpoint saved without focal_gamma key resumes cleanly when focal_gamma=0.0
    legacy_dir = tmp_path / "legacy_run"
    list(run_training(data, replace(SMOKE, epochs=1), legacy_dir))
    legacy_state = load_checkpoint(legacy_dir / "last.ckpt")
    del legacy_state["config"]["focal_gamma"]
    save_checkpoint(legacy_dir / "last.ckpt", legacy_state)
    [legacy_ep2] = list(run_training(data, replace(SMOKE, epochs=2), legacy_dir, resume="last"))
    assert legacy_ep2["epoch"] == 2

    with pytest.raises(ValueError, match="focal_gamma"):
        TrainConfig(focal_gamma=-0.5)
