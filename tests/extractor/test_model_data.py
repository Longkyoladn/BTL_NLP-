"""CPU tests with synthetic examples and the upstream synthetic TV1 fixture."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.extractor.dataset import (
    ExtractorDataset,
    SentenceLabel,
    SentenceWindow,
    collate_windows,
)
from src.models.extractor.model import BiLSTMAttention
from src.models.extractor.records import load_document
from src.models.extractor.tokenizer import (
    PAD,
    PAD_ID,
    UNK,
    UNK_ID,
    Vocabulary,
    tokenize,
)

FIXTURE = Path(__file__).parent / "fixtures" / "document_record_v1.json"


def record(document_id, texts, *, synthetic=True):
    # In-memory test input. synthetic=False only simulates the official loader path.
    return {
        "schema_version": "1",
        "document_id": document_id,
        "metadata": {"synthetic": synthetic},
        "pages": [{"page": 1, "text": "\n".join(texts)}],
        "sentences": [
            {
                "sentence_id": f"s{i}",
                "document_id": document_id,
                "source_order": i,
                "page": 1,
                "text": text,
                "section_type": "income_statement",
            }
            for i, text in enumerate(texts)
        ],
    }


def fit(*records):
    return Vocabulary.from_training_records(
        records, {item["document_id"]: "train" for item in records}
    )


def test_tokenize_keeps_diacritics_and_financial_literals():
    assert tokenize("DOANH thu 1.234,56 ₫; (2,5) và −12,5% ngày 2024-12-31") == [
        "doanh",
        "thu",
        "1.234,56",
        "₫",
        ";",
        "(2,5)",
        "và",
        "−12,5%",
        "ngày",
        "2024-12-31",
    ]
    assert tokenize("Vie\u0323\u0302t 1\u202f234,56 31/12/2024") == [
        "việt",
        "1\u202f234,56",
        "31/12/2024",
    ]


def test_tokenizer_separates_years_and_numeric_ranges_from_financial_values():
    assert tokenize("2024 125; 1-2; −2,5%; 1 234,56") == [
        "2024",
        "125",
        ";",
        "1",
        "-",
        "2",
        ";",
        "−2,5%",
        ";",
        "1 234,56",
    ]


def test_vocabulary_only_learns_train_and_round_trips(tmp_path):
    train = record("train-id", ["giá giá đầu"])
    val = record("val-id", ["validation_only"])
    test = record("test-id", ["test_only"])
    splits = {"train-id": "train", "val-id": "validation", "test-id": "test"}
    vocab = Vocabulary.from_training_records([val, train, test], splits)
    assert vocab.tokens[PAD_ID] == PAD
    assert vocab.tokens[UNK_ID] == UNK
    assert vocab.tokens[2] == "giá"
    assert vocab.encode("validation_only test_only") == [UNK_ID, UNK_ID]
    assert vocab.encode("giá đầu") == [2, 3]

    path = tmp_path / "vocab.json"
    vocab.save(path)
    restored = Vocabulary.load(path)
    assert restored.tokens == vocab.tokens
    assert restored.encode("giá validation_only") == [2, UNK_ID]
    with pytest.raises(ValueError, match="split"):
        Vocabulary.from_training_records([train, val], {"train-id": "train"})
    with pytest.raises(ValueError, match="No training"):
        Vocabulary.from_training_records([test], splits)
    with pytest.raises(ValueError, match="unique tokens"):
        Vocabulary([PAD, UNK, "giá", "giá"])


def test_vocabulary_rejects_conflicting_records_for_the_same_document():
    examples = [record("same-id", ["train"]), record("same-id", ["held_out"])]
    with pytest.raises(ValueError, match="Duplicate document_id"):
        Vocabulary.from_training_records(examples, {"same-id": "train"})


def test_collate_rejects_misaligned_sentence_metadata():
    window = SentenceWindow("d", 0, [{}, {}], [[2]], [None])
    with pytest.raises(ValueError, match="aligned"):
        collate_windows([window])


@pytest.mark.parametrize("size", [128, 129, 224, 225, 1501])
def test_default_windows_cover_every_sentence_and_keep_metadata(size):
    source = record("long", ["doanh thu"] * size)
    dataset = ExtractorDataset([source], fit(source), synthetic=True)
    by_order = {}
    windows = list(dataset)
    for window in windows:
        assert len(window.sentences) <= 128
        assert [item["source_order"] for item in window.sentences] == list(
            range(window.start, window.start + len(window.sentences))
        )
        by_order.update({item["source_order"]: item for item in window.sentences})
    assert list(by_order.values()) == source["sentences"]
    for previous, current in zip(windows, windows[1:]):
        assert previous.sentences[-32:] == current.sentences[:32]
    assert len(windows) == (1 if size <= 128 else 1 + (size - 128 + 95) // 96)


def test_dataset_reads_tv1_windows_preserving_sentence_metadata():
    source = load_document(FIXTURE)
    vocab = fit(source)
    dataset = ExtractorDataset.from_files(
        [FIXTURE],
        vocab,
        synthetic=True,
        window_size=3,
        overlap=1,
        max_tokens=2,
    )
    assert len(dataset) == 2
    assert [item.start for item in dataset] == [0, 2]
    assert dataset[0].sentences[-1] == dataset[1].sentences[0] == source["sentences"][2]
    assert dataset[0].document_id == source["document_id"]
    assert all(len(ids) <= 2 for window in dataset for ids in window.token_ids)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_windows)))
    assert batch.token_ids.shape == (2, 3, 2)
    assert batch.sentence_mask.all()
    assert not batch.label_mask.any()


def test_label_identity_and_unknown_labels():
    first = record("a", ["thu", " ", "lãi giá"], synthetic=False)
    second = record("b", ["thu", "lãi"], synthetic=False)
    first["sentences"].reverse()
    first["gold_extractive_ids"] = ["s2"]  # TV1 fields alone do not authenticate a label.
    labels = {
        ("a", "s0"): SentenceLabel(1, "reviewed"),
        ("a", "s1"): SentenceLabel(1, "reviewed"),
        ("b", "s0"): SentenceLabel(0, "reviewed"),
        ("b", "s1"): SentenceLabel(1, "pending"),
    }
    dataset = ExtractorDataset([first, second], fit(first, second), labels)
    batch = collate_windows([dataset[0], dataset[1]])
    assert batch.sentence_mask.tolist() == [[True, False, True], [True, True, False]]
    assert batch.label_mask.tolist() == [[True, False, False], [True, False, False]]
    assert batch.labels.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert batch.token_ids[0, 1].tolist() == [PAD_ID, PAD_ID]
    assert batch.token_mask[0, 2].tolist() == [True, True]
    assert [s["source_order"] for s in batch.windows[0].sentences] == [0, 1, 2]


def test_synthetic_labels_are_separate_and_dangling_ids_fail():
    example = record("dummy", ["thu"])
    vocab = fit(example)
    key = ("dummy", "s0")
    with pytest.raises(ValueError, match="synthetic mode"):
        ExtractorDataset([example], vocab)
    with pytest.raises(ValueError, match="label status"):
        ExtractorDataset([example], vocab, {key: SentenceLabel(1, "reviewed")}, synthetic=True)
    with pytest.raises(ValueError, match="no matching sentence"):
        ExtractorDataset(
            [example], vocab, {("dummy", "typo"): SentenceLabel(1, "synthetic")}, synthetic=True
        )
    dataset = ExtractorDataset(
        [example], vocab, {key: SentenceLabel(1, "synthetic")}, synthetic=True
    )
    assert collate_windows([dataset[0]]).label_mask.item()


def test_empty_record_and_invalid_window_size():
    example = record("empty", [])
    vocab = fit(example)
    assert len(ExtractorDataset([example], vocab, synthetic=True)) == 0
    with pytest.raises(ValueError, match="overlap"):
        ExtractorDataset([example], vocab, synthetic=True, window_size=4, overlap=4)
    with pytest.raises(ValueError, match="empty batch"):
        collate_windows([])


def test_default_model_shapes_attention_and_backward():
    torch.manual_seed(42)
    example = record("synthetic", ["doanh thu", "lãi", "giá đã tăng"])
    vocab = fit(example)
    labels = {
        ("synthetic", "s0"): SentenceLabel(1, "synthetic"),
        ("synthetic", "s2"): SentenceLabel(0, "synthetic"),
    }
    dataset = ExtractorDataset([example], vocab, labels, synthetic=True, window_size=2, overlap=0)
    batch = collate_windows([dataset[0], dataset[1]])
    model = BiLSTMAttention(len(vocab))
    shapes = {}
    pooled = []

    def save_output_shape(name):
        def hook(module, inputs, output):
            shapes[name] = output.shape

        return hook

    model.embedding.register_forward_hook(save_output_shape("embedding"))
    model.lstm.register_forward_pre_hook(lambda module, inputs: pooled.append(inputs[0].data))
    model.attention_projection.register_forward_hook(save_output_shape("attention_projection"))
    model.classifier.register_forward_pre_hook(
        lambda module, inputs: shapes.update(classifier_input=inputs[0].shape)
    )
    logits, attention = model(batch.token_ids, batch.token_mask, batch.sentence_mask)
    assert shapes == {
        "embedding": (2, 2, 3, 128),
        "attention_projection": (2, 2, 128),
        "classifier_input": (2, 2, 256),
    }
    assert logits.shape == attention.shape == (2, 2)
    torch.testing.assert_close(attention.sum(1), torch.ones(2))
    expected_pool = torch.stack(
        [
            model.embedding.weight[batch.token_ids[row, col][batch.token_mask[row, col]]].mean(0)
            for row, col in [(0, 0), (1, 0), (0, 1)]
        ]
    )
    torch.testing.assert_close(pooled[0], expected_pool)
    assert attention[~batch.sentence_mask].eq(0).all()
    assert logits[~batch.sentence_mask].eq(0).all()

    loss = nn.functional.binary_cross_entropy_with_logits(
        logits[batch.label_mask], batch.labels[batch.label_mask]
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.embedding.weight.grad[PAD_ID].eq(0).all()
    blocks = (
        model.embedding,
        model.lstm,
        model.attention_projection,
        model.attention_score,
        model.classifier,
    )
    before = [[param.detach().clone() for param in block.parameters()] for block in blocks]
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    for block, initial in zip(blocks, before, strict=True):
        assert any(
            not torch.equal(param, old)
            for param, old in zip(block.parameters(), initial, strict=True)
        ), type(block).__name__
    assert model.embedding.weight[PAD_ID].eq(0).all()


def test_padding_invariance_with_internal_holes_and_empty_rows():
    torch.manual_seed(42)
    model = BiLSTMAttention(8).eval()
    short = collate_windows([SentenceWindow("d", 0, [{}, {}], [[2, 3], [4]], [None, None])])
    padded = collate_windows(
        [
            SentenceWindow("d", 0, [{}, {}, {}], [[2, 3], [], [4]], [None, None, None]),
            SentenceWindow("empty", 0, [{}], [[]], [None]),
            SentenceWindow("other", 0, [{}, {}, {}], [[2, 3, 4], [4], [4]], [None, None, None]),
        ]
    )
    # Masked slots may contain arbitrary IDs because the mask defines padding.
    padded.token_ids.masked_fill_(~padded.token_mask, 900)
    with torch.no_grad():
        short_result = model(short.token_ids, short.token_mask, short.sentence_mask)
        padded_result = model(padded.token_ids, padded.token_mask, padded.sentence_mask)
    for plain, expanded in zip(short_result, padded_result, strict=True):
        torch.testing.assert_close(plain[0], expanded[0, [0, 2]])
        assert expanded[0, 1].item() == 0
        assert expanded[1].eq(0).all()
        assert torch.isfinite(expanded).all()


def test_all_empty_windows_return_zero_and_bad_masks_raise():
    model = BiLSTMAttention(2)
    batch = collate_windows([SentenceWindow("empty", 0, [], [], [])])
    assert batch.token_ids.shape == (1, 1, 1)
    logits, attention = model(batch.token_ids, batch.token_mask, batch.sentence_mask)
    assert logits.eq(0).all() and attention.eq(0).all()
    with pytest.raises(ValueError, match="Boolean"):
        model(batch.token_ids, batch.token_mask.long(), batch.sentence_mask)
