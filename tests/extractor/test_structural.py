from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.models.extractor.checkpoint import load_checkpoint, save_checkpoint
from src.models.extractor.dataset import ExtractorDataset, collate_windows
from src.models.extractor.infer import ExtractorInference
from src.models.extractor.model import BiLSTMAttention
from src.models.extractor.records import load_document
from src.models.extractor.structural import FEATURE_COUNT, sentence_features
from src.models.extractor.tokenizer import Vocabulary
from src.models.extractor.train import TrainConfig, run_training
from src.models.extractor.training_data import load_training_data

FIXTURE = Path(__file__).parent / "fixtures" / "document_record_v1.json"


@pytest.mark.parametrize(
    ("section", "section_type", "expected"),
    [
        ("KQKD", "balance_sheet", 0),
        ("CĐKT", None, 1),
        (None, "cash_flow_statement", 2),
        ("Thuyết minh", None, 3),
        (None, "profit_change_explanation", 3),
        (None, "material_notes", 3),
        ("Khác", "income_statement", 4),
        (None, "unknown", 4),
        (None, None, 4),
    ],
)
def test_sentence_features_follow_tv1_sections_and_keep_financial_signals(
    section, section_type, expected
):
    text = "DOANH THU (2,5) triệu đồng, tăng 5%."
    sentence = {"section": section, "section_type": section_type, "source_order": 3, "text": text}
    values = sentence_features(sentence, 10)
    assert len(values) == FEATURE_COUNT == 18
    assert values[0] == 0.3
    assert values[1:6] == [float(i == expected) for i in range(5)]
    assert values[6:10] == pytest.approx([3 / len(text), 1, 1, 1])
    assert values[10:] == [1, 0, 0, 0, 0, 0, 0, 0]


def test_financial_flags_match_whole_words_and_accounting_numbers():
    sentence = {"source_order": 0, "text": "Tỷ lệ, tỷ trọng, hội đồng, doanh thua (ghi chú)."}
    assert sentence_features(sentence, 1)[6:] == [0] * 12
    sentence["text"] = "Đơn vị tính: đồng"
    assert sentence_features(sentence, 1)[7] == 1
    sentence["text"] = (
        "TỈ đồng (1.234,50) – doanh thu, lợi   nhuận, tài sản, nợ vay, "
        "lưu chuyển tiền, giải trình, tồn kho, phải thu."
    )
    assert sentence_features(sentence, 1)[7:] == [1, 0, 1, *([1] * 8)]


def test_m3b_features_align_through_overlap_truncation_padding_and_backprop():
    record = load_document(FIXTURE)
    record["sentences"][1]["text"] = ""
    del record["sentences"][1]["source_span"], record["sentences"][1]["span_coordinate"]
    vocab = Vocabulary.from_training_records([record], {record["document_id"]: "train"})
    windows = list(
        ExtractorDataset([record], vocab, synthetic=True, window_size=3, overlap=1, max_tokens=1)
    )
    batch = collate_windows(
        [*windows, replace(windows[0], sentences=[], token_ids=[], labels=[])],
        use_structural_features=True,
    )
    features = batch.structural_features
    assert features is not None
    torch.testing.assert_close(features[0, 2], features[1, 0])
    assert features[0, 2, 0].item() == pytest.approx(2 / len(record["sentences"]))
    assert features[0, 0, 10] == 1  # "doanh thu" occurs after the one retained token.
    assert torch.count_nonzero(features[~batch.sentence_mask]) == 0
    assert collate_windows(windows).structural_features is None

    torch.manual_seed(42)
    model = BiLSTMAttention(len(vocab), 8, 4, dropout=0, use_structural_features=True)
    args = (batch.token_ids, batch.token_mask, batch.sentence_mask)
    logits, attention = model(*args, features)
    ablated, _ = model(*args, torch.zeros_like(features))
    assert not torch.allclose(logits, ablated)
    logits.sum().backward()
    gradient = model.lstm.weight_ih_l0.grad
    assert gradient is not None and gradient[:, 8:].abs().sum() > 0
    assert (logits[~batch.sentence_mask] == 0).all() and (
        attention[~batch.sentence_mask] == 0
    ).all()


@pytest.mark.parametrize("structural", [False, True], ids=["m3a-legacy", "m3b"])
def test_checkpoint_inference_and_resume_respect_variant(tmp_path, structural):
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    config = TrainConfig(
        epochs=1,
        window_size=4,
        overlap=2,
        max_tokens=16,
        embedding_dim=8,
        hidden_size=4,
        selection_metric="recall_at_token_budget",
        use_structural_features=structural,
    )
    [first] = run_training(data, config, tmp_path)
    assert first["validation_recall_at_token_budget"] is not None
    path = tmp_path / "best.ckpt"
    doc = load_document(FIXTURE)
    before = ExtractorInference(path).logits(doc, batch_size=1)
    state = load_checkpoint(path)
    assert state["config"]["use_structural_features"] is structural
    if not structural:
        del state["config"]["use_structural_features"]  # Legacy v1 payload
        save_checkpoint(path, state)
    restored = ExtractorInference(path)
    assert restored.model.use_structural_features is structural
    assert restored.logits(doc, batch_size=4) == pytest.approx(before, abs=1e-7)
    longer = replace(config, epochs=2)
    with pytest.raises(ValueError, match="incompatible"):
        list(
            run_training(
                data,
                replace(longer, use_structural_features=not structural),
                tmp_path,
                resume="best",
            )
        )
    [second] = run_training(data, longer, tmp_path, resume="best")
    assert second["epoch"] == 2 and second["global_step"] > first["global_step"]


def test_sqrt_pos_weight_and_section_bonus_config_roundtrip(tmp_path):
    data = load_training_data(None, window_size=4, overlap=2, max_tokens=16)
    config = TrainConfig(
        epochs=1,
        window_size=4,
        overlap=2,
        max_tokens=16,
        embedding_dim=8,
        hidden_size=4,
        selection_metric="recall_at_token_budget",
        use_structural_features=True,
        pos_weight_mode="sqrt",
        selection_section_bonus=0.1,
    )
    [row] = run_training(data, config, tmp_path)
    assert row["pos_weight"] == pytest.approx((12 / 24) ** 0.5)
    restored = ExtractorInference(tmp_path / "best.ckpt")
    assert restored.config["pos_weight_mode"] == "sqrt"
    assert restored.config["selection_section_bonus"] == 0.1
