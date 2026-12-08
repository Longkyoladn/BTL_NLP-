# Kịch bản triển khai gán nhãn 24 báo cáo (Step-by-Step Playbook)

Tài liệu này hướng dẫn chạy từng bước từ tải 24 báo cáo hợp nhất VN30/VN100 phi tài chính đến khi xuất dữ liệu huấn luyện cho **TV2 (BiLSTM-Attention)** và **TV3 (BARTpho)** theo đúng [PHAN_CONG_CONG_VIEC.md](PHAN_CONG_CONG_VIEC.md) và [ANNOTATION_GUIDELINE.md](ANNOTATION_GUIDELINE.md).

## Phân chia 24 báo cáo (khóa theo `company_id`, 0% rò rỉ)

Cấu hình chuẩn nằm tại `configs/data/corpus_24_manifest.json` và snapshot `configs/data/vn100_non_financial_snapshot.json`:

| Split | Số lượng | Doanh nghiệp (`annual_consolidated`) | Quy trình |
|---|---:|---|---|
| **Train** | 16 | `FPT` (2021–2024), `HPG` (2020, 2021, 2023, 2024), `MWG` (2021–2024), `GAS` (2021–2024) | 1 Annotator + 1 Reviewer |
| **Validation** | 4 | `PLX` (2023–2024), `PNJ` (2022, 2024) | Double-blind (2 người độc lập) + TV4 phân xử |
| **Test (đóng băng)** | 4 | `VNM` (2023–2024), `VIC` (2023–2024) | Double-blind (2 người độc lập) + TV4 phân xử & freeze |

---

## Bước 1 — Tải & dựng 24 gói gán nhãn cục bộ

```bash
python -m scripts.annotation.build_corpus_24 --write-aggregate-report reports/corpus_24_readiness.json
```

Lệnh này tạo thư mục cục bộ `data/corpus-24/` (đã nằm trong `.gitignore`, không commit raw text lên Git) gồm:
- `processed/<split>/<sample_key>.json`: 24 `DocumentRecordV1` đã kiểm chứng schema & 0% split leakage.
- `annotation_packets/<split>/<sample_key>/reading_guide.md`: bảng KQKD/CĐKT/LCTT rút gọn kèm `cell_id` và danh sách câu kèm `sentence_id`.
- `annotation_packets/<split>/<sample_key>/annotation_template.json` (hoặc `annotator_a.json` & `annotator_b.json` cho Validation/Test).

---

## Bước 2 — Gán nhãn & tự kiểm chứng từng mẫu

Sau khi điền đủ `gold_extractive_ids` (gồm ít nhất 1 `sentence_id` cho TV2 + các `cell_id` bảng), `facts` (dùng chuỗi `Decimal`, không `float`), và `gold_summary` (4 mục, 250–400 từ), chạy kiểm tra tự động qua TV4 Verifier:

```bash
python -m scripts.annotation.validate_annotations \
  --root data/corpus-24 \
  --annotation annotations/reviewed/FPT_2024_annual_consolidated.json \
  --require-reviewed
```

Mẫu chỉ đạt chuẩn khi `valid: true`, `word_count` trong `[250, 400]`, mọi `gold_extractive_ids` tồn tại trong tài liệu gốc và `verifier_status: "VERIFIED"`.

---

## Bước 3 & 4 — Đối chiếu mù đôi & Đóng băng Validation/Test (TV4)

Với 4 mẫu Validation và 4 mẫu Test, TV4 dùng `src/evaluation/adjudicator.py` để so sánh `annotator_a.json` và `annotator_b.json`, tính Cohen's Kappa, chốt bản cuối (`annotation_status = "adjudicated"` / `"frozen"`) và khóa SHA-256 manifest.

---

## Bước 5 — Xuất dữ liệu train cho TV2 (BiLSTM) & TV3 (BARTpho)

```bash
python -m scripts.annotation.export_model_datasets \
  --root data/corpus-24 \
  --annotations-dir annotations/reviewed \
  --output-dir data/corpus-24/exports
```

Đầu ra:
- `data/corpus-24/exports/tv2_extractor_manifest.json`: Đã kiểm tra trực tiếp bằng `load_training_data()` của TV2; TV2 có thể train ngay bằng:
  ```bash
  python -m src.models.extractor train --manifest data/corpus-24/exports/tv2_extractor_manifest.json --config configs/extractor/train_colab.json --output-dir artifacts/tv2_run1
  ```
- `data/corpus-24/exports/tv3_generator_{train,validation,test}.jsonl`: Chứa cả `gold_evidence_bundle`, `baseline_evidence_bundle` (`lead-k`), `facts` và `gold_summary` để TV3 fine-tune BARTpho và chạy ablation.
