# Kịch bản triển khai dữ liệu & gán nhãn (v2 Playbook)

Tài liệu này hướng dẫn chạy từng bước từ dựng gói dữ liệu sạch đến lọc Silver Train, kiểm chứng Gold Test và xuất dữ liệu huấn luyện cho **TV2 (`BiLSTM-Attention`)** và **TV3 (`BARTpho`)** theo [PHAN_CONG_CONG_VIEC.md](PHAN_CONG_CONG_VIEC.md), [KE_HOACH_THUC_NGHIEM_V2.md](KE_HOACH_THUC_NGHIEM_V2.md) và [ANNOTATION_GUIDELINE.md](ANNOTATION_GUIDELINE.md).

---

## 1. Quy mô & Phân chia dữ liệu (khóa tuyệt đối theo `company_id`, 0% rò rỉ)

| Bộ dữ liệu | Manifest | Quy mô | Mục đích |
|---|---|---|---|
| **Corpus v2 *(mục tiêu chính)*** | `configs/data/corpus_v2_manifest.json` *(TV1 bàn giao Ngày 1–2)* | **200–300 Train** (Verified Silver) / **~30 Val** (Human-reviewed) / **30–50 Test** (100% Gold double-blind) | Huấn luyện & đánh giá chính thức ma trận **M0 → M5** và **4 Diagnostic Probes** |
| **Corpus-24 *(mẫu thử kỹ thuật v1)*** | `configs/data/corpus_24_manifest.json` *(đã sẵn sàng trên `main`)* | 16 Train / 4 Val / 4 Test | Dùng làm smoke dataset kiểm thử luồng `build → validate → export` trước khi chạy trên Corpus v2 |

---

## 2. Bước 1 — Tải & dựng gói dữ liệu cục bộ

Với tập mẫu thử `corpus-24` (hoặc thay `--manifest` bằng `configs/data/corpus_v2_manifest.json` khi TV1 bàn giao v2):

```bash
python -m scripts.annotation.build_corpus_24 \
  --manifest configs/data/corpus_24_manifest.json \
  --output-root data/corpus-24 \
  --write-aggregate-report reports/corpus_24_readiness.json
```

Lệnh này tạo thư mục cục bộ trong `data/` (đã nằm trong `.gitignore`, **không commit raw text lên Git**) gồm:
- `processed/<split>/<sample_key>.json`: các `DocumentRecordV1` đã kiểm chứng schema & 0% split leakage.
- `annotation_packets/<split>/<sample_key>/reading_guide.md`: bảng KQKD/CĐKT/LCTT rút gọn kèm `cell_id` và danh sách câu kèm `sentence_id`.
- `annotation_packets/<split>/<sample_key>/annotation_template.json` (hoặc `annotator_a.json` & `annotator_b.json` cho Validation/Test).

---

## 3. Bước 2 — Tạo & lọc Silver Train + Gán nhãn Gold Test

1. **Tập Train (200–300 mẫu — Verified Silver):**
   - Tạo nhãn extractive bằng **Greedy Oracle Extractive Labeling** (TV2).
   - Sinh bản nháp `gold_summary` chỉ dựa trên Structured Fact Sheet (`Decimal`) + thuyết minh, sau đó chạy kiểm định cứng qua TV4 Verifier (chỉ nhận mẫu `valid: true` và `verifier_status: "VERIFIED"`).
   - Audit thủ công ngẫu nhiên 15–20% tập Silver Train để ghi nhận tỷ lệ nhiễu vào báo cáo.
2. **Tập Gold Test (≥30 mẫu — 100% người duyệt độc lập):**
   - Mỗi thành viên trong nhóm 5 người gán nhãn chính **6 báo cáo** và kiểm tra chéo **6 báo cáo** theo [ANNOTATION_GUIDELINE.md](ANNOTATION_GUIDELINE.md).

Lệnh kiểm tra tự động từng mẫu nhãn qua TV4 Verifier:

```bash
python -m scripts.annotation.validate_annotations \
  --root data/corpus-v2 \
  --annotation annotations/reviewed/<SAMPLE_KEY>.json \
  --require-reviewed
```

Mẫu chỉ đạt chuẩn khi `valid: true`, `word_count` nằm trong `[250, 400]`, mọi `gold_extractive_ids` tồn tại trong tài liệu gốc và `verifier_status: "VERIFIED"`.

---

## 4. Bước 3 — Đối chiếu mù đôi & Đóng băng tập Gold Test (TV4)

Với toàn bộ mẫu Validation và Gold Test, TV4 dùng `src/evaluation/adjudicator.py` để:
1. So sánh diff giữa `annotator_a.json` và `annotator_b.json` (`diff_annotations`).
2. Tính độ đồng thuận Cohen's Kappa (`compute_cohens_kappa`).
3. Phân xử bất đồng trên tài liệu gốc (`resolve_adjudication`), chốt `annotation_status = "frozen_test"` và khóa manifest SHA-256 (`freeze_test_manifest`).

---

## 5. Bước 4 — Xuất dữ liệu train/eval cho TV2 (`BiLSTM`) & TV3 (`BARTpho`)

```bash
python -m scripts.annotation.export_model_datasets \
  --root data/corpus-v2 \
  --annotations-dir annotations/reviewed \
  --output-dir data/corpus-v2/exports
```

Đầu ra:
- `data/corpus-v2/exports/tv2_extractor_manifest.json`: Đã kiểm tra tương thích trực tiếp bằng `load_training_data()` của TV2; TV2 chạy train ngay bằng:
  ```bash
  python -m src.models.extractor train \
    --manifest data/corpus-v2/exports/tv2_extractor_manifest.json \
    --config configs/extractor/train_colab.json \
    --output-dir artifacts/tv2_run1
  ```
- `data/corpus-v2/exports/tv3_generator_{train,validation,test}.jsonl`: Chứa `gold_evidence_bundle` (M5), `baseline_evidence_bundle` (M1), `facts` và `gold_summary` để TV3 chuẩn bị và chạy 5 lượt fine-tune đối chứng **M0, M1, M2, M3, M5**.
