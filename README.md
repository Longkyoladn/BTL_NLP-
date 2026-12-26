# BTL_NLP- — Tóm tắt Báo cáo Tài chính Tiếng Việt V2

Hệ thống tóm tắt báo cáo tài chính doanh nghiệp phi tài chính tiếng Việt thuộc rổ VN100/HOSE theo kiến trúc **2 giai đoạn gọn nhẹ**, kết hợp tầng kiểm thử chẩn đoán trung gian và cổng kiểm chứng tính trung thực số liệu bằng số học chính xác `Decimal`:

```text
BCTC kiểm toán — PDF / OCR Text + HTML Tables từ ViFinQA / TiniX
    │
    ▼
[TV1] Tiền xử lý + Bóc bảng Decimal + Metadata mục BCTC + Provenance
    │   ──▶ DocumentRecordV1
    ▼
[TV2] Extractor: Lead-k / TextRank / BiLSTM-Attention + 18 Structural Features
    │   ──▶ EvidenceBundleV1 — ngân sách cứng <= 1.024 token vinai/bartpho-syllable
    │
    ├──▶ [TV4] 4 Diagnostic Probes: P1 Fact/Sent Recall, P2 Lỗi A/B/C,
    │                               P3 Noise Robustness, P4 Perturbation Check
    ▼
[TV3] BARTpho Generator — fine-tuned, đúng 4 mục cố định, 250–400 từ
    │   ──▶ SummaryDraftV1
    ▼
[TV4] Numerical Verifier dùng Decimal, không dùng float + Evaluation Harness
    │   ──▶ VerifiedSummaryV1 / REJECTED — tối đa 1 lần retry có feedback
    ▼
[TV5] Pipeline Integration, Batch Experiment Runner M0–M5 / M4, CI & Release
```

---

## 1. Dữ liệu & Trạng thái Dự án

- **Chống rò rỉ công ty tuyệt đối — `0%` company overlap:** chia hoàn toàn theo `company_id` trên tập doanh nghiệp phi tài chính VN100, đã loại ngân hàng, chứng khoán và bảo hiểm.
- **Quy mô chính thức gói mở rộng `tv1-v2-fe90287adcf47561-expanded`:**
  - **Train:** `205` báo cáo từ `54` công ty — Verified Silver đạt `100% VERIFIED`, AI audit 15% đạt `32/32 PASS`.
  - **Validation:** `32` báo cáo từ `7` công ty — Reviewed đạt `100% VERIFIED`.
  - **Frozen Gold Test:** `30` báo cáo từ `10` công ty × `3` năm — `100% VERIFIED`, đã khóa SHA-256 tại [reports/tv4/frozen_test_v2_manifest.json](reports/tv4/frozen_test_v2_manifest.json). Tập đáp án gốc được giữ kín ngoài Git để tránh rò rỉ dữ liệu khi huấn luyện.
- **Đầu ra bắt buộc:** Độ dài **250–400 từ**, đủ và đúng thứ tự **4 mục**: `business_results`, `financial_position_and_cash_flow`, `main_drivers` — ghi rõ `"chưa có giải trình trong tài liệu nguồn"` khi nguồn không có công văn hay thuyết minh giải trình — và `risks_and_watch_items`.

---

## 2. Cài đặt môi trường

Yêu cầu **Python ≥ 3.11**; pipeline CI chạy trên **Python 3.12**.

```bash
# Cài PyTorch bản CPU — bỏ qua nếu dùng máy có CUDA GPU
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch

# Cài toàn bộ dependency phát triển & kiểm thử
pip install -e ".[tv1,tv3,tv4,dev]"
```

Các nhóm optional dependency trong [pyproject.toml](pyproject.toml) gồm `tv1` cho `pdfplumber`, `tv2` cho `torch`, `tv3` cho `torch`/`transformers`/`sentencepiece`, `tv4` cho `pydantic`, và `dev` cho `pytest`/`ruff`/`mypy`.

---

## 3. Chạy nhanh & Tái lập

### 3.1. Kiểm thử & kiểm định CI cục bộ
```bash
# Lint, format & static type check khớp .github/workflows/ci.yml
ruff check schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation scripts/tv5 tests
ruff format --check schemas src/pipeline src/models/generator scripts/tv5
mypy schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation

# Chạy toàn bộ unit, contract và integration tests
pytest -v
```

### 3.2. Chạy pipeline end-to-end cho 1 báo cáo
```bash
# Smoke test nhanh trên CPU với golden sample, mock generator và Verifier
python -m src.pipeline --demo --strict-verified

# Chạy với checkpoint thật BiLSTM của TV2, BARTpho của TV3 và Verifier 1-Retry M4
python -m src.pipeline \
  --input path/to/document_record_v1.json \
  --extractor bilstm \
  --extractor-checkpoint path/to/bilstm_best.ckpt \
  --extractor-tokenizer vinai/bartpho-syllable \
  --section-bonus 0.10 \
  --fact-policy canonical_fact_sheet \
  --top-k 15 \
  --token-budget 1024 \
  --generator bartpho \
  --generator-config path/to/bartpho_config.json \
  --max-retries 1 \
  --strict-verified
```

### 3.3. Chạy batch ma trận thực nghiệm M0–M5 / M4 trên 30 Frozen Gold Test
```bash
# Smoke test batch runner trên CPU, sinh ablation_metrics.json và tv5_batch_summary.md
python -m scripts.tv5.run_experiment_matrix --demo --output-dir artifacts/tv5-demo

# Chạy M4 thực nghiệm thật trên 30 Gold Test, tái sử dụng đúng bundle và draft M3b
python -m scripts.tv5.run_experiment_matrix \
  --docs-dir data/received-v2/test-inputs/processed/test \
  --gold-dir data/gold-test-30 \
  --frozen-manifest reports/tv4/frozen_test_v2_manifest.json \
  --config-name M4 \
  --bundles-dir path/to/tv2_m3b_test_bundles \
  --initial-drafts-dir path/to/tv3_m3b_test_drafts \
  --generator bartpho \
  --generator-config path/to/tv3_bartpho_m3b_config.json \
  --max-retries 1 \
  --output-dir artifacts/m4-gold-test-30

# Xuất báo cáo chính thức TV4 Bảng 1 M0–M5 từ file ablation_metrics.json của TV5
python -m scripts.tv4.run_tv4_experiments \
  --ablation-json artifacts/m4-gold-test-30/ablation_metrics.json \
  --output-dir reports/tv4
```

Để chạy nhiều cấu hình M0–M5 trong một lượt, truyền thêm `--matrix-config path/to/matrix.json` chứa danh sách `ExperimentRunSpec`.

---

## 4. Cấu trúc thư mục & Phân công sở hữu

Phân quyền review tự động được khai báo tại [.github/CODEOWNERS](.github/CODEOWNERS):

| Thư mục / Thành phần | Phụ trách | Vai trò |
|---|---|---|
| `src/data/`, `src/preprocess/`, `configs/data/`, `scripts/tv1/`, `reports/tv1/` | **TV1 — Sơn** · `@NguyenSyTruongSon` | Dữ liệu Corpus V2, bóc bảng `Decimal`, chuẩn hóa văn bản & xuất gói `train/val/test` |
| `src/models/extractor/`, `configs/extractor/`, `docs/tv2/` | **TV2 — Bảo** | Greedy Oracle, `BiLSTM-Attention + 18 Structural Features` cho `M3a/M3b`, xuất `EvidenceBundleV1` |
| `src/models/generator/`, `configs/generator/`, `docs/tv3/` | **TV3 — Nam** · `@Nam1115` | Compact renderer 1.024 token, fine-tune & inference `vinai/bartpho-syllable` cho `M0–M5` |
| `src/verifier/`, `src/evaluation/`, `scripts/tv4/`, `reports/tv4/` | **TV4 — Hoàng** · `@Perfect-Kopiko` | Numerical Verifier `Decimal`, 4 Diagnostic Probes `P1–P4`, Adjudicator & Blind Human Eval |
| `schemas/`, `src/pipeline/`, `scripts/annotation/`, `scripts/tv5/`, `.github/` | **TV5 — Long** · `@Longkyoladn` | Hợp đồng V1 dùng chung, tích hợp pipeline end-to-end, batch runner `M0–M5/M4`, CI & Release |

---

## 5. Danh mục tài liệu dự án

- **Điều phối & Kế hoạch:**
  - [Kế hoạch dự án & phân công 5 thành viên V2](docs/PHAN_CONG_CONG_VIEC.md)
  - [Kế hoạch thực nghiệm M0–M5 & 4 Diagnostic Probes V2](docs/KE_HOACH_THUC_NGHIEM_V2.md)
  - [Hồ sơ bàn giao công việc theo từng thành viên](docs/ban_giao/README.md)
  - [Quy chuẩn đóng góp, nhánh Git & PR](CONTRIBUTING.md)
- **Gán nhãn, Kiểm định & Đánh giá:**
  - [Hướng dẫn gán nhãn chuẩn — Annotation Guideline](docs/ANNOTATION_GUIDELINE.md)
  - [Bảng phân công 30 Gold Test V2](docs/GOLD_TEST_ASSIGNMENT.md)
  - [Kịch bản dựng & kiểm định gói gán nhãn](docs/ANNOTATION_PLAYBOOK.md)
  - [Hướng dẫn chấm mù đánh giá người — Blind Human Eval](docs/BLIND_HUMAN_EVAL_GUIDE.md)
  - [Manifest đóng băng SHA-256 30 Gold Test V2](reports/tv4/frozen_test_v2_manifest.json)
- **Tài liệu chuyên sâu từng module:**
  - [TV1 — Dữ liệu & Tiền xử lý](docs/tv1/README.md) · [Bàn giao gói mở rộng V2 205/32](docs/tv1/RELEASE_HANDOFF_V2.md)
  - [TV2 — BiLSTM-Attention Extractor](docs/tv2/README.md) · [Báo cáo học thuật RQ1](docs/tv2/BAO_CAO_RQ1_TV2.md) · [Báo cáo tối ưu N08](docs/tv2/N08_OPTIMIZATION.md)
  - [TV3 — BARTpho cơ bản và tích hợp](docs/tv3/README.md)
