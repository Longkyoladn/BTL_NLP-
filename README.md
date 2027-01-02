# BTL_NLP- — FinBrief: Tóm tắt Báo cáo Tài chính Tiếng Việt V2

> **Demo nhanh trên máy cục bộ:** Xem [HUONG_DAN_WEB.md](HUONG_DAN_WEB.md) để mở ứng dụng **FinBrief (Streamlit)** với 30 kết quả M3 đã lưu, đối chiếu số liệu theo mã ô nguồn, bảng so sánh M0–M5, tải lên PDF/JSON và xuất báo cáo. Trên Windows đã cài môi trường, nhấp đúp `Mo_FinBrief.cmd`.

Hệ thống tóm tắt báo cáo tài chính doanh nghiệp phi tài chính tiếng Việt thuộc rổ **VN100/HOSE** theo kiến trúc **2 giai đoạn gọn nhẹ**, kết hợp tầng kiểm thử chẩn đoán trung gian và cổng kiểm chứng tính trung thực số liệu bằng số học chính xác `Decimal`:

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
[TV5] Pipeline Integration, Batch Experiment Runner M0–M5 / M4, CI & FinBrief Web Demo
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

## 2. Kết quả thực nghiệm (Frozen Gold Test — 30 báo cáo)

| Mô hình | Mô tả | ROUGE-L | BERTScore F1 | Khớp số liệu | Đạt kiểm chứng | Độ trễ TB (giây) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M0** | Cắt đầu (Truncate) + BARTpho | 24,52% | 74,61% | 0,22% | 0,00% (0/30) | 11,14 |
| **M1** | Lead-K + BARTpho | 28,30% | 76,12% | 100,00% | 93,33% (28/30) | 14,94 |
| **M2** | TextRank + BARTpho | 28,27% | 76,15% | 100,00% | 93,33% (28/30) | 15,24 |
| **M3** | **BiLSTM-Attention + BARTpho** | **28,35%** | **76,22%** | **100,00%** | **93,33% (28/30)** | **17,36** |
| **M4** | M3 + Verifier Retry (tối đa 1 lần) | 28,35% | 76,22% | 100,00% | 93,33% (28/30) | 17,74 |
| **M5** | Oracle Evidence (chẩn đoán trần trên) | 19,65% | 49,39% | 97,64% | 36,67% (11/30) | 8,15 |

- **M3 và M4** đều đạt `100%` độ chính xác số liệu (`696/696` mệnh đề khớp bằng chứng gốc) và `28/30` báo cáo vượt qua cổng kiểm chứng. Hai báo cáo bị từ chối an toàn là **DHC 2022** và **DHC 2023** do bản sinh dài `248 từ` (dưới ngưỡng cứng `250 từ`).

---

## 3. Ứng dụng Web Demo (FinBrief — Streamlit)

Bản demo chạy hoàn toàn trên CPU, không yêu cầu GPU hay trọng số mô hình để trình diễn các tính năng cốt lõi: xem 30 kết quả **M3** đã lưu, đối chiếu số liệu tới từng mã ô nguồn (trang/bảng/hàng/cột), chế độ đọc **Đầy đủ / Rút gọn**, bảng **So sánh mô hình M0–M5**, tải báo cáo (`.html`, `.txt`, `.json`) và tải lên PDF/JSON để **Trích câu nhanh**.

```powershell
# Tạo môi trường ảo và cài nhóm phụ thuộc web (Python >= 3.11)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"

# Khởi chạy ứng dụng tại http://127.0.0.1:8501
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

- Trên **macOS/Linux**, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.
- Trên **Windows**, sau lần cài đầu tiên có thể nhấp đúp [Mo_FinBrief.cmd](Mo_FinBrief.cmd) để mở nhanh.
- Hướng dẫn chi tiết kịch bản trình diễn và tùy chọn chạy BARTpho cục bộ xem tại [HUONG_DAN_WEB.md](HUONG_DAN_WEB.md).

---

## 4. Cài đặt môi trường đầy đủ (Pipeline & Thực nghiệm)

Yêu cầu **Python ≥ 3.11**; pipeline CI chạy trên **Python 3.12**.

```bash
# Cài PyTorch bản CPU — bỏ qua nếu dùng máy có CUDA GPU
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch

# Cài toàn bộ dependency phát triển, kiểm thử & web demo
pip install -e ".[web,tv1,tv3,tv4,dev]"
```

Các nhóm optional dependency trong [pyproject.toml](pyproject.toml):
- `web`: `streamlit>=1.57,<2`, `pdfplumber>=0.11,<0.12`
- `tv1`: `pdfplumber`
- `tv2`: `torch`
- `tv3`: `torch`, `transformers`, `sentencepiece`
- `tv4`: `pydantic`
- `dev`: `pytest`, `pytest-cov`, `ruff`, `mypy`

---

## 5. Chạy nhanh & Tái lập

### 5.1. Kiểm thử & kiểm định CI cục bộ
```bash
# Lint, format & static type check khớp .github/workflows/ci.yml
ruff check schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation scripts/tv3 scripts/tv5 tests
ruff format --check schemas src/pipeline src/models/generator scripts/tv3 scripts/tv5
mypy schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation

# Chạy toàn bộ unit, contract, integration & Streamlit demo tests
pytest -v
```

### 5.2. Chạy pipeline end-to-end cho 1 báo cáo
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

### 5.3. Chạy batch ma trận thực nghiệm M0–M5 / M4 trên 30 Frozen Gold Test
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

Để chạy nhiều cấu hình M0–M5 trong một lượt trên GPU (Google Colab), xem thêm notebook [scripts/colab_gold30_experiments.ipynb](scripts/colab_gold30_experiments.ipynb) hoặc truyền `--matrix-config path/to/matrix.json`.

---

## 6. Cấu trúc thư mục & Tài liệu dự án

```text
.
├── streamlit_app.py             # Ứng dụng web demo FinBrief (Streamlit)
├── Mo_FinBrief.cmd              # Script mở nhanh FinBrief trên Windows
├── HUONG_DAN_WEB.md             # Hướng dẫn cài đặt và kịch bản demo 2 phút
├── schemas/                     # Hợp đồng dữ liệu Pydantic (DocumentRecordV1, EvidenceBundleV1, ...)
├── src/
│   ├── preprocess/              # [TV1] Đọc PDF/OCR, chuẩn hóa & bóc bảng Decimal
│   ├── models/extractor/        # [TV2] Lead-K, TextRank, BiLSTM-Attention & fact sheet
│   ├── models/generator/        # [TV3] BARTpho Hybrid V4 (slot filling + structured output)
│   ├── verifier/                # [TV4] Bộ kiểm chứng số học Decimal
│   ├── evaluation/              # [TV4] ROUGE, BERTScore & 4 Diagnostic Probes (P1–P4)
│   ├── pipeline/                # [TV5] Điều phối end-to-end & cơ chế retry M4
│   └── web/                     # Dịch vụ suy luận cục bộ, xuất HTML/TXT/JSON & CSS cho FinBrief
├── scripts/                     # Script tạo dữ liệu, chạy ma trận M0–M5 & Colab notebook
├── tests/                       # Unit, contract, integration & Streamlit AppTest
├── docs/                        # Tài liệu thiết kế, dữ liệu, mô hình & đánh giá (xem docs/README.md)
├── reports/                     # Manifest khóa SHA-256 và cổng kiểm duyệt TV1/TV4
├── Overleaf_NLP_Project/        # Mã nguồn LaTeX báo cáo khoa học hoàn chỉnh (main.tex, appendix.tex)
└── presentations/               # Slide thuyết trình (BTL-NLP-cinematic.html) & kịch bản thuyết trình
```

- **Chỉ mục tài liệu kỹ thuật:** [docs/README.md](docs/README.md)
- **Báo cáo khoa học (LaTeX/Overleaf):** [Overleaf_NLP_Project/main.tex](Overleaf_NLP_Project/main.tex)
- **Slide & Lời thuyết trình:** [presentations/BTL-NLP-cinematic.html](presentations/BTL-NLP-cinematic.html), [presentations/Loi-thuyet-trinh.md](presentations/Loi-thuyet-trinh.md)
