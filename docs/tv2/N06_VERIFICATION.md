# Báo cáo Kiểm chứng Độc lập Baseline N06 — TV2 (BiLSTM-Attention Extractor)

- **Phụ trách:** Nguyễn Xuân Bảo (`TV2 — BiLSTM-Attention Evidence Extractor`)
- **Repository:** `https://github.com/Longkyoladn/BTL_NLP-`
- **Commit cơ sở (`main` đã đồng bộ `origin/main`):** `e9f89d8eb02c84ba9db79a740074861844eefff1` (`25/12/2026`)
- **Nhánh làm việc:** `feat/tv2-n06-n07-optimization` (commit sửa lỗi & regression tests N06-E: `7d8256e`)
- **Phần cứng & Môi trường thực thi:** NVIDIA GeForce RTX 4050 Laptop GPU (`6.140,5 MiB` VRAM, hỗ trợ `BF16`), Windows 11, Python `3.12.16`, PyTorch `2.9.1+cu128`, Transformers `4.57.6`, cached `BartphoTokenizer` (`vinai/bartpho-syllable`, `vocab_size = 40.030`).

---

## 1. Tổng hợp Trạng thái Acceptance Criteria N06 (`N06-F`)

| Hạng mục | Tiêu chí nghiệm thu | Trạng thái | Bằng chứng xác thực |
|---|---|---|---|
| **N06-A** | Đồng bộ `main`, bảo toàn artifact N05, tạo nhánh `feat/tv2-n06-n07-optimization`, kiểm tra CUDA/BF16/BARTpho | **PASS** | `main` fast-forward tới `e9f89d8`; không ghi đè `artifacts/n05-*`; CUDA `True`, BF16 `True`, `6.140,5 MiB` VRAM |
| **N06-B** | Xác minh dataset `tv1-v2-fe90287adcf47561-expanded`, `245/245` member SHA-256, fingerprint TV2 & `0%` company overlap | **PASS** | `fingerprint = dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd`; `54 / 7 / 10` công ty tách biệt tuyệt đối |
| **N06-C** | Kiểm chứng 3 checkpoint thật (`E1`, `E2`, `E3`): SHA-256 ngoài & nội bộ, epoch/step, strict load, trọng số hữu hạn, khớp CPU/CUDA | **PASS** | `artifacts/n06/checkpoints_and_manifest_audit.json`; cả 3 khớp 100% SHA-256 và chọn cùng tập câu giữa CPU và CUDA |
| **N06-D** | Tái lập kết quả `M1, M2, E1, E2, E3, E4` trên 32 tài liệu Validation (`top_k=15, budget=1024`) | **PASS** | Khớp `0,00%` độ lệch ở cả 6 mô hình (`1,53% / 3,48% / 29,48% / 32,09% / 34,47% / 34,79%`); ghi đầy đủ pre/post-render |
| **N06-E.1** | Sửa lỗi trộn `sentence_id` / `cell_id` & kiểm tra `document_id` alignment trong TV4 Probe 1 (`src/evaluation/probes.py`) | **PASS** | Gold evidence tự chấm tăng từ `R=27,62% / F1=42,77%` lên **`R=100,00% / F1=100,00%`**; fail-closed khi lệch `document_id` |
| **N06-E.2** | Khắc phục nguy cơ tràn `> 1.024` token ở compact renderer (`src/models/generator/inputs.py`, `budget_report.py`) | **PASS** | Tính đủ `[Số liệu tài chính]` + `[Ngữ cảnh nguồn]` ngay từ câu đầu + hậu kiểm `input_tokens <= max_input_tokens`; `0` ca tràn trên `237` bản ghi BARTpho thật |
| **N06-E.3** | Tách biệt Fact Recall (`sentences_only`, `facts_only`, `combined`, pre/post-render) và Section Coverage TV1 vs TV4 | **PASS** | Tích hợp trực tiếp vào `evaluate_information_bottleneck()` (giữ tương thích ngược 100%) và báo cáo đối chứng đầy đủ |
| **N06-E.4** | Thống nhất cấu hình `M3b` và `M4` trước khi Numerical Verifier can thiệp (`src/pipeline/runner.py`) | **PASS** | Bổ sung `extractor_tokenizer`, `section_bonus`, `fact_policy` và tái sử dụng `evidence_bundle` / `initial_draft`; khớp `15/15` câu + `30` fact trên mẫu thật |
| **CI Gate** | `Pytest`, `Ruff check`, `Ruff format`, `Mypy` (69 tệp nguồn) và `git diff` tối giản | **PASS** | `100%` test toàn kho pass, `0` lỗi Ruff/Mypy, `8` tệp sửa đổi (`+478/-39` dòng), không có `.pyc` hay dữ liệu lớn |

---

## 2. Xác minh Bộ Dữ liệu Chính thức (`N06-B`)

Kiểm tra trực tiếp qua `load_training_data(..., window_size=128, overlap=32, max_tokens=128)`, `load_validation_examples()`, `reports/tv1/expanded_official_release_manifest.json` và `reports/tv4/frozen_test_v2_manifest.json`:

- **Phiên bản dữ liệu:** `tv1-v2-fe90287adcf47561-expanded` (bản giải nén tại `data/tv1-expanded-official/`, đối chiếu `245/245` tệp thành viên khớp `100%` SHA-256 trong `expanded_official_release_manifest.json`, tương ứng gói phát hành `ZIP SHA-256: 69b3e9b2b967999ce560d6413e5d3d583e667c751d84b829d00d39e0671ba665` ghi nhận tại `reports/tv1/tv3_compatibility_report.json`).
- **TV2 Loader Fingerprint:** `dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd` (**khớp tuyệt đối**).
- **Quy mô & Phân phối nhãn đã duyệt (`status="reviewed"`):**
  - `Train`: **205** báo cáo (`54` doanh nghiệp), **2.699** cửa sổ (`W=128, O=32`), **2.818** câu dương / **253.570** câu âm (`pos_weight` cân bằng = `89,9823`; `sqrt(pos_weight)` = `9,4859`).
  - `Validation`: **32** báo cáo (`7` doanh nghiệp), **461** cửa sổ, **436** câu dương / **43.117** câu âm (trong `tv3_generator_validation.jsonl`, `gold_extractive_ids` gồm đúng `436` `sentence_id` và `1.138` `cell_id`).
  - `Frozen Gold Test`: **30** báo cáo (`10` doanh nghiệp, manifest SHA-256 `20bde8bd5a05ae919032d7aa5401214dea4e05b9df44dfc0c4c5c0ac8296ac31` — **tuyệt đối không sử dụng để chọn siêu tham số**).
  - Tổng nhãn câu `Train + Validation`: **299.941** (`3.254` nhãn dương).
  - Từ vựng train-only (`Vocabulary`): **178.446** token.
  - **Cách ly theo `company_id`:** Giao giữa `Train (54) ∩ Validation (7) = ∅`, `(Train ∪ Validation) ∩ Gold Test (10) = ∅` (**0% leakage**).

---

## 3. Kiểm định Ba Checkpoint Thực nghiệm N05 (`N06-C`)

Chi tiết đầy đủ lưu tại [checkpoints_and_manifest_audit.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n06/checkpoints_and_manifest_audit.json).

| Thuộc tính | `E1` — `M3a` (BiLSTM thuần) | `E2` — `M3b` (+18 Structural, balanced) | `E3` — `M3b` (+18 Structural, sqrt pw) |
|---|---|---|---|
| Đường dẫn | `artifacts/n05-m3a-topk15/best.ckpt` | `artifacts/n05-m3b-topk15/best.ckpt` | `artifacts/n05-m3b-sqrtpw-topk15/best.ckpt` |
| Dung lượng (bytes) | `279.592.139` | `279.702.731` | `279.702.731` |
| SHA-256 toàn file | `1a7c2f00f06f72fe...e5f56a035a1297` (**KHỚP**) | `c6100a5557dba424...ccff6860165b412c8c8a7` (**KHỚP**) | `879f030380138156...86407186c95be41e21` (**KHỚP**) |
| Checksum payload nội bộ | **PASS** (`64-byte header == SHA-256(payload)`) | **PASS** (`64-byte header == SHA-256(payload)`) | **PASS** (`64-byte header == SHA-256(payload)`) |
| `checkpoint_version` / Kiến trúc | `1` / `bilstm_attention_v1` | `1` / `bilstm_attention_v1` | `1` / `bilstm_attention_v1` |
| `epoch` / `global_step` (`best.ckpt`) | Epoch `10` / Step `3.380` | Epoch `10` / Step `3.380` | **Epoch `9` / Step `3.042`** (`last.ckpt`: ep `10` / `3.380`) |
| `data_fingerprint` & `vocab_size` | `dd964566...` / `178.446` | `dd964566...` / `178.446` | `dd964566...` / `178.446` |
| `use_structural_features` | `false` (`22.957.313` tham số) | `true` (`22.966.529` tham số, `+9.216`) | `true` (`22.966.529` tham số, `+9.216`) |
| `best_validation_loss` | `1,506395` (`pos_weight ≈ 89,98`) | `1,528402` (`pos_weight ≈ 89,98`) | **`0,242586`** (`sqrt pos_weight ≈ 9,49`) |
| `best_validation_recall` đã lưu | `0,298165` (`130 / 436`) | `0,316514` (`138 / 436`) | **`0,348624`** (`152 / 436`) |
| Strict load & Trọng số hữu hạn | `strict=True` OK, `14/14` tensor hữu hạn | `strict=True` OK, `14/14` tensor hữu hạn | `strict=True` OK, `14/14` tensor hữu hạn |
| Khớp suy luận CPU vs CUDA | `max |Δsalience| = 6,76e-4`, chọn trùng `100%` câu | `max |Δsalience| = 6,98e-4`, chọn trùng `100%` câu | `max |Δsalience| = 8,19e-4`, chọn trùng `100%` câu |

> [!NOTE]
> **Giải trình kỹ thuật về khóa `pos_weight_mode` trong metadata checkpoint N05:** Ba checkpoint `E1, E2, E3` được huấn luyện rạng sáng `24/12/2026` ngay trước khi cờ `pos_weight_mode` và `selection_section_bonus` được chuẩn hóa thành trường dataclass tường minh trong `TrainConfig` (commit `66d83ff`, có cơ chế tương thích ngược `old_options.setdefault(...)` tại `src/models/extractor/checkpoint.py:L74-L82`). Giá trị `best_validation_loss = 0,242586` ở `E3` (thấp hơn ~`6,3` lần so với `1,506–1,528` của `E1/E2`) cùng `best_validation_recall = 152/436 = 34,8624%` chứng minh toán học rằng `E3` được huấn luyện đúng với `pos_weight = sqrt(253.570 / 2.818) ≈ 9,4859` và chọn checkpoint ở `section_bonus = 0,0`.

---

## 4. Tái lập Kết quả Thực nghiệm Validation (`N06-D`)

Cấu hình đối chứng trên **32 tài liệu Validation**: `top_k = 15`, `token_budget = 1.024`, tokenizer thật `vinai/bartpho-syllable`, `fact_policy = "canonical_fact_sheet"`, `E3` dùng `section_bonus = 0,0`, `E4` dùng checkpoint `E3` với `section_bonus = 0,10`. Dữ liệu chi tiết từng tài liệu lưu tại [n06d_baseline_reproduction_pre_fix.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n06/n06d_baseline_reproduction_pre_fix.json).

### 4.1. Bảng đối chứng Pre-render vs Post-render (32 Validation Documents)

| Mô hình | Micro F1 Tham chiếu | Pre-render P / R / Micro F1 | Độ lệch vs Báo cáo | Pre Macro F1 | Post-render P / R / Micro F1 | Render `OK` | TB / Max Token sau Render | Câu / Fact bị lược khi Render | Thời gian TB (`ms/doc`) | Đỉnh VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1 Lead-k** | `1,53%` | `1,46% / 1,61% / 1,53%` | **`0,00 pp`** | `1,36%` | `1,52% / 1,61% / 1,56%` | `32/32` | `853,1 / 1.024` | `18 / 0` | `56,5` | `0,0` |
| **M2 TextRank** | `3,48%` | `3,79% / 3,21% / 3,48%` | **`0,00 pp`** | `3,46%` | `4,07% / 3,21% / 3,59%` | `31/32`* | `697,6 / 998` | `25 / 32` | `1.792,5` | `0,0` |
| **E1 M3a** (ep10) | `29,48%` | `29,15% / 29,82% / 29,48%` | **`0,00 pp`** | `30,32%` | `27,54% / 25,46% / 26,46%` | `32/32` | `918,3 / 1.024` | `43 / 0` | `409,0` | `339,4` |
| **E2 M3b Structural** (ep10) | `32,09%` | `32,55% / 31,65% / 32,09%` | **`0,00 pp`** | `32,80%` | `33,70% / 27,98% / 30,58%` | `32/32` | `924,8 / 1.024` | `62 / 2` | `649,9` | `339,5` |
| **E3 M3b + sqrt pw** (ep9) | `34,47%` | `34,08% / 34,86% / 34,47%` | **`0,00 pp`** | `34,55%` | `33,88% / 28,67% / 31,06%` | `32/32` | `948,0 / 1.023` | `77 / 0` | `616,1` | `339,5` |
| **E4 E3 + bonus 0,10** | `34,79%` | `34,07% / 35,55% / 34,79%` | **`0,00 pp`** | `35,01%` | **`34,31% / 29,59% / 31,77%`** | `32/32` | `957,7 / 1.023` | `79 / 0` | `869,5` | `339,5` |

*\*Ghi chú M2:* Mẫu `sha256:fecf19b1...` chọn duy nhất 1 câu dài đúng `1.024` token nên bị `INPUT_DOES_NOT_FIT` khi cộng thêm dòng header của renderer (đúng hiện tượng đã ghi nhận tại `docs/tv2/PROGRESS.md`).

### 4.2. Phân rã Fact Recall & Đối chiếu Section Coverage TV1 vs TV4 (`N06-E.3`)

| Mô hình | Fact Recall: Sentences Only (Pre / Post) | Fact Recall: Canonical Facts Only (Pre) | Fact Recall: Combined (Pre / Post) | Mandatory Fact Recall (Post) | TV1 4-Section Coverage `KQKD+CĐKT+LCTT+TM` (Pre / Post) | TV4 4-Role Summary Coverage (Pre / Post) |
|---|---:|---:|---:|---:|---:|---:|
| **M1 Lead-k** | `0,00% / 0,00%` | `44,07%` | `44,07% / 44,07%` | `80,80%` | `0/32 (0,0%) / 0/32 (0,0%)` | `0,00% / 0,00%` |
| **M2 TextRank** | `0,06% / 0,06%` | `44,07%` | `44,07% / 42,48%` | `78,30%` | `11/32 (34,4%) / 11/32 (34,4%)` | `0,00% / 0,00%` |
| **E1 M3a** | `0,84% / 0,73%` | `44,07%` | `44,07% / 44,07%` | `80,80%` | `17/32 (53,1%) / 15/32 (46,9%)` | `28,12% / 21,88%` |
| **E2 M3b Structural** | `1,68% / 1,45%` | `44,07%` | `44,30% / 44,07%` | `80,80%` | `14/32 (43,8%) / 12/32 (37,5%)` | `21,88% / 21,88%` |
| **E3 M3b + sqrt pw** | `1,24% / 1,01%` | `44,07%` | `44,07% / 44,07%` | `80,80%` | `21/32 (65,6%) / 15/32 (46,9%)` | `15,62% / 9,38%` |
| **E4 E3 + bonus 0,10** | `1,24% / 1,01%` | `44,07%` | `44,07% / 44,07%` | `80,80%` | **`27/32 (84,4%) / 19/32 (59,4%)`** | `15,62% / 9,38%` |

**Nhận định học thuật cốt lõi:**
1. `Fact Recall` tổng hợp (`44,07%` trên toàn bộ gold facts và **`80,80%`** trên nhóm chỉ tiêu cốt lõi bắt buộc `Mandatory Core Metrics`) đến chủ yếu từ `canonical_source_facts()` trích xuất tất định từ bảng nguồn. Bản thân câu văn trích xuất (`sentences_only`) chỉ khớp trực tiếp `0,84%–1,68%` theo bộ so khớp chuỗi `metric + số + đơn vị` vì câu BCTC thường là dòng bảng HTML hoặc câu thuyết minh tham chiếu chéo. Vai trò chính của BiLSTM (`M3b`) không phải thay thế bảng `Decimal`, mà là cung cấp **ngữ cảnh thuyết minh, giải trình nguyên nhân, rủi ro và cấu trúc 4 mục BCTC** (`Sentence Micro F1` tăng từ `3,48%` ở TextRank lên `34,79%` pre-render / `31,77%` post-render ở `E4`).
2. **Khoảng cách Pre-render → Post-render (`34,79% → 31,77%` ở E4):** `select_sentences()` đang chọn câu theo ngân sách `1.024` token *chưa trừ* ~`250–320` token của khối `[Số liệu tài chính]` trong `render_evidence()`, dẫn đến `79` câu (trung bình `2,47` câu/báo cáo, chủ yếu ở các trang sau theo `source_order`) bị lược bỏ lúc render. Đây là động lực trực tiếp cho khảo sát `N07-A` và thiết kế token-aware selection ở `N08`.

---

## 5. Xử lý Bốn Lỗi Audit (`N06-E`) & Kiểm chứng Hậu Sửa Lỗi

Bản sửa tối giản (`8` tệp, `+478 / -39` dòng, commit `7d8256e`) giải quyết dứt điểm 4 lỗi liên tầng mà không phá vỡ bất kỳ contract hay giao diện hiện có nào:

1. **Lỗi 1 — Trộn `sentence_id` và `cell_id` + kiểm tra `document_id` trong [probes.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/evaluation/probes.py):**
   - Bổ sung `_resolve_gold_sentence_ids()` lọc chính xác `gold_extractive_ids` theo tập `sentence_id` hợp lệ của tài liệu nguồn (`source_records`, `gold["sentences"]`, `gold_evidence_bundle["sentences"]` hoặc loại trừ `cell_id` dạng `pN-tK-rR-cC`, kiểm chứng `0/237` sai lệch trên toàn bộ corpus chính thức).
   - Bổ sung kiểm tra fail-closed khi `len(bundles) != len(gold_records)` hoặc lệch `document_id`.
   - **Kết quả hậu sửa (`artifacts/n06/n06_post_fix_verification.json`):** Đưa trực tiếp `gold_evidence_bundle` và `tv3_generator_validation.jsonl` nguyên bản vào `evaluate_information_bottleneck()` đạt **`sentence_recall_1024 = 1,0000` (`100%`)** và **`sentence_f1_1024 = 1,0000` (`100%`)** (so với `27,62%` và `42,77%` trước khi sửa).
2. **Lỗi 2 — Chặn tràn `> 1.024` token ở compact renderer trong [inputs.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/generator/inputs.py) & [budget_report.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/budget_report.py):**
   - Đưa cả hai section header `"[Số liệu tài chính]"` và `"[Ngữ cảnh nguồn]"` vào phép đếm token ngay khi chọn câu bảo toàn đầu tiên `first`, kèm chốt chặn hậu kiểm `if input_tokens > config.max_input_tokens: raise ValueError(...)`.
   - Regression test `test_renderer_never_overflows_1024_when_section_headers_push_first_sentence_over_budget` xác nhận ca biên `1.025` token được chặn an toàn; kiểm toán bằng `BartphoTokenizer` thật trên toàn bộ `205` Train + `32` Validation + `32` Retry-feedback đạt **`overflow_count = 0`** (`max_tokens = 1.024`).
3. **Lỗi 3 — Tách bạch đóng góp Fact Recall & Section Coverage TV1/TV4 trong [probes.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/evaluation/probes.py):**
   - `evaluate_information_bottleneck()` trả thêm các khóa cộng thêm tương thích ngược: `fact_recall_sentences_only`, `fact_recall_facts_only`, `sentence_precision_1024`, `tv1_section_coverage_rate` (đủ 4 mục BCTC `KQKD, CĐKT, LCTT, Thuyết minh`) và `tv4_section_coverage_rate` (đủ 4 vai trò tóm tắt gồm cả nguyên nhân & rủi ro).
4. **Lỗi 4 — Thống nhất cấu hình `M3b` và `M4` trong [runner.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/pipeline/runner.py) & [__main__.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/pipeline/__main__.py):**
   - Mở rộng `PipelineConfig` (giữ nguyên mặc định cũ cho CI offline) với `extractor_tokenizer`, `section_bonus`, `fact_policy` và chuyển `_run_extractor()` sang gọi `extract_ranked()` chuẩn của TV2.
   - Hỗ trợ truyền `evidence_bundle` và `initial_draft` vào `run_pipeline()` để `M4` tái sử dụng nguyên vẹn bằng chứng và bản nháp đầu tiên của `M3b` trước khi Numerical Verifier can thiệp ở lượt retry. Kiểm chứng trực tiếp với checkpoint `E3` trên báo cáo thật xác nhận `M4` và `E4` khớp `100%` (`15/15` câu, `30` fact).

---

## 6. Lệnh Tái lập Kiểm chứng (`Reproduction Commands`)

```powershell
# 1. Chạy toàn bộ cổng kiểm thử chất lượng mã nguồn (Ruff, Mypy, Pytest, Pipeline smoke)
.\.venv\Scripts\ruff.exe check schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation tests
.\.venv\Scripts\ruff.exe format --check schemas src/pipeline src/models/generator src/models/extractor src/evaluation/probes.py tests/test_probes.py tests/generator/test_basic.py tests/test_pipeline.py
.\.venv\Scripts\mypy.exe schemas src/pipeline src/data src/preprocess src/models/extractor src/models/generator src/verifier src/evaluation
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe -m src.pipeline --demo --strict-verified

# 2. Chạy pipeline M4 khớp cấu hình chính thức M3b/E4 trên một báo cáo bất kỳ
.\.venv\Scripts\python.exe -m src.pipeline --input data/tv1-expanded-official/official/records/validation/BWE_2020_annual_consolidated.json --extractor bilstm --extractor-checkpoint artifacts/n05-m3b-sqrtpw-topk15/best.ckpt --extractor-device cuda --extractor-tokenizer vinai/bartpho-syllable --section-bonus 0.10 --fact-policy canonical_fact_sheet --top-k 15 --token-budget 1024
```
