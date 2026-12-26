# Báo cáo Nghiệm thu Độc lập N06/N07 & Thực nghiệm N08 (BARTpho-Aware Evidence Selection) — TV2

- **Phụ trách:** Nguyễn Xuân Bảo (`TV2 — BiLSTM-Attention Evidence Extractor`)
- **Repository:** `https://github.com/Longkyoladn/BTL_NLP-`
- **Commit cơ sở (`main` / `origin/main`):** `e9f89d8eb02c84ba9db79a740074861844eefff1`
- **Nhánh làm việc:** `feat/tv2-n06-n07-optimization` (các commit giai đoạn trước: N06 `7d8256e`, N07 `baff579`)
- **Tài liệu nền tảng liên kết:** [N06_VERIFICATION.md](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/docs/tv2/N06_VERIFICATION.md), [N07_OPTIMIZATION.md](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/docs/tv2/N07_OPTIMIZATION.md), [PROGRESS.md](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/docs/tv2/PROGRESS.md)
- **Phần cứng & Môi trường:** NVIDIA GeForce RTX 4050 Laptop GPU (`6.140,5 MiB` VRAM, `BF16`), Windows 11, Python `3.12.16`, PyTorch `2.9.1+cu128`, Transformers `4.57.6`, tokenizer `vinai/bartpho-syllable` (`vocab_size = 40.030`).
- **Nguyên tắc chống rò rỉ:** Mọi thử nghiệm N08 (`S0 → S4`) **chỉ thực hiện trên 32 tài liệu Validation** (`7` công ty). Tập **Frozen Gold Test (`30` tài liệu, `10` công ty)** tuyệt đối không được sử dụng để chọn mô hình, siêu tham số hay chiến lược chọn bằng chứng.

---

## 1. Trạng thái Nghiệm thu Độc lập N06/N07 (`PHẦN A`)

| Hạng mục kiểm định | Kết quả | Bằng chứng kỹ thuật |
|---|---|---|
| **A1. Trạng thái Git & Lịch sử Commit** | **PASS** | Nhánh `feat/tv2-n06-n07-optimization` tách sạch từ `origin/main` (`e9f89d8`); commit N06 `7d8256eb639d4ebb02e9427752373e0b504a6445` (`8` tệp, `+478/-39`), commit N07 `baff5797b4e6aa5e6f34dadda6f9baa138f4016e` (`5` tệp, `+394/-4`); tổng `13` tệp `+872/-43` dòng |
| **A2. Review 13 tệp thay đổi N06/N07** | **PASS** | Phân loại độc lập: **Implementation (`7` tệp): `+225/-38`**, **Tests (`4` tệp): `+357/-5`**, **Configs (`0` tệp): `0/0`**, **Documentation (`2` tệp): `+290/-0`**. Không có dead code, không nhân đôi trọng số `pos_weight` trong `Focal-BCE`, tương thích ngược 100% với `CHECKPOINT_VERSION = 1` |
| **A3. Đối chiếu Metrics, Checksums & Provenance** | **PASS** | Toàn bộ `53/53` SHA-256 của N05/N06/N07/Handoff khớp tuyệt đối; `tv2_fingerprint = dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd`; tái xác minh 6 cặp Pre/Post-render F1 (`E4: 34,79% / 31,77%`, `T1: 33,19% / 31,35%`, `T2: 34,04% / 30,99%`, `T3: 32,74% / 29,59%`, `C1: 34,38% / 31,17%`, `C2: 35,49% / 32,05%`) |
| **A3. Provenance `pos_weight_mode` của `E3`** | **PASS** | `state["config"]` trong `E3` (`artifacts/n05-m3b-sqrtpw-topk15/best.ckpt`, tạo `02:27` ngày `24/12/2026`, `13` phút trước commit `66d83ff` chuẩn hóa trường `TrainConfig.pos_weight_mode`) chưa lưu khóa `"pos_weight_mode"` và không còn raw stdout log từ N05; tuy nhiên tên thư mục artifact `sqrtpw`, commit kế tiếp `66d83ff` (`configs/extractor/train_m3b.json` đặt `"pos_weight_mode": "sqrt"`) và phép tính lại `run_epoch()` trên `461` cửa sổ Validation với `sqrt(253.570 / 2.818) = 9,48589779` khớp `best_validation_loss = 0,24258633532830776` tới `abs_diff = 0,0` (so với `1,660916` nếu dùng `balanced = 89,9823`) tạo chuỗi bằng chứng hội tụ gián tiếp + toán học nhất quán |
| **A4. Quyết định Nghiệm thu Chuyển Giai đoạn** | **ĐẠT (GO → N08)** | Không có lỗi correctness hay rò rỉ Gold Test; đủ điều kiện kỹ thuật triển khai N08 |

---

## 2. Những Phát hiện Kỹ thuật Thực sự & Cách Xử lý

1. **Bốn lỗi liên tầng đã được khắc phục hoàn chỉnh từ N06-E (`7d8256e`) — giữ nguyên, không viết lại:**
   - [probes.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/evaluation/probes.py): `_resolve_gold_sentence_ids()` tách sạch `436` `sentence_id` khỏi `1.138` `cell_id` trên Validation, kiểm tra khớp `document_id` fail-closed và phân rã `fact_recall_sentences_only`, `fact_recall_facts_only`, `tv1_section_coverage_rate`, `tv4_section_coverage_rate`.
   - [inputs.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/generator/inputs.py) & [budget_report.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/budget_report.py): tính đủ `"[Số liệu tài chính]"` và `"[Ngữ cảnh nguồn]"` ngay từ câu đầu tiên kèm hậu kiểm `input_tokens <= max_input_tokens` (`0` overflow).
   - [runner.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/pipeline/runner.py): đồng bộ hoàn toàn cấu hình `M3b` và `M4` trước bước Numerical Verifier retry.
2. **Phát hiện khi review thống kê N07 (`A3`):** Tệp `n07e_selection_summary.json` ở N07 tính khoảng tin cậy 95% Bootstrap (`[-2,484 ; +3,298]` pp) trên trung bình hiệu F1 từng tài liệu (*Macro doc-level delta*, `mean = +0,549` pp) thay vì hiệu *Pooled Micro-F1* hoặc gom cụm theo công ty. Khi tính chuẩn lại với `10.000` mẫu bootstrap gộp `(TP, FP, FN)` cho `C2 vs E4` (`Δ Pooled Micro-F1 = +0,2748` pp), 95% CI theo tài liệu (`N=32`) là **`[-2,48 ; +2,97]` pp** và theo cụm công ty (`G=7`) là **`[-2,30 ; +2,34]` pp** — kết luận giữ `E4` không thay đổi. Trong toàn bộ N08, chuẩn **Pooled Micro-F1 Paired Bootstrap ở cả hai cấp `Document (N=32)` và `Company Cluster (G=7)`** được áp dụng trực tiếp.
3. **Hai điểm biên kỹ thuật phát hiện và xử lý gọn ngay trong N08:**
   - **Trần cứng `GeneratorConfig(max_input_tokens <= 1024)` & offset tokenizer giả lập:** Trong `_select_render_budget_aware()` tại [evidence.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/evidence.py), khóa `effective_budget = min(token_budget, 1024)` để không bao giờ vượt giới hạn kiến trúc BARTpho của `GeneratorConfig`, đồng thời trừ `empty_offset = len(tokenizer.encode("", add_special_tokens=False))` để tương thích chính xác tới từng token với cả `BartphoTokenizer` thật lẫn `CharacterTokenizer` trong unit test mà **không cần chỉnh sửa hay nhân bản `render_evidence()` của TV3**.
   - **Cache lười (`lazy memoization`) chi phí dòng câu:** Thay vì mã hóa trước toàn bộ `43.553` câu Validation khi `cost_alpha = 0`, `_inc_cost(sid)` chỉ mã hóa câu ứng viên khi được xét tới, giảm thời gian chạy `S1/S4` xuống `155–209 ms/doc` trên CPU mà giữ kết quả trùng khớp 100% từng bit.

---

## 3. Ma trận Thực nghiệm N08 & Bảng Kết quả Tổng hợp (`S0 → S4`, 32 Validation Docs)

### 3.1. Đăng ký Trước Giả thuyết & Tiêu chí Bác bỏ (`Pre-registered Protocol`)

- **`S1` (`Dynamic Per-Document Residual Budget`):** Trừ chính xác chi phí cố định từng tài liệu `B_fixed(doc)` (`header + [verifier_feedback] + [Số liệu tài chính] + kept_fact_lines + [Ngữ cảnh nguồn]`, đo thực tế trên 32 tài liệu Validation dao động từ **`309` đến `546` token**, trung bình **`440,81` token**, để lại ngân sách câu văn thực tế **`478 – 715` token**, trung bình **`583,19` token**) bằng cách probe `render_evidence()` đúng 1 lần/tài liệu. *Kill criterion:* Bác bỏ thay thế `E4` nếu Post-render Micro F1 không vượt ngưỡng `32,77%` (`+1,00` pp) hoặc tràn `1.024` token.
- **`S2a / S2b` (`Cost-Aware Selection`, $\alpha \in \{0{,}25 ; 0{,}50\}$ trên `S1`):** Xếp hạng theo `(salience + section_bonus) / max(0.5, dt_i / median_dt)^alpha`. *Kill criterion:* Loại bỏ nếu làm rớt các câu dương tài chính dài (`>= 100` token) khiến Micro F1 thấp hơn `S1`.
- **`S3a / S3b` (`Source-Only 4-Role Coverage-Aware`, `role_bonus ∈ {0,05 ; 0,10}` phát triển từ cấu hình tốt nhất của `S1/S2` là `S1`):** Cộng điểm cận biên cho vai trò tóm tắt còn thiếu trong các vai trò thực sự xuất hiện ở tài liệu nguồn (`business_results`, `financial_position_and_cash_flow`, `main_drivers`, `risks_and_watch_items`), suy ra hoàn toàn từ 18 đặc trưng `sentence_features()` và từ khóa nguồn tại [structural.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/structural.py) (**0% sử dụng nhãn hay bản tóm tắt gold**).
- **`S4` (`C2 Focal-BCE γ = 2,0 + Chiến lược thắng vòng E3 là S1`):** Kiểm tra tính bổ trợ giữa `Focal-BCE γ = 2,0` (epoch 6) và lựa chọn nhận biết ngân sách thực.

### 3.2. Bảng Kết quả Đối chứng `S0 – S4` (32 Validation Documents)

Dữ liệu chi tiết lưu tại [evaluation_summary.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n08/evaluation_summary.json) và [per_document_metrics.csv](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n08/per_document_metrics.csv).

| Mã Run | Checkpoint & Chiến lược (`top_k=15, bonus=0,10`) | Pre-render P / R / Micro F1 | Post-render P / R / Micro F1 | Δ Post F1 vs `S0` | Post Macro F1 | Tỷ lệ TP Bị Loại Khi Render | Mandatory Fact R (Post) | Fact-only / Sent-only R (Post) | TV1 4-Sec Cov (Pre → Post) | TV4 4-Role Cov (Pre → Post) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S0` (`E4`)** | `E3` — Legacy budget `1024` trên text thô | `34,07 / 35,55 / 34,79%` | **`34,31 / 29,59 / 31,77%`** | `0,00 pp` | `32,19%` | **`16,77%`** (`26/155`) | `80,80%` | `44,07% / 1,01%` | `84,38 → 59,38%` | `15,62 → 9,38%` |
| **`S1`** | `E3` — Dynamic BARTpho budget (`α=0, role=0`) | `33,50 / 30,28 / 31,81%` | **`33,50 / 30,28 / 31,81%`** | **`+0,03 pp`** | **`32,21%`** | **`0,00%`** (`0/132`) | `80,80%` | `44,07% / 0,57%` | **`81,25 → 81,25%`** | `12,50 → 12,50%` |
| **`S2a`** | `E3` — Cost-aware (`α=0,25, role=0`) | `19,79 / 21,79 / 20,74%` | `19,79 / 21,79 / 20,74%` | `-11,03 pp` | `20,19%` | `0,00%` (`0/95`) | `80,80%` | `44,07% / 0,73%` | `84,38 → 84,38%` | `9,38 → 9,38%` |
| **`S2b`** | `E3` — Cost-aware (`α=0,50, role=0`) | `17,92 / 19,72 / 18,78%` | `17,92 / 19,72 / 18,78%` | `-13,00 pp` | `18,14%` | `0,00%` (`0/86`) | `80,80%` | `44,07% / 0,68%` | `81,25 → 81,25%` | `9,38 → 9,38%` |
| **`S3a`** | `E3` — Role coverage trên `S1` (`α=0, role=0,05`) | `32,83 / 29,82 / 31,25%` | `32,83 / 29,82 / 31,25%` | `-0,52 pp` | `31,58%` | `0,00%` (`0/130`) | `80,80%` | `44,07% / 0,46%` | `81,25 → 81,25%` | **`18,75 → 18,75%`** |
| **`S3b`** | `E3` — Role coverage trên `S1` (`α=0, role=0,10`) | `32,39 / 28,90 / 30,55%` | `32,39 / 28,90 / 30,55%` | `-1,23 pp` | `30,80%` | `0,00%` (`0/126`) | `80,80%` | `44,07% / 0,46%` | `81,25 → 81,25%` | **`25,00 → 25,00%`** |
| **`S4`** | `C2` (`Focal γ=2,0`, ep6) + chiến lược `S1` | `33,42 / 28,90 / 31,00%` | `33,42 / 28,90 / 31,00%` | `-0,78 pp` | `31,08%` | `0,00%` (`0/126`) | `80,80%` | `44,07% / 0,46%` | `81,25 → 81,25%` | `12,50 → 12,50%` |

---

## 4. Phân tích Cơ chế Cải thiện Trước/Sau Render & Phân rã Theo 5 Mục BCTC

### 4.1. Phân rã Post-render TP / FP / F1 theo Mục BCTC & Độ dài Câu Dương

| Mục BCTC / Nhóm câu | `S0` (`E4`) Post TP / FP (F1) | `S1` (Dynamic) Post TP / FP (F1) | `S2a` (`α=0,25`) Post TP / FP (F1) | `S3a` (`role=0,05`) Post TP / FP (F1) | `S3b` (`role=0,10`) Post TP / FP (F1) | `S4` (`C2 + S1`) Post TP / FP (F1) |
|---|---:|---:|---:|---:|---:|---:|
| **`KQKD`** (`55` gold pos) | `29 / 30` (`50,88%`) | `30 / 35` (`50,00%`) | `28 / 67` (`37,33%`) | `30 / 32` (**`51,28%`**) | `28 / 32` (`48,70%`) | `30 / 32` (`51,28%`) |
| **`CĐKT`** (`94` gold pos) | **`54 / 54` (`53,47%`)** | `46 / 42` (`50,55%`) | `26 / 68` (`27,66%`) | `48 / 42` (`52,17%`) | `47 / 43` (`51,09%`) | `47 / 51` (`48,96%`) |
| **`LCTT`** (`81` gold pos) | `24 / 36` (`34,04%`) | **`29 / 40` (`38,67%`)** | `19 / 63` (`24,52%`) | `25 / 40` (`34,25%`) | `24 / 38` (`33,57%`) | `24 / 42` (`32,65%`) |
| **`Thuyết minh`** (`73` gold pos) | `7 / 41` (`11,57%`) | `10 / 60` (`13,99%`) | `7 / 72` (`9,21%`) | `10 / 61` (`13,89%`) | `10 / 61` (`13,89%`) | **`11 / 51` (`16,30%`)** |
| **`Khác`** (`133` gold pos) | `15 / 86` (`12,82%`) | **`17 / 85` (`14,47%`)** | `15 / 115` (`11,41%`) | `17 / 91` (`14,11%`) | `17 / 89` (`14,23%`) | `14 / 75` (`12,61%`) |
| **Câu dương dài `>= 100` token (`73` câu)** | `27 / 73` (`36,99%`) | `27 / 73` (`36,99%`) | **`0 / 73` (`0,00%`!)** | `25 / 73` (`34,25%`) | `25 / 73` (`34,25%`) | `26 / 73` (`35,62%`) |
| **Câu dương rất dài `>= 200` token (`50` câu)** | `20 / 50` (`40,00%`) | `19 / 50` (`38,00%`) | **`0 / 50` (`0,00%`!)** | `19 / 50` (`38,00%`) | `19 / 50` (`38,00%`) | **`22 / 50` (`44,00%`)** |
| **Phủ tài liệu có `Thuyết minh / Nguyên nhân / Rủi ro`** | `65,6 / 18,8 / 71,9%` | `81,2 / 15,6 / 84,4%` | `84,4 / 9,4 / 87,5%` | **`81,2 / 21,9 / 96,9%`** | **`81,2 / 25,0 / 100,0%`** | `81,2 / 18,8 / 87,5%` |

### 4.2. Ba Phát hiện Cơ học Giải thích Trọn vẹn Hiện tượng N08

1. **Giải mã nghịch lý `S1` (`0%` rớt câu khi render, `LCTT +4,63` pp, `TV1 4-section +21,87` pp nhưng Micro F1 tổng chỉ `+0,03` pp — *Positional Truncation Bias*):**
   - Ở `S0` (`E4`), `render_evidence()` điền câu theo `(has_table, source_order)` từ trang đầu đến trang cuối rồi cắt cụt khi chạm `1.024` token. Cách cắt theo vị trí này gây hại nặng cho `LCTT` (mất `17/41` câu dương, tụt F1 từ `47,67%` xuống `34,04%`) và làm vỡ cấu trúc 4 mục TV1 (`84,38% → 59,38%`), **nhưng đồng thời đóng vai trò một bộ lọc vị trí vô tình bảo vệ Precision**: nó cắt bỏ `20` câu âm giả ở `Thuyết minh` cuối báo cáo và giữ trọn ngân sách cho bảng `CĐKT` ở đầu báo cáo — nơi BiLSTM đạt Precision **`50,00%–52,27%`**, cao gấp **`3,6` lần** so với Precision **`14,29%`** trên `Thuyết minh`!
   - Khi `S1` áp ngân sách thực `1024 - B_fixed(doc)` ngay lúc xếp hạng `salience + section_bonus`, toàn bộ thất thoát hậu render biến mất (`Pre F1 == Post F1 = 31,81%`, `0` câu bị cắt), F1 tăng đồng loạt ở **3/5 khu vực sau của báo cáo** (`LCTT: 34,04% → 38,67%`, `Thuyết minh: 11,57% → 13,99%`, `Khác: 12,82% → 14,47%`) và `TV1 4-section post` vọt từ **`59,38%` lên `81,25%` (`19/32 → 26/32` báo cáo)**. Tuy nhiên, để nhường ngân sách `~583` token cho `LCTT` và `Thuyết minh`, `S1` giảm `20` lựa chọn ở `CĐKT` (`-8` TP, `-12` FP) và nhận thêm `19` FP từ vùng nhiễu `Thuyết minh` + `16` FP ngắn khi quét vượt hạng `15` để lấp phần token lẻ cuối cùng, làm tổng Micro F1 cân bằng ở `31,81%` (`+3` TP, `+15` FP so với `S0`).
2. **Vì sao `S2` (`cost_alpha ∈ {0,25 ; 0,50}`) suy giảm mạnh (`20,74%` và `18,78%`) và loại sạch `73/73` câu dương dài:**
   - Thống kê trên tập Train (`2.818` câu dương) và Validation (`436` câu dương) cho thấy câu dương mang số liệu BCTC đầy đủ có độ dài lớn (`median = 29`, `mean = 79,08`, `p90 = 204` token; `73/436 = 16,7%` câu dương Validation dài `>= 100` token). Ngược lại, các dòng tiêu đề cột/tiêu đề trang OCR lặp lại ngay phía trên bảng số (`"Năm 2020"`, `"Báo cáo tài chính hợp nhất"`, `"Hàng tồn kho"`) chỉ tốn `13–20` token nhưng nằm sát câu dương trong cùng cửa sổ `128` câu nên được BiLSTM gán `salience = 0,91–0,96`.
   - Ngay cả khi đã có sàn `0,5 * median_cost`, phép chia cho `cost^0,25` nâng điểm hiệu dụng của tiêu đề `13` token (`0,95 / 0,5^0,25 = 1,13`) vượt qua mọi câu số liệu thật dài `120–220` token (`0,98 / 5,5^0,25 = 0,64`), chiếm kín `top_k = 15` slot chỉ với `753,66 / 1.024` token và loại bỏ **`100%` (`73/73`) câu dương `>= 100` token**. Đây là bằng chứng thực nghiệm khẳng định nguyên tắc trong đề bài `B4`: *trong miền BCTC Việt Nam, tuyệt đối không chuẩn hóa điểm BiLSTM bằng lũy thừa độ dài câu*.
3. **Đánh đổi giữa Độ phủ 4 Vai trò Tóm tắt (`S3a / S3b`) và Nhãn câu Silver Oracle, cùng Kết quả âm của `S4` (`C2`):**
   - `S3a` (`role_bonus = 0,05`) **nhân đôi** `TV4 4-role post-render coverage` từ `9,38%` (`3/32`) lên **`18,75%` (`6/32`)** (phủ `96,88%` rủi ro, `21,88%` nguyên nhân), còn `S3b` (`role_bonus = 0,10`) nâng lên **`25,00%` (`8/32`, phủ `100%` rủi ro, `25,00%` nguyên nhân)** nhưng giảm nhẹ `-0,52` và `-1,23` pp Micro F1 do nhãn `gold_extractive_ids` thiên về câu khớp số liệu bảng hơn câu văn giải trình định tính.
   - Ở `S4`, khi bỏ cơ chế cắt đuôi `source_order` vốn vô tình che chắn các dự đoán quá tự tin ở cuối tài liệu của `C2` (`Focal-BCE γ = 2,0`), Post-render F1 của `C2` giảm từ `32,05%` xuống `31,00%` (`-0,81` pp thấp hơn `E3 + S1`), bác bỏ giả thuyết bổ trợ giữa `Focal-BCE γ = 2,0` và dynamic budget.

---

## 5. Hiệu quả Sử dụng Ngân sách Token, Kiểm thử `Verifier Feedback` & Chi phí Tính toán

| Mã Run | Prefix Cố định TB (`Header+Facts`) | Ngân sách Câu Còn lại TB | Token Câu Đã Dùng TB | Tổng Token Render TB (`Min – Max`) | Overflow `> 1024` | `NO_EVIDENCE` | `TP / 1.000` Token Render | `TP / 1.000` Token Câu | Latency Chọn + Render (`ms/doc`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S0` (`E4`)** | `440,81` | `583,19` (`478–715`) | `516,84` | `957,66` (`760 – 1.023`) | `0/32` | `0/32` | **`4,209`** | **`7,800`** | **`66,00`** |
| **`S1`** | `440,81` | `583,19` (`478–715`) | **`545,28`** | **`986,09` (`760 – 1.024`)** | **`0/32`** | `0/32` | `4,183` | `7,565` | `208,73` |
| **`S2a`** (`α=0,25`) | `440,81` | `583,19` (`478–715`) | `312,84` | `753,66` (`666 – 889`) | `0/32` | `0/32` | `3,939` | `9,490` | `236,62` |
| **`S2b`** (`α=0,50`) | `440,81` | `583,19` (`478–715`) | `278,28` | `719,09` (`651 – 847`) | `0/32` | `0/32` | `3,737` | `9,659` | `227,89` |
| **`S3a`** (`role=0,05`) | `440,81` | `583,19` (`478–715`) | `544,91` | `985,72` (`760 – 1.024`) | `0/32` | `0/32` | `4,121` | `7,455` | `258,69` |
| **`S3b`** (`role=0,10`) | `440,81` | `583,19` (`478–715`) | `546,00` | `986,81` (`760 – 1.024`) | `0/32` | `0/32` | `3,990` | `7,212` | `256,77` |
| **`S4`** (`C2 + S1`) | `440,81` | `583,19` (`478–715`) | `540,88` | `981,69` (`712 – 1.024`) | `0/32` | `0/32` | `4,011` | `7,280` | `155,02` |

- **Tính cộng tính hoàn hảo của `BartphoTokenizer` & Kiểm thử Stress kèm `verifier_feedback`:** Phép kiểm tra thực nghiệm xác nhận độ lệch giữa `encode("\n".join(lines))` và tổng chi phí từng dòng `\n[id|tr.page] text` bằng **`0` trên cả `32/32` tài liệu Validation**, kết hợp thêm bước hậu kiểm trực tiếp qua `render_evidence()`. Khi bơm payload retry `verifier_feedback` gồm 2 claim lỗi vào toàn bộ 32 tài liệu Validation ở chiến lược `S1`, hệ thống tự động co ngân sách câu văn xuống tương ứng: **`max_rendered_tokens_with_feedback = 1.024`, `overflow_count = 0/32`, `omitted_sentences_count = 0/32`**.
- **Bảo chứng số liệu cho tầng sinh (`TV4 Verifier Grounding`):** Cả `S0, S1, S3a, S3b, S4` đều giữ trọn `100%` fact `Decimal` chuẩn hóa (`0` fact bị lược bỏ), bảo chứng trực tiếp **`673 / 833` (`80,79%`)** claim số của bản tóm tắt chuẩn qua `verify_summary()` với `100%` đầy đủ đơn vị và kỳ báo cáo.

---

## 6. Kiểm định Thống kê Theo Cặp (`Paired Comparison` & `10.000`-Sample Bootstrap)

Kiểm định trên `32` tài liệu Validation (`7` cụm công ty độc lập), `10.000` lần lấy mẫu có hoàn lại (`seed = 42`) trên hiệu **Pooled Micro-F1** hậu render:

| Phép so sánh (`Ứng viên vs Đối chứng`) | Thắng / Hòa / Thua (`32` docs) | Δ Pooled Micro-F1 Quan sát | Mean ± Std ΔF1 Từng Tài liệu | 95% Bootstrap CI — Cấp Tài liệu (`N=32`) | $\Pr[\Delta \le 0]$ (`Doc`) | 95% Bootstrap CI — Cụm Công ty (`G=7`) | $\Pr[\Delta \le 0]$ (`Company`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`S1` vs `S0` (`E4`)** | **`13 / 8 / 11`** | **`+0,0338 pp`** | `+0,017 ± 8,344 pp` | `[-2,5649 ; +2,5580] pp` | `0,4838` | **`[-1,8173 ; +1,6995] pp`** | `0,4683` |
| `S2a` (`α=0,25`) vs `S0` | `2 / 5 / 25` | `-11,0310 pp` | `-11,994 ± 10,345 pp` | `[-14,7380 ; -7,6853] pp` | `1,0000` | `[-17,2046 ; -5,4729] pp` | `1,0000` |
| `S2b` (`α=0,50`) vs `S0` | `2 / 5 / 25` | `-12,9961 pp` | `-14,053 ± 10,465 pp` | `[-16,6982 ; -9,4768] pp` | `1,0000` | `[-19,4953 ; -7,0958] pp` | `1,0000` |
| `S3a` (`role=0,05`) vs `S0` | **`13 / 9 / 10`** | `-0,5234 pp` | `-0,609 ± 9,108 pp` | `[-3,4569 ; +2,1323] pp` | `0,6387` | `[-2,5279 ; +1,1096] pp` | `0,6655` |
| `S3b` (`role=0,10`) vs `S0` | `13 / 9 / 10` | `-1,2279 pp` | `-1,385 ± 8,786 pp` | `[-4,1757 ; +1,4251] pp` | `0,8063` | `[-3,7979 ; +0,9484] pp` | `0,8066` |
| `S4` (`C2 + S1`) vs `S0` | `12 / 3 / 17` | `-0,7771 pp` | `-1,108 ± 9,500 pp` | `[-3,9763 ; +2,6215] pp` | `0,6892` | `[-3,9865 ; +1,7852] pp` | `0,6785` |
| **`S4` (`C2 + S1`) vs `S1` (`E3 + S1`)** | `12 / 5 / 15` | `-0,8109 pp` | `-1,124 ± 7,703 pp` | `[-3,4920 ; +2,0952] pp` | `0,7332` | `[-2,6017 ; +0,5888] pp` | `0,8658` |

---

## 7. Chiến lược Selection Được Khuyến nghị (`Recommended Strategy`)

- **Mặc định sản xuất hiện tại (`render_budget_aware = False` — cấu hình `S0 / E4`):** Được giữ làm mặc định trong `extract_ranked()` và `ExtractorInference.extract()` để bảo toàn `100%` khả năng tái lập các con số baseline đã nghiệm thu và gói bundle bàn giao chính thức `artifacts/tv2-handoff-v2-complete/`.
- **Chế độ nhận biết ngân sách thực (`render_budget_aware = True` — `S1` và biến thể phủ 4 vai trò `S3a` `role_bonus = 0,05`):** Đã được tích hợp gọn, kiểm thử đầy đủ và sẵn sàng bật qua cờ tùy chọn cho thí nghiệm ablation phối hợp TV2–TV3 khi cần **triệt tiêu 100% rớt câu hậu render (`16,77% → 0,00%`)**, **nâng độ phủ 4 mục TV1 sau render từ `59,38%` lên `81,25%` (`+21,87` pp)**, **nâng F1 mục dòng tiền `LCTT` thêm `+4,63` pp (`34,04% → 38,67%`)**, hoặc **nhân đôi độ phủ 4 vai trò tóm tắt TV4 lên `18,75%` (`S3a`)** mà vẫn đảm bảo `0` ca tràn `1.024` token kể cả ở lượt retry có `verifier_feedback`.
- **Chiến lược bác bỏ dứt khoát:** Không sử dụng chia chi phí độ dài câu `cost_alpha > 0` (`S2a/S2b`) trên văn bản BCTC OCR chưa lọc dòng tiêu đề lặp.

---

## 8. Mô hình Chính Được Lựa chọn (`Primary Model Decision`)

Đối chiếu với bộ tiêu chí chấp nhận tại `B7`:
- Dù `S1` đạt xuất sắc 5/6 tiêu chí (giảm tỷ lệ rớt câu dương từ `16,77%` về **`0,00%`**, giữ nguyên `Mandatory Fact Recall = 80,80%`, tăng mạnh `TV1 coverage post` `+21,87` pp và `TV4 coverage post` `+3,12` pp, `0` overflow, latency hợp lý `208,7 ms/doc`), chỉ số **Post-render Micro F1 đạt `31,81%` (`+0,03` pp so với `31,77%` của `E4`), chưa đạt ngưỡng thăng hạng `>= 32,77%` (`+1,00` pp)** và khoảng tin cậy 95% theo cụm công ty `[-1,82 ; +1,70]` pp bao phủ điểm `0`.
- Tuân thủ nghiêm ngặt quy tắc nghiên cứu trung thực tại `B7` (*"Nếu không có cấu hình đạt mục tiêu, báo cáo kết quả âm và giữ E4. Không thử thêm vô hạn chỉ để đạt ngưỡng"*): **Giữ `E4` (`artifacts/n05-m3b-sqrtpw-topk15/best.ckpt`, epoch 9, `SHA-256: 879f0303801381567059bbbbbceeacffb32c4ebbdc68a986407186c95be41e21`, `top_k = 15, section_bonus = 0,10, fact_policy = "canonical_fact_sheet"`) làm mô hình chính thức của TV2.**

---

## 9. Các Hạn chế Nghiên cứu & Hạng mục Còn Chờ `TV3 / TV4`

1. **Giới hạn phân biệt ngữ nghĩa của BiLSTM trên vùng `Thuyết minh`:** Sau khi `S1` gỡ bỏ hoàn toàn nút thắt cắt ngân sách của Renderer, giới hạn trần hiện tại (`Post-render Micro F1 ~31,8%`) được xác định nằm ở độ chênh lệch Precision của BiLSTM giữa bảng cấu trúc (`CĐKT/KQKD ~50%`) và văn bản tự do `Thuyết minh` (`~14,3%`) cũng như các tiêu đề trang OCR ngắn được gán điểm cao theo ngữ cảnh cửa sổ.
2. **Đánh giá sinh tóm tắt thực tế với BARTpho (`chờ TV3`):** Workspace hiện chưa có checkpoint BARTpho fine-tuned của TV3; do đó tuyệt đối không giả lập các chỉ số `ROUGE`, `BERTScore` hay `Number Precision` của bản tóm tắt sinh. Khi TV3 hoàn tất huấn luyện BARTpho, có thể so sánh trực tiếp đầu vào `S0 (E4)` với `S1 / S3a` để kiểm tra xem việc tăng `+21,87` pp độ phủ 4 mục BCTC và `+4,63` pp F1 dòng tiền `LCTT` có cải thiện chất lượng mục 2–4 của BARTpho hay không.
3. **Đánh giá cuối cùng một lần duy nhất trên 30 Frozen Gold Test (`chờ TV4/TV5 ở N09/N10`):** Tập Gold Test vẫn được giữ khóa nguyên vẹn `100%` (`0` lần truy cập trong suốt N06, N07 và N08).

---

## 10. Thống kê Diff Mã nguồn Theo Từng Nhóm Tệp

| Giai đoạn | Implementation | Tests | Config | Documentation | Tổng cộng |
|---|---:|---:|---:|---:|---:|
| **N06 + N07** (`e9f89d8..baff579`, `13` tệp) | `7` tệp (`+225 / -38`) | `4` tệp (`+357 / -5`) | `0` tệp (`0 / 0`) | `2` tệp (`+290 / -0`) | **`13` tệp (`+872 / -43`)** |
| **Riêng N08** (`baff579..HEAD`, `6` tệp) | `4` tệp (`+344 / -38`) | `1` tệp (`+159 / -0`) | `0` tệp (`0 / 0`) | `1` tệp (`+195 / -0`) | **`6` tệp (`+698 / -38`)** |

Chi tiết 5 tệp code/test của N08:
- [structural.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/structural.py) (`+36 / -0`): `source_summary_roles()` ánh xạ 4 vai trò tóm tắt thuần từ 18 đặc trưng cấu trúc & từ khóa nguồn.
- [selection.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/selection.py) (`+89 / -26`): mở rộng `select_sentences()` hỗ trợ `cost_alpha`, `role_bonus`, `sentence_costs` và `candidate_tokens` tương thích ngược 100%.
- [evidence.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/evidence.py) (`+211 / -12`): `_select_render_budget_aware()` tận dụng trực tiếp `render_evidence()` + cache lười `_inc_cost()` và hậu kiểm `<= 1.024` token (kể cả `verifier_feedback`).
- [infer.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/src/models/extractor/infer.py) (`+8 / -0`): chuyển tiếp tham số tùy chọn qua `ExtractorInference.extract()`.
- [test_budget_report.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/tests/extractor/test_budget_report.py) (`+159 / -0`): regression tests bảo toàn câu `LCTT` cuối báo cáo, tự co ngân sách khi có `verifier_feedback`, sàn chống nhiễu tiêu đề ngắn của `cost_alpha` và thứ tự `source_order`.

---

## 11. Các Bước Train / Inference Đã Tránh Chạy Lại Nhờ Tái sử dụng Artifact

1. **Không chạy lại bất kỳ lượt huấn luyện GPU nào** của N05 (`E1, E2, E3`) hay N07 (`T1, T2, T3, C1, C2`) — tiết kiệm ~`1,5+` giờ GPU RTX 4050.
2. **Không chạy lại forward pass BiLSTM cho `E3`** trong toàn bộ 6 cấu hình `S0, S1, S2a, S2b, S3a, S3b` + lượt kiểm thử retry `verifier_feedback` (`7 × 32 = 224` lượt đánh giá tài liệu) nhờ tái sử dụng trực tiếp `artifacts/n07-optimization/e3_val32_logits_cache.json`.
3. **Chỉ tính logits Validation của `C2` đúng 1 lần duy nhất** (`5,468s` trên CUDA) và lưu cache tạm ngoài Git cho `S4`.
4. **Không chạy lại kiểm chứng N06/N07** trên các kết quả đã có bằng chứng checksum hợp lệ (`53/53` tệp PASS).

---

## 12. Bằng chứng Kiểm thử Chất lượng (`Tests, Lint, Type Check & Checksums`)

- **Ruff lint & format check:** `0` lỗi trên toàn bộ `schemas`, `src`, `tests`.
- **Mypy static type check:** `Success: no issues found in 69 source files`.
- **Full Regression Suite (`pytest -q`):** Toàn bộ test toàn kho (bao gồm regression tests mới của N08 tại [test_budget_report.py](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/tests/extractor/test_budget_report.py)) đạt **100% PASS**.
- **Bảo toàn tuyệt đối Checkpoints N05/N07 & Checksums N08 ([SHA256SUMS.txt](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n08/SHA256SUMS.txt)):**
  - `E1` (`artifacts/n05-m3a-topk15/best.ckpt`): `1a7c2f00f06f72fe03b8a32b025d81cfe2eadb344e98eb4a31e5f56a035a1297` (**nguyên vẹn**)
  - `E2` (`artifacts/n05-m3b-topk15/best.ckpt`): `c6100a5557dba424c0a37553a2f501e1f1359e644beccff6860165b412c8c8a7` (**nguyên vẹn**)
  - `E3` (`artifacts/n05-m3b-sqrtpw-topk15/best.ckpt`): `879f0303801381567059bbbbbceeacffb32c4ebbdc68a986407186c95be41e21` (**nguyên vẹn**)
  - `C2` (`artifacts/n07-optimization/c2-focal-gamma2/best.ckpt`): `86b93c86c6df4f36c5085f3878e9b58cb74d54c3950deaa792eb17d757895915` (**nguyên vẹn**)
  - `artifacts/n08/evaluation_summary.json`: `7c73cd08322e44cfe279b3e982bf17c8faf527e316fbbe9b7997a5356a1ffbdd`
  - `artifacts/n08/per_document_metrics.csv`: `ccbb4d0e49f01a98de14a2aa32ead2b4a63b22640a70cdfe1a43c5d9cf492102`

---

## 13. Trạng thái Git & Chuỗi Commit Bàn giao Cục bộ

- **Nhánh làm việc:** `feat/tv2-n06-n07-optimization` (**chưa push, chưa merge vào `main`**, working tree sạch `0` tệp rác/nhị phân/dữ liệu lớn).
- **Chuỗi 3 commit theo đúng giai đoạn trên `origin/main` (`e9f89d8`):**
  1. `7d8256e` — Sửa 4 lỗi audit liên tầng N06-E & bổ sung regression tests (`8` tệp).
  2. `baff579` — Bổ sung tùy chọn `Focal-BCE` có kiểm soát cùng báo cáo nghiệm thu N06 & N07 (`5` tệp).
  3. Commit N08 hiện tại — Triển khai bộ chọn bằng chứng nhận biết ngân sách BARTpho (`S1–S4`), regression tests và báo cáo `docs/tv2/N08_OPTIMIZATION.md` (`6` tệp).

## 14. Xác minh N08-FIX — Replay S4 và tái sử dụng bundle

**READY FOR INTEGRATION REVIEW về mặt kỹ thuật.** E4 là cấu hình chính thức. S1 và S3a là ứng viên downstream. TV3, TV4 và TV5 vẫn cần review và phê duyệt trước khi merge.

### Cache logits C2

- Checkpoint `artifacts/n07-optimization/c2-focal-gamma2/best.ckpt` khớp SHA-256 `86b93c86c6df4f36c5085f3878e9b58cb74d54c3950deaa792eb17d757895915`. Checkpoint epoch 6 dùng BiLSTM-Attention với structural features, embedding 128, hidden size 64 và Focal-BCE γ=2. Cấu hình trong checkpoint khớp `config.json`.
- `ExtractorInference.logits` chạy một lượt trên 32 tài liệu Validation của N08, thuộc 7 công ty và gồm 43.553 câu. Danh sách tài liệu, kỳ báo cáo và ID câu được đối chiếu với CSV N08, nhãn Validation và cache E3. RTX 4050 chạy FP32 ở chế độ `eval` và `torch.inference_mode`, batch size 4, seed 42. Thời gian tính logits là 6,16 giây.
- Cache `artifacts/n08-fix/c2_val32_logits_cache.json` có SHA-256 `c82f94d7a9d32d4a264241821a2ac37972adbadca86cb3e3056b2d4b041c396c`. Provenance ghi checksum từng tài liệu, checkpoint, cấu hình và các tệp tokenizer `vinai/bartpho-syllable` tại revision `36eee8b4d648dd99da56462edcda3c5c97f7f3de`. Hai lệnh dưới dùng lại cache này để chạy selector và renderer.

```powershell
.venv/Scripts/python.exe artifacts/n08-fix/replay_validation.py before --s4
.venv/Scripts/python.exe artifacts/n08-fix/replay_validation.py after --s4
```

### Kết quả S4

Replay giữ cấu hình lịch sử `top_k=15`, ngân sách 1.024 token, `section_bonus=0.10`, `canonical_fact_sheet` và `render_budget_aware=True`. Cả 32 tài liệu khớp giữa mã gốc `92cd661` và N08-FIX `50b0f6b` về ID câu, ID fact, token, TP/FP/FN và độ phủ theo tài liệu.

| S4 | Precision | Recall | Micro-F1 | Phủ 4 mục TV1 / TV4 | Tràn token |
|---|---:|---:|---:|---:|---:|
| N08 lịch sử | 33,42% | 28,90% | 30,9963% | 81,25% / 12,50% | 0/32 |
| Replay mã gốc và N08-FIX | 33,69% | 29,13% | 31,2423% | 81,25% / 12,50% | 0/32 |

Kết quả trước và sau render trùng nhau trong cả hai lượt replay. Token cao nhất là 1.024. Cả 32 tài liệu có bằng chứng và giữ đủ câu cùng facts đã chọn.

So với CSV lịch sử, 31/32 tài liệu khớp tất cả trường xác minh. Tài liệu `sha256:e3d6bff9bf9cae8e54e9c0b8ee4ce6116de153cb42a437698e568f5c8e5624a0` giảm từ 845 xuống 834 token và chuyển từ 5 TP / 10 FP / 13 FN sang 6 TP / 9 FP / 12 FN. Cả hai replay chọn `p20-s4` ở vị trí cuối. Trong cache mới, salience của câu này cao hơn `p29-s11` khoảng 0,00000444. Khi thay đúng câu cuối bằng `p29-s11` để chẩn đoán, renderer tái tạo chính xác 845 token và bộ TP/FP/FN lịch sử. Chênh lệch **+0,2460 điểm phần trăm Micro-F1** phản ánh thay đổi thực tế của evidence so với thống kê lịch sử. Lượt N08 gốc chỉ còn số liệu tổng hợp và CSV theo tài liệu, nên chưa thể xác nhận sai số số học đã đảo thứ hạng. Đối chứng dùng chung cache xác nhận chênh lệch xuất hiện cả ở mã gốc. Cấu hình S4 được giữ nguyên.

### Bundle lịch sử thiếu fingerprint

Bundle cũ chỉ thiếu `source_fingerprint` vẫn render giống hệt qua TV3. Pipeline M4 từ chối tái sử dụng bundle đó trước bước Verifier. Smoke test xác nhận bundle mới xuất từ tài liệu nguồn được chấp nhận và trả `VERIFIED`. Cách tái xuất E4 trên Validation là dùng các hàm TV2 hiện có với `record_path` trỏ đến bản ghi nguồn đã xác minh, `e3_cache` được đọc từ cache E3 và `counter` là `BartphoCounter` dùng tokenizer BARTpho đã khóa phiên bản.

```python
from src.models.extractor.evidence import extract_ranked
from src.models.extractor.infer import salience_scores
from src.models.extractor.records import load_document

record = load_document(record_path)
bundle = extract_ranked(
    record,
    salience_scores(e3_cache["logits"][record["document_id"]]),
    method="bilstm",
    top_k=15,
    token_budget=1024,
    counter=counter,
    section_bonus=0.10,
    fact_policy="canonical_fact_sheet",
)
```

Ghi bundle vào tệp mới. `extract_ranked` tạo fingerprint từ tài liệu nguồn và chọn lại evidence theo E4. CLI `infer` hiện thiếu tham số `section_bonus`; API trên giữ đúng bonus 0,10 mà không tính lại logits E3.

**Bằng chứng.** 77 regression test đạt, 44 checksum lịch sử khớp và các tệp xác minh mới có checksum riêng trong `artifacts/n08-fix/SHA256SUMS.txt`. `before.json` và `after.json` lưu kết quả theo tài liệu, `comparison.json` lưu đối chiếu và `s4_historical_delta.json` ghi ca chênh lệch. Artifacts lịch sử được giữ nguyên. Phạm vi chạy chỉ gồm Validation, không huấn luyện mô hình, không tính lại logits E3 và không chạy N09.
