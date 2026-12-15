# Kế hoạch thực nghiệm & Kiểm thử học thuật (v2)

Tài liệu này quy định chi tiết thiết kế thí nghiệm cho phiên bản v2 nhằm chứng minh một cách khách quan hiệu quả của kiến trúc hai giai đoạn `BiLSTM-Attention → BARTpho` kết hợp `Numerical Verifier`, đồng thời phân rã sai sót ở tầng trung gian giữa hai mô hình.

---

## 1. Thiết kế bộ dữ liệu thực nghiệm (Silver Train + Gold Test)

### 1.1 Phân chia tập dữ liệu
- **Nguồn:** `ViFinQA` / `TiniX` (doanh nghiệp phi tài chính sàn HOSE/VN100, loại bỏ ngân hàng, bảo hiểm, chứng khoán).
- **Quy tắc chống rò rỉ:** Chia tuyệt đối theo `company_id`. Mọi báo cáo của cùng một doanh nghiệp (qua các năm khác nhau) chỉ nằm trong đúng 1 split.

| Split | Số lượng | Chuẩn nhãn | Mục đích |
|---|---:|---|---|
| `train` | 200 – 300 | **Verified Silver** (lọc 100% qua TV4 Verifier + audit tay 15–20%) | Huấn luyện BiLSTM & fine-tune BARTpho |
| `validation` | ~30 | **Human-reviewed** | Early stopping, chọn checkpoint & hyperparameter |
| `test` | 30 – 50 *(tối thiểu 30)* | **100% Gold** (double-blind + TV4 adjudicate & freeze SHA-256) | Đánh giá cuối cùng M0–M5 và Diagnostic Probes |

### 1.2 Quy trình tạo nhãn Silver cho tập Train
1. **Extractive Labels (`gold_extractive_ids`) — Greedy Oracle:**
   - Với mỗi báo cáo và bản tóm tắt tham chiếu, thực hiện chọn tham lam từng câu sao cho mỗi bước tăng tối đa tổng hợp `0.5 * ROUGE-L_gain + 0.5 * Gold_Fact_Coverage_gain`, dừng khi đạt ngưỡng ngân sách hoặc không còn cải thiện.
   - Đảm bảo mỗi mẫu có ít nhất 1 `sentence_id` hợp lệ và lưu đầy đủ `cell_id` của các bảng chứa số liệu.
2. **Abstractive Labels (`gold_summary` + `facts`) — Rejection Sampling:**
   - Đầu vào sinh nháp chỉ gồm **Structured Fact Sheet (`Decimal`)** do TV1 trích từ bảng + đoạn thuyết minh/giải trình đã tách.
   - Bản nháp bắt buộc đi qua `scripts/annotation/validate_annotations.py` (TV4 Verifier).
   - **Điều kiện chấp nhận:** `valid == True`, `verifier_status == "VERIFIED"`, đủ 4 mục, độ dài nằm trong `[250, 400]` từ.
   - **Audit chất lượng tập Silver:** Chọn ngẫu nhiên 15–20% số mẫu Silver Train (khoảng 30–50 mẫu) để con người chấm nhanh theo rubric Factuality & Completeness, ghi rõ tỷ lệ nhiễu vào báo cáo để đảm bảo tính trung thực khoa học.

---

## 2. Ma trận đối chứng mô hình (M0 → M5)

Để kết luận về `BiLSTM-Attention` có giá trị học thuật, **mọi cấu hình từ M0 đến M5 bắt buộc giữ cố định**:
- Cùng tập `train` / `validation` / `test` (cùng manifest SHA-256).
- Cùng mô hình nền `vinai/bartpho-syllable` và cùng ngân sách đầu vào tối đa **1.024 token** (`max_input_tokens = 1024`).
- Cùng siêu tham số fine-tune cơ bản (seed cố định `42`, mixed precision `bf16`/`fp16`, decoding `do_sample=False`, `num_beams=4`, `no_repeat_ngram_size=3`).

| Mã | Pipeline | Đặc điểm đầu vào cho BARTpho | Điểm kiểm chứng |
|---|---|---|---|
| **M0** | `Truncate-only → BARTpho` | Lấy thẳng 1.024 token đầu tiên của tài liệu | Đo mức độ mất thông tin do giới hạn context length |
| **M1** | `Lead-k → BARTpho` | Chọn các câu đầu theo budget 1.024 token | Baseline heuristic đơn giản |
| **M2** | `TF-IDF/TextRank → BARTpho` | Chọn câu theo đồ thị từ vựng không giám sát | Baseline extractive không cần huấn luyện |
| **M3** | `BiLSTM-Attention (+ Structural Features) → BARTpho` | Chọn câu từ BiLSTM train-from-scratch có đặc trưng mục/vị trí/số liệu | **Mô hình đề xuất chính** (có chạy phụ `M3a`: BiLSTM thuần vs `M3b`: BiLSTM + Structural Features) |
| **M4** | `M3 + Numerical Verifier (max 1 retry)` | Dùng checkpoint M3 + feedback verifier khi có claim lỗi | Chứng minh hiệu quả cổng an toàn số liệu |
| **M5** | `Oracle/Gold Evidence → BARTpho` | Đưa đúng tập bằng chứng chuẩn (`gold_extractive_ids` + `facts`) | **Upper Bound** tách biệt giới hạn của BARTpho với lỗi từ Extractor |
| **M6** *(tùy chọn)* | `Multi-Agent LLM + Python Verifier Tool` | Agent đọc bảng + Agent viết + Tool kiểm số | Đối chứng tham khảo về chất lượng vs chi phí, độ trễ và chạy cục bộ |

---

## 3. Đặc tả 4 bộ test chẩn đoán trung gian (Diagnostic Probes giữa TV2 & TV3)

Các probe này chạy trực tiếp trên tập **Gold Test** (đối chiếu `EvidenceBundleV1` đầu ra của TV2 với `SummaryDraftV1` đầu ra của TV3 và kết quả kiểm chứng của TV4).

### Probe 1 — Information Bottleneck & Section Balance (Đánh giá riêng tầng TV2)
- **Mục tiêu:** Đo xem `EvidenceBundleV1` có bị mất thông tin cốt lõi trước khi đến tay BARTpho hay không.
- **Chỉ số:**
  - `Gold Fact Recall@1024`: Tỷ lệ chỉ tiêu bắt buộc (Doanh thu, LNST, Tổng tài sản, Nợ vay, CFO, biến động YoY) có mặt trong `EvidenceBundleV1`.
  - `Sentence Recall@1024` & `F1`: So sánh với `gold_extractive_ids`.
  - `Section Coverage Rate`: Tỷ lệ báo cáo mà `EvidenceBundleV1` chứa bằng chứng cho **đủ cả 4 mục** (KQKD, CĐKT/LCTT, Giải trình, Rủi ro) thay vì dồn hết vào 1 mục.

### Probe 2 — Error Attribution Matrix (Phân rã lỗi liên tầng A / B / C)
- **Mục tiêu:** Với mọi claim số bị TV4 Verifier gắn nhãn lỗi (`conflict`, `unsupported`, `wrong_period`, `ambiguous_unit`), tự động truy ngược vào `EvidenceBundleV1` để gán 1 trong 3 nhãn nguyên nhân:
  - **Loại A — Extraction Miss (Lỗi TV2):** Số liệu đúng **không tồn tại** trong `EvidenceBundleV1` (cả câu lẫn table facts) → TV3 bị ép đoán hoặc bỏ sót.
  - **Loại B — Generation Distortion (Lỗi TV3):** Số liệu đúng **có mặt đầy đủ** (đúng giá trị, đơn vị, kỳ) trong `EvidenceBundleV1`, nhưng TV3 vẫn chép sai, đổi dấu, gán nhầm kỳ hoặc tính sai %.
  - **Loại C — Context / Unit Severance (Lỗi giao tiếp TV2 ↔ TV3):** Giá trị số có mặt trong `EvidenceBundleV1`, nhưng ngữ cảnh bắt buộc (tiêu đề bảng chứa đơn vị `triệu đồng`/`tỷ đồng`, cột năm `2023`/`2024`, hoặc nhãn `hợp nhất`/`riêng lẻ`) bị TV2 loại bỏ khi cắt câu.
- **Đầu ra:** Bảng tỷ trọng `% Loại A / % Loại B / % Loại C` cho từng cấu hình M1, M2, M3.

### Probe 3 — Noise Injection Robustness (Đo độ nhạy nhiễu của TV3)
- **Mục tiêu:** Đo mức độ suy giảm độ trung thực của `BARTpho` khi đầu vào bị nhiễu (mô phỏng trường hợp Extractor chọn nhầm câu phụ).
- **Cách chạy:** Lấy `Oracle EvidenceBundle` (M5), lần lượt trộn thêm **0%, 10%, 25%, 50%** số câu nhiễu có chứa số liệu (lấy từ thuyết minh phụ hoặc năm cũ của chính tài liệu đó, vẫn giữ trong khung 1.024 token), sau đó đo đường cong suy giảm của `Number Precision` và `Unsupported Claim Rate`.

### Probe 4 — Counterfactual / Perturbation Check (Kiểm tra học thuộc lòng)
- **Mục tiêu:** Xác minh `BARTpho` thực sự tổng hợp dựa trên `EvidenceBundleV1` chứ không ghi nhớ số liệu từ tập train hoặc pretraining.
- **Cách chạy:** Trên ít nhất 10 mẫu test, nhân hoặc cộng có kiểm soát 2 chỉ số chính trong `EvidenceBundleV1` (ví dụ: nhân đôi `revenue` và đổi dấu `cfo`) rồi chạy lại inference (greedy decode).
- **Chỉ số (`Evidence Faithfulness Rate`):** Tỷ lệ mẫu mà bản tóm tắt mới cập nhật đúng theo con số đã chỉnh sửa. Ngưỡng kỳ vọng: **≥ 85%**.

---

## 4. Khung bảng kết quả chuẩn cho báo cáo cuối kỳ

### Bảng 1 — So sánh hiệu năng tổng hợp trên tập Gold Test (N ≥ 30)
| Hệ thống | Fact Recall@1024 | ROUGE-1 / 2 / L | BERTScore | Format Pass (%) | Number Precision (%) | Unsupported Rate (%) | Rejection Rate (%) | Độ trễ TB (s/doc) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| M0 (Truncate + BARTpho) | | | | | | | | |
| M1 (Lead-k + BARTpho) | | | | | | | | |
| M2 (TextRank + BARTpho) | | | | | | | | |
| M3a (BiLSTM thuần + BARTpho) | | | | | | | | |
| M3b (BiLSTM + Structural + BARTpho) | | | | | | | | |
| M4 (M3b + Verifier & 1-Retry) | | | | | | | | |
| M5 (Oracle Evidence + BARTpho) | | | | | | | | |
| *(M6 - Multi-Agent LLM, nếu chạy)* | | | | | | | | |

### Bảng 2 — Phân rã nguyên nhân lỗi (Probe 2)
| Hệ thống | Tổng số claim lỗi | Loại A: Extraction Miss (%) | Loại B: Generation Distortion (%) | Loại C: Context/Unit Severance (%) |
|---|---:|---:|---:|---:|
| M1 (Lead-k) | | | | |
| M2 (TextRank) | | | | |
| M3b (BiLSTM + Structural) | | | | |

---

## 5. Ước lượng tài nguyên & Thời gian chạy

| Khối việc | Phần cứng khuyến nghị | Thời gian ước lượng |
|---|---|---|
| Train `BiLSTM-Attention` (M3a + M3b, 200–300 mẫu) | RTX 4050 (6GB) hoặc Colab T4/L4 | 15 – 45 phút |
| Fine-tune 5 bản `BARTpho` (M0, M1, M2, M3, M5) | Colab Pro L4 / A100 *(hoặc T4)* | 1 – 1.5 giờ *(T4: 2.5 – 3.5 giờ)* |
| Inference + Verifier + Retry + 4 Probes trên 30–50 mẫu test | Colab Pro L4 / A100 *(hoặc T4)* | 20 – 60 phút |
| **Tổng thời gian chạy thực nghiệm (đã gồm debug/chạy lại)** | **Colab Pro L4/A100** | **~4 – 6 giờ** *(T4: ~8 – 12 giờ)* |
