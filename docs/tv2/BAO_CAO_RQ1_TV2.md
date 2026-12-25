# Bản thảo Báo cáo Học thuật Phần TV2 (RQ1 — Tầng Trích xuất Bằng chứng) & Sổ tay Chấm Blind Eval

> **Phụ trách:** Nguyễn Xuân Bảo (`TV2 — BiLSTM-Attention Evidence Extractor`)  
> **Mục đích:** Dùng trực tiếp để ghép vào chương Phương pháp & Thực nghiệm RQ1 của báo cáo cuối kỳ, kèm checklist chấm **Blind Human Evaluation** khi nhận phiếu ẩn danh từ TV4.

---

## 1. Đặt vấn đề & Câu hỏi nghiên cứu RQ1

Báo cáo tài chính (BCTC) kiểm toán tiếng Việt dài trung bình **50–125 trang** (~`900–2.500` câu và hàng chục bảng số liệu), vượt xa giới hạn ngữ cảnh **`1.024` token** của mô hình sinh `vinai/bartpho-syllable`. Nếu cắt cứng `1.024` token đầu (`M0: Truncate-only`) hoặc chọn `k` câu đầu (`M1: Lead-k`), toàn bộ phần được giữ lại rơi vào bìa báo cáo, mục lục và thông tin hành chính của Ban Giám đốc, làm mất `100%` các bảng BCTC cốt lõi (KQKD, CĐKT, LCTT) và thuyết minh biến động. Ngược lại, phương pháp xếp hạng đồ thị không giám sát (`M2: TF-IDF/TextRank`) thường bị hút về các đoạn tuyên bố chuẩn mực kế toán lặp lại nhiều từ vựng chung nhưng nghèo chỉ tiêu định lượng.

**Câu hỏi nghiên cứu RQ1:** *Trong giới hạn ngân sách cứng `<= 1.024` token đầu vào của BARTpho (đã tính cả prompt, metadata và bảng fact `Decimal`), bộ trích xuất có giám sát **`BiLSTM-Attention` kết hợp đặc trưng cấu trúc tài chính (`M3b`)** có cải thiện đáng kể độ phủ bằng chứng (`Precision`, `Recall@1024`, `F1`) và độ cân bằng 4 nhóm mục thông tin so với `Lead-k` (`M1`), `TextRank` (`M2`) và `BiLSTM` thuần văn bản (`M3a`) hay không?*

---

## 2. Phương pháp Đề xuất tại Tầng Extractor (TV2)

### 2.1. Tạo nhãn Greedy Oracle Extractive cho tập Silver Train
Với mỗi báo cáo thuộc tập Verified Silver Train (`205` báo cáo từ `54` doanh nghiệp phi tài chính, đã qua kiểm chứng số liệu `Decimal`), nhãn câu nhị phân `y_i ∈ {0, 1}` được sinh bằng thuật toán **Greedy Oracle** tối đa hóa đồng thời độ tương đồng từ vựng và độ phủ chỉ tiêu tài chính trong ngân sách `1.024` token:

$$\Delta(s \mid S) = 0{,}5 \cdot \Delta\text{ROUGE-L}(S \cup \{s\}, Y_{\text{gold}}) + 0{,}5 \cdot \Delta\text{FactCov}(S \cup \{s\}, \mathcal{F}_{\text{gold}})$$

Khi hai câu cho mức tăng bằng nhau, thuật toán ưu tiên câu có `source_order` sớm hơn để đảm bảo tính tất định. Trên toàn bộ gói dữ liệu mở rộng (`205 train / 32 validation`), bộ dữ liệu gồm **`299.941` câu có nhãn đã duyệt**, với tỷ lệ lớp dương rất thưa (`2.818` câu dương ở train, tương ứng tỷ lệ âm/dương xấp xỉ **`89,98 : 1`**).

### 2.2. Biểu diễn Cửa sổ Chồng lấn & Quy tắc Cửa sổ Phụ trách (`owning_windows`)
Để xử lý văn bản dài mà không làm đứt ngữ cảnh cục bộ quanh các bảng số liệu, tài liệu được chia thành các cửa sổ **`W = 128` câu** với vùng chồng lấn **`O = 32` câu** (tối đa `128` token/câu; từ vựng `178.446` token chỉ học trên tập `train`, giữ nguyên dấu tiếng Việt và các cụm số kế toán như `1.234,56`, `(12,5%)`).

Để ngăn các câu nằm trong vùng overlap bị tính loss hai lần (gây thiên lệch gradient) hoặc sinh nhiều điểm số mâu thuẫn khi suy luận, TV2 áp dụng quy tắc **`owning_windows` tất định**:
- Với mỗi câu hợp lệ ở vị trí `i` trong cửa sổ có `n` câu thực, đo khoảng cách tới mép cửa sổ `d(i, n) = min(i, n - 1 - i)`.
- Cửa sổ duy nhất có `d(i, n)` lớn nhất (ưu tiên `start` nhỏ hơn khi hòa) được giao quyền **phụ trách** câu đó cho cả hàm mất mát `masked_bce` lúc train lẫn chấm điểm `sigmoid(logit)` lúc inference; các cửa sổ chồng lấn còn lại vẫn giữ câu đó làm ngữ cảnh hai chiều cho BiLSTM.

### 2.3. Kiến trúc `BiLSTM-Attention + 18 Structural Features` (`M3b`)
- **Biểu diễn câu mức từ:** Các token hợp lệ qua tầng Embedding (`d_e = 128`) được gộp bằng **masked mean pooling** thành vector ngữ nghĩa `e_i ∈ R^128`.
- **Ghép đặc trưng cấu trúc tài chính (`18` chiều ở `M3b`):** Trước khi đưa vào BiLSTM, mỗi câu được nối thêm vector `f_i ∈ R^18` gồm:
  1. **Vị trí tương đối (`1` chiều):** `source_order / total_sentences`.
  2. **Nhóm mục BCTC từ TV1 (`5` chiều one-hot):** `KQKD`, `CĐKT`, `LCTT`, `Thuyết minh`, `Khác`.
  3. **Tín hiệu định lượng kế toán (`4` chiều):** mật độ chữ số (`digit_density`), cờ đơn vị tiền tệ (`tỷ`, `triệu`, `đồng`, `VND`, `USD`), cờ tỷ lệ `%`, và cờ số âm trong ngoặc kế toán `(...)`.
  4. **Từ khóa tài chính trọng yếu (`8` chiều):** `doanh thu`, `lợi nhuận`, `tài sản`, `nợ vay`, `lưu chuyển tiền`, `giải trình`, `tồn kho`, `phải thu`.
- **Mã hóa chuỗi & Chấm điểm:** Chuỗi vector câu `(128 + 18 = 146` chiều ở `M3b`, `128` chiều ở `M3a`) đi qua `BiLSTM` 1 tầng (`hidden_size = 64` mỗi chiều → `h_i ∈ R^128`) dùng `pack_padded_sequence`, tiếp theo là tầng **Additive Context Attention** tạo vector ngữ cảnh cửa sổ `c`, ghép `[h_i ; c] ∈ R^256`, Dropout `0,2` và tầng chiếu tuyến tính ra `logit_i`.
- **Điều chuẩn mất cân bằng lớp & Đa dạng mục (`E3 + E4`):**
  - **`pos_weight_mode = "sqrt"`:** Thay vì nhân trọng số dương tuyến tính `N_neg / N_pos ≈ 89,98` (dễ kéo theo nhiều false positives), dùng `sqrt(N_neg / N_pos) ≈ 9,49` giúp cân bằng đồng thời Precision và Recall@1024.
  - **`selection_section_bonus = 0,10`:** Khi chọn tham lam theo ngân sách token BARTpho (`top_k = 15`, `budget = 1.024`), cộng thưởng nhẹ `+0,10` cho câu mở ra một mục BCTC chưa xuất hiện trong tập chọn, sau đó khôi phục đúng thứ tự `source_order` gốc.
- **Đính kèm bảng Fact chuẩn hóa không rò rỉ (`canonical_fact_sheet`):** Với mọi bundle hợp lệ (`status == "OK"`), bộ xuất trích xuất tất định các ô bảng `normalized_candidate` của tài liệu nguồn sang `FactItemV1` (`Decimal`), đồng thời tự suy diễn chính xác **`Decimal` YoY (`%`)** và **Biên lợi nhuận gộp/ròng (`%`)** giữa hai năm liên tiếp cùng đơn vị với đầy đủ cặp `evidence_ids = [cur_cell_id, prev_cell_id]`.

---

## 3. Kết quả Thực nghiệm Nội bộ & Ablation (`M1 / M2 / M3a / M3b`)

Toàn bộ mô hình được huấn luyện trên GPU **RTX 4050 Laptop 6 GiB (`bf16`)** với cùng `seed = 42`, `10` epoch, `batch_size = 4`, `accumulation_steps = 2`, `lr = 1e-3`, chọn checkpoint tốt nhất theo `Micro Recall@1024` trên tập Validation (`32` báo cáo).

### 3.1. Bảng đối chứng & Ablation trên tập Validation (`32` báo cáo, `7` công ty độc lập)

| Cấu hình | Micro P | Micro R@1024 | Micro F1 | Macro F1 | Đủ 4 mục BCTC | Probe 1 Section Cov | Trúng bảng BCTC | Probe 1 Fact R@1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1: Lead-k` | 1,46% | 1,61% | 1,53% | 1,36% | 0/32 (0,0%) | 0,00% | 0/32 (0,0%) | 44,07% |
| `M2: TF-IDF / TextRank` | 3,79% | 3,21% | 3,48% | 3,46% | 11/32 (34,4%) | 0,00% | 28/32 (87,5%) | 44,07% |
| `E1: M3a` (BiLSTM thuần, `pw = 89,98`) | 29,15% | 29,82% | 29,48% | 30,32% | 17/32 (53,1%) | 28,12% | 32/32 (100,0%) | 44,07% |
| `E2: M3b` (+18 Structural, `pw = 89,98`) | 32,55% | 31,65% | 32,09% | 32,80% | 14/32 (43,8%) | — | 32/32 (100,0%) | — |
| `E3: M3b + sqrt pos_weight` (`pw = 9,49`) | 34,08% | 34,86% | 34,47% | 34,55% | 21/32 (65,6%) | — | 32/32 (100,0%) | — |
| **`E3 + E4: M3b + sqrt pw + section_bonus=0,10`** | **34,07%** | **35,55%** | **34,79%** | **35,01%** | **27/32 (84,4%)** | **15,62%** | **32/32 (100,0%)** | **44,07%** |

- **Phân tích kết quả dương & tách bạch nhân quả:**
  1. `BiLSTM-Attention` thuần (`M3a`) tăng Micro F1 gấp **8,5 lần** so với `TextRank` (`29,48%` so với `3,48%`) và nâng tỷ lệ trúng trang bảng BCTC chính lên **`100%` (`32/32`)**.
  2. Riêng việc bổ sung **18 đặc trưng cấu trúc tài chính (`E2`)** cải thiện Micro F1 thêm **`+2,61` điểm %** (`29,48% → 32,09%`); trong khi bước nhảy độ phủ đủ 4 mục BCTC (`53,1% → 84,4%`) đến từ sự kết hợp với điều chuẩn **`sqrt pos_weight` (`E3`)** và thưởng đa dạng mục **`section_bonus = 0,10` (`E4`)**. Lưu ý chỉ số `Probe 1 Section Cov` theo từ khóa nguyên nhân/rủi ro của TV4 trên câu trích xuất còn thấp (`28,12%` ở `M3a`, `15,62%` ở `M3b`) vì `section_bonus` ưu tiên phủ đủ 4 bảng/mục TV1 (`KQKD`, `CĐKT`, `LCTT`, `Thuyết minh`) thay vì dồn nhiều câu vào riêng phần giải trình.
- **Báo cáo trung thực kết quả âm:** Thử nghiệm phạt trùng lặp từ vựng Jaccard (`δ = 0,15`) làm tụt Micro F1 của `M3b` từ `32,09%` xuống `28,95%` (`-3,14` điểm %). Nguyên nhân là các câu BCTC hợp lệ thuộc cùng một kỳ kiểm toán tự nhiên chia sẻ mật độ cao các cụm thuật ngữ chuẩn mực (*"doanh thu thuần về bán hàng và cung cấp dịch vụ"*, *"tại ngày 31 tháng 12 năm..."*); phạt trùng từ vựng vô tình loại bỏ các câu mang chỉ tiêu khác nhau nhưng chung khung ngữ pháp kế toán. Nhóm đã loại bỏ cơ chế này khỏi cấu hình chính thức.

### 3.2. Kiểm toán Khả năng Tổng quát hóa trên `30` Báo cáo Gold Test Đóng băng (`10` Công ty Mới)
Trên 30 mẫu Gold Test đã khóa SHA-256 (không tinh chỉnh lại bất kỳ siêu tham số nào):
- **100% (`120/120` bundle của cả 4 phương pháp)** nằm gọn trong ngân sách `<= 1.024` token BARTpho sau khi TV3 đóng gói đầy đủ prompt + metadata + bảng fact (`0` ca `NO_EVIDENCE`, `0` ca tràn ngân sách).
- **`M3b` giữ vững `30/30 (100,0%)` báo cáo trúng trang bảng BCTC chính** và đạt **`21/30 (70,0%)` báo cáo phủ đủ 4 mục BCTC của TV1** (so với `M3a` `46,7%`, `TextRank` `13,3%`, `Lead-k` `0,0%`; theo tiêu chí từ khóa `Probe 1 Section Cov` của TV4 lần lượt là `6,7%` ở `M3b` và `13,3%` ở `M3a`), cho thấy tổ hợp `M3b + sqrt pos_weight + section_bonus` tổng quát hóa nhất quán sang các doanh nghiệp mới.

---

## 4. Sổ tay Chấm Điểm Blind Human Evaluation dành cho TV2

Khi TV4 gửi gói chấm ẩn danh (`System_A`, `System_B`, `System_C` theo mẫu `tests/fixtures/blind_eval_template.json`), thực hiện đúng 4 bước kiểm tra nhanh cho mỗi báo cáo:

1. **Trục `factuality` (1–5):** Đối chiếu mọi con số, dấu âm/lỗ, đơn vị (`tỷ/triệu/nghìn đồng`, `%`) và kỳ (`202X`) với `fact_sheet.json` / BCTC gốc:
   - `5`: đúng 100% số, dấu, đơn vị, kỳ và YoY/Margin; `4`: chỉ lệch làm tròn rất nhỏ; `3`: thiếu đơn vị/kỳ ở 1 câu phụ; `2`: sai >= 1 con số hoặc đảo dấu/sai YoY; `1`: bịa nhiều số liệu.
2. **Trục `completeness` (1–5):** Kiểm đủ 4 mục đúng thứ tự (`business_results` → `financial_position_and_cash_flow` → `main_drivers` → `risks_and_watch_items`) và đếm tổng số từ trong khung **`250–400` từ**.
3. **Trục `coherence` (1–5):** Kiểm tra văn phong tài chính tiếng Việt, không lặp cụm từ/câu máy móc do beam search.
4. **Trục `analytical_utility` (1–5):** Mục `main_drivers` chỉ nhận `4–5` điểm khi nêu nguyên nhân có thật trong thuyết minh **hoặc** tuyên bố trung thực *"chưa có giải trình trong tài liệu nguồn"* (tuyệt đối trừ xuống `1–2` nếu tự suy diễn nguyên nhân ngoài văn bản hoặc đưa lời khuyên mua/bán cổ phiếu).
