# HƯỚNG DẪN GÁN NHÃN & KIỂM SOÁT CHẤT LƯỢNG (ANNOTATION GUIDELINE)

**Dự án:** Tóm tắt báo cáo tài chính tiếng Việt (Doanh nghiệp phi tài chính thuộc VN30/VN100 trên sàn HOSE)  
**Vai trò phụ trách:** Verification & Evaluation Lead (TV4)  
**Phạm vi bộ dữ liệu (v2):** 260–380 Báo cáo tài chính (200–300 Verified Silver Train, ~30 Validation, 30–50 Gold Test — tối thiểu 30 mẫu Test)

---

## 1. Quy trình gán nhãn & Kiểm soát chất lượng

Để đảm bảo tính khách quan, độ chính xác tuyệt đối về số liệu tài chính và tránh rò rỉ dữ liệu (data leakage) khi đánh giá mô hình, quy trình gán nhãn được phân tách nghiêm ngặt theo từng tập dữ liệu (chia tuyệt đối theo `company_id`):

### 1.1. Tập Train (200–300 mẫu — Verified Silver + Human Audit)
- **Quy trình tạo nhãn Silver có kiểm soát:**
  1. TV1 xuất **Structured Fact Sheet (`Decimal`)** từ bảng BCTC kèm các đoạn thuyết minh trọng yếu.
  2. Nhãn extractive (`gold_extractive_ids`) được tạo bằng **Greedy Oracle Extractive Labeling** (tối đa hóa `ROUGE-L + Fact Coverage`).
  3. Bản nháp tóm tắt (`gold_summary`) chỉ được sinh dựa trên Fact Sheet + thuyết minh, sau đó **bắt buộc đi qua TV4 Numerical Verifier** (`validate_annotations.py`). Chỉ các mẫu đạt **100% `VERIFIED`**, đủ 4 mục và đúng khung 250–400 từ mới được đưa vào tập Train.
- **Audit thủ công:** Nhóm chọn ngẫu nhiên **15–20%** số mẫu Silver Train để con người kiểm tra chéo theo rubric và báo cáo tỷ lệ nhiễu ước lượng trong báo cáo cuối kỳ.

### 1.2. Tập Validation (~30 mẫu) & Tập Test (30–50 mẫu, tối thiểu 30 — 100% Gold)
- **Gán nhãn mù đôi (Double-blind annotation — bắt buộc cho tập Test):** 2 thành viên gán nhãn độc lập trên cùng một tài liệu (mỗi thành viên trong nhóm 5 người phụ trách gán chính 6 mẫu + kiểm chéo 6 mẫu). Tuyệt đối **không** xem, trao đổi hoặc tham khảo kết quả của nhau trong quá trình làm việc.
- **Đối chiếu và đóng băng (Adjudication & Freeze):** TV4 thu thập cả 2 bản gán nhãn, đối chiếu từng trường (`facts`, `gold_extractive_ids`, `gold_summary`), tính Cohen's Kappa, xử lý các điểm khác biệt dựa trên tài liệu gốc và quy chuẩn trong tài liệu này. Sau khi hoàn tất, TV4 tiến hành **đóng băng nhãn (freeze SHA-256)** trước khi chạy đánh giá M0–M5. Tuyệt đối không dùng bản sinh tự động chưa qua người kiểm định làm nhãn Test, và không ai được phép chỉnh sửa tập Validation/Test sau khi đã đóng băng.

### 1.3. Quy tắc sử dụng LLM / BARTpho tạo nháp
- Cho phép sử dụng LLM hoặc mô hình BARTpho để tạo bản nháp gợi ý nhằm tăng tốc độ gán nhãn cho tập Train.
- **Quy tắc bắt buộc:** Bản nháp từ mô hình **chỉ mang tính chất tham khảo**. Người gán nhãn **tuyệt đối phải đối chiếu từng con số, đơn vị, dấu âm/dương và nguyên nhân** với BCTC gốc. Mọi số liệu sai lệch hoặc bịa đặt (hallucination) từ mô hình phải bị loại bỏ hoàn toàn trước khi gửi duyệt.

---

## 2. Cách chọn câu/ô bảng quan trọng (`gold_extractive_ids`) và giới hạn độ dài (`gold_summary`)

### 2.1. Nguyên tắc chọn `gold_extractive_ids`
- Chỉ gán nhãn các **câu, đoạn văn bản (trong Thuyết minh/Giải trình)** hoặc **ô bảng (trong Bảng cân đối kế toán, Báo cáo kết quả hoạt động kinh doanh, Báo cáo lưu chuyển tiền tệ)** thực sự đóng vai trò làm **bằng chứng trực tiếp** cho các thông tin xuất hiện trong `gold_summary`.
- **Tuyệt đối không** đánh dấu tràn lan toàn bộ trang PDF hoặc toàn bộ bảng biểu. Mỗi nhận định hoặc con số trong `gold_summary` phải truy xuất ngược được đến ít nhất một ID trong `gold_extractive_ids`.

### 2.2. Cấu trúc và giới hạn độ dài `gold_summary`
- **Độ dài bắt buộc:** Tổng số từ của toàn bộ `gold_summary` (tính cả 4 mục, không tính tên key JSON nếu lưu dạng object) phải nằm trong khoảng **250 – 400 từ** (tính theo từ tiếng Việt tách bằng khoảng trắng).
- **Cấu trúc 4 mục cố định theo đúng thứ tự:**
  1. `business_results` (**Kết quả kinh doanh**): Trình bày Doanh thu thuần, Lợi nhuận gộp, Lợi nhuận sau thuế (LNST), Biên lợi nhuận gộp, Biên lợi nhuận ròng và mức tăng/giảm so với cùng kỳ năm trước (YoY).
  2. `financial_position_and_cash_flow` (**Tình hình tài chính & Dòng tiền**): Trình bày Tổng tài sản, Nợ phải trả / Tổng nợ vay (ngắn hạn + dài hạn), Vốn chủ sở hữu (nếu cần tính đòn bẩy) và Lưu chuyển tiền thuần từ hoạt động kinh doanh (CFO).
  3. `main_drivers` (**Nguyên nhân biến động chính**): Nêu các động lực/nguyên nhân chính dẫn đến biến động doanh thu hoặc lợi nhuận (tuân thủ nghiêm ngặt Mục 4).
  4. `risks_and_watch_items` (**Điểm lưu ý / Rủi ro**): Nêu các chỉ báo rủi ro tài chính hoặc điểm cần theo dõi (tuân thủ nghiêm ngặt Mục 5).

---

## 3. Công thức tính toán, quy tắc đơn vị và làm tròn (`facts`)

### 3.1. Công thức chuẩn
- **Tăng trưởng YoY (%):**
  $$\text{YoY (\%)} = \frac{\text{Giá trị kỳ này} - \text{Giá trị cùng kỳ}}{\lvert \text{Giá trị cùng kỳ} \rvert} \times 100\%$$
  - *Xử lý trường hợp đặc biệt:*
    - Nếu **cùng kỳ âm**: Vẫn chia cho trị tuyệt đối `|Giá trị cùng kỳ|` để phản ánh đúng chiều cải thiện (ví dụ: lỗ 100 tỷ lên lãi 50 tỷ $\rightarrow$ `(50 - (-100)) / 100 * 100% = +150%`, hoặc ghi rõ "chuyển từ lỗ sang lãi").
    - Nếu **cùng kỳ bằng 0**: Không tính tỷ lệ % (tránh lỗi chia cho 0), ghi nhận giá trị tuyệt đối thay đổi và mô tả bằng chữ (ví dụ: "tăng từ 0 lên X tỷ đồng").
- **Biên lợi nhuận gộp (%):**
  $$\text{Biên lợi nhuận gộp (\%)} = \frac{\text{Lợi nhuận gộp}}{\text{Doanh thu thuần}} \times 100\%$$
- **Biên lợi nhuận ròng (%):**
  $$\text{Biên lợi nhuận ròng (\%)} = \frac{\text{Lợi nhuận sau thuế}}{\text{Doanh thu thuần}} \times 100\%$$

### 3.2. Quy tắc chuẩn hóa đơn vị, kiểu dữ liệu và làm tròn
- **Chuẩn hóa đơn vị:** BCTC gốc có thể dùng `đồng`, `nghìn đồng`, `triệu đồng` hoặc `tỷ đồng`. Khi đưa vào `gold_summary`, ưu tiên quy đổi thống nhất về **tỷ đồng** (hoặc **triệu đồng** nếu quy mô quá nhỏ) và ghi rõ đơn vị.
- **Số âm:** Trên BCTC, số âm thường nằm trong ngoặc đơn `(...)`, ví dụ `(125.400.000)`. Khi lưu vào `facts`, phải chuyển thành dấu trừ `-` (ví dụ `"-125400000"`).
- **Kiểu dữ liệu trong `facts`:** Lưu giá trị dưới dạng **chuỗi số chuẩn hóa (`Decimal`/string)**, tuyệt đối **không dùng kiểu `float`** để tránh sai số dấu phẩy động. Không chứa dấu phân cách hàng nghìn (dấu chấm/phẩy) trong chuỗi số chuẩn hóa.
- **Quy tắc làm tròn khi hiển thị trong `gold_summary`:**
  - Số tiền (tỷ đồng): Làm tròn **1 hoặc 2 chữ số thập phân** (nhất quán trong cùng một bản tóm tắt).
  - Tỷ lệ phần trăm (%): Làm tròn **1 hoặc 2 chữ số thập phân** (ví dụ: `15,4%` hoặc `15,42%`).

### 3.3. Quy tắc lưu phép tính suy diễn trong `facts`
Nếu một con số xuất hiện trong `gold_summary` là kết quả của phép tính (ví dụ: tăng trưởng YoY, biên lợi nhuận, tổng nợ vay = nợ ngắn hạn + nợ dài hạn), trường `facts` **bắt buộc phải lưu đồng thời**:
1. Các **fact nguồn** (trích xuất trực tiếp từ ô bảng, kèm `source_id`, `raw_text`, `normalized_value`, `unit`).
2. **Fact tính toán** (kèm `derived: true`, `formula` ghi rõ biểu thức phép tính, `input_fact_ids` tham chiếu đến các fact nguồn, và `normalized_value` là kết quả).

---

## 4. Điều kiện đưa nguyên nhân biến động vào `main_drivers`

- **Nguyên tắc chống bịa đặt (Zero Hallucination):** Chỉ được phép đưa vào `main_drivers` những nguyên nhân có **dẫn chiếu trực tiếp** từ:
  1. Công văn giải trình biến động lợi nhuận (kèm theo BCTC).
  2. Thuyết minh BCTC trọng yếu hoặc Báo cáo của Ban Giám đốc nằm trong cùng bộ tài liệu.
- **Nghiêm cấm:** Tuyệt đối không tự suy diễn nguyên nhân dựa trên kiến thức nền (ví dụ: tự đoán do giá dầu tăng, do lãi suất chung) hoặc tin tức bên ngoài không có trong tài liệu.
- **Trường hợp không có giải trình:** Nếu tài liệu nguồn không nêu nguyên nhân biến động, bắt buộc ghi nguyên văn cụm từ:  
  `chưa có giải trình trong tài liệu nguồn`

---

## 5. Ngưỡng và tiêu chí chọn điểm lưu ý / rủi ro (`risks_and_watch_items`)

Mọi điểm lưu ý/rủi ro đều phải có **bằng chứng định lượng hoặc định tính rõ ràng trên BCTC**. Annotator kiểm tra theo các ngưỡng gợi ý sau:

1. **Hàng tồn kho (HTK) tăng đột biến:** HTK cuối kỳ tăng **> 20%** so với đầu năm (hoặc cùng kỳ), hoặc tốc độ tăng HTK nhanh hơn tốc độ tăng doanh thu thuần.
2. **Khoản phải thu tăng đột biến:** Tổng các khoản phải thu (ngắn hạn + dài hạn) tăng **> 20%** hoặc tăng nhanh hơn tốc độ tăng doanh thu thuần (dấu hiệu chiếm dụng vốn hoặc khó thu hồi).
3. **Chi phí lãi vay tăng mạnh:** Chi phí lãi vay tăng **> 20%** YoY hoặc chiếm tỷ trọng lớn làm bào mòn lợi nhuận hoạt động.
4. **Đòn bẩy tài chính cao:** Tỷ lệ $\frac{\text{Tổng nợ vay}}{\text{Vốn chủ sở hữu}} > 1,0$ (hoặc `> 100%`), hoặc có xu hướng tăng mạnh so với đầu kỳ.
5. **Dòng tiền kinh doanh âm:** Lưu chuyển tiền thuần từ hoạt động kinh doanh (CFO) **< 0**, đặc biệt đáng lưu ý khi doanh nghiệp báo lãi kế toán dương nhưng dòng tiền âm.
6. **Rủi ro định tính khác:** Ý kiến kiểm toán ngoại trừ/nhấn mạnh, kiện tụng trọng yếu, hoặc tài sản ngắn hạn nhỏ hơn nợ ngắn hạn (hệ số thanh toán hiện hành < 1).

*Lưu ý:* Nếu doanh nghiệp có tình hình tài chính lành mạnh và không chạm bất kỳ ngưỡng rủi ro nào ở trên, có thể ghi nhận ngắn gọn các chỉ số an toàn (ví dụ: dòng tiền dương, đòn bẩy thấp) hoặc nêu điểm cần theo dõi nhẹ nhất có bằng chứng.

---

## 6. Xử lý số liệu điều chỉnh, hợp nhất/riêng lẻ và bằng chứng mâu thuẫn

### 6.1. Phân biệt loại báo cáo và kỳ báo cáo
- Phân biệt rõ **Báo cáo tài chính Hợp nhất (`consolidated`)** và **Báo cáo tài chính Riêng lẻ (`separate`)**. Mặc định ưu tiên sử dụng BCTC Hợp nhất nếu doanh nghiệp có công ty con.
- Phân biệt rõ kỳ báo cáo: **Quý (`quarter`)**, **Lũy kế từ đầu năm (`ytd`)**, và **Cả năm (`annual`)**.
- **Quy tắc bất biến:** Tuyệt đối **không** so sánh YoY chéo loại báo cáo (ví dụ: lấy Hợp nhất kỳ này so với Riêng lẻ cùng kỳ) hoặc lệch độ dài kỳ (ví dụ: lấy Quý 2 so với Lũy kế 6 tháng).

### 6.2. Số liệu điều chỉnh hồi tố và sau kiểm toán
- Nếu có sự khác biệt giữa BCTC tự lập và BCTC đã kiểm toán/soát xét, **luôn ưu tiên sử dụng số liệu sau kiểm toán/soát xét**.
- Nếu kỳ trước có **điều chỉnh hồi tố (restated)** được ghi nhận trên cột so sánh của BCTC kỳ này, sử dụng **số liệu đã điều chỉnh hồi tố** trên cột so sánh của BCTC mới nhất để tính YoY, đồng thời ghi chú rõ trong `facts`.

### 6.3. Xử lý bằng chứng mâu thuẫn
- Khi phát hiện số liệu giữa các bảng (ví dụ: Bảng cân đối kế toán và Lưu chuyển tiền tệ) hoặc giữa bảng và Thuyết minh mâu thuẫn nhau (không khớp cộng trừ, sai lệch số liệu):
  1. Annotator **không tự ý sửa hoặc chọn bừa**.
  2. Gắn cờ `conflict: true` và ghi rõ vị trí mâu thuẫn (`source_id` của cả hai nơi).
  3. Chuyển cho **TV4** phân xử dựa trên nguyên tắc kế toán và tài liệu gốc.

---

## 7. Ví dụ minh họa End-to-End

Dưới đây là một ví dụ hoàn chỉnh cho một doanh nghiệp sản xuất giả định (Công ty Cổ phần Sản xuất ABC - Kỳ báo cáo: Quý 4/2025, Hợp nhất).

### 7.1. Trích đoạn số liệu BCTC mẫu
- **Bảng KQKD (ID: `tbl_is`):**
  - Doanh thu thuần Q4/2025 (`tbl_is_r1_c1`): `1.000.000` triệu đồng | Q4/2024 (`tbl_is_r1_c2`): `800.000` triệu đồng.
  - Lợi nhuận gộp Q4/2025 (`tbl_is_r3_c1`): `250.000` triệu đồng | Q4/2024 (`tbl_is_r3_c2`): `180.000` triệu đồng.
  - Chi phí lãi vay Q4/2025 (`tbl_is_r6_c1`): `25.000` triệu đồng | Q4/2024 (`tbl_is_r6_c2`): `15.000` triệu đồng.
  - Lợi nhuận sau thuế Q4/2025 (`tbl_is_r10_c1`): `120.000` triệu đồng | Q4/2024 (`tbl_is_r10_c2`): `80.000` triệu đồng.
- **Bảng CĐKT (ID: `tbl_bs`):**
  - Tổng tài sản tại 31/12/2025 (`tbl_bs_r1_c1`): `5.200.000` triệu đồng.
  - Hàng tồn kho tại 31/12/2025 (`tbl_bs_r4_c1`): `1.300.000` triệu đồng | tại 01/01/2025 (`tbl_bs_r4_c2`): `1.000.000` triệu đồng.
  - Nợ phải trả tại 31/12/2025 (`tbl_bs_r10_c1`): `3.100.000` triệu đồng.
  - Vay và nợ thuê tài chính ngắn hạn (`tbl_bs_r11_c1`): `1.200.000` triệu đồng; dài hạn (`tbl_bs_r15_c1`): `1.100.000` triệu đồng.
  - Vốn chủ sở hữu (`tbl_bs_r20_c1`): `2.100.000` triệu đồng.
- **Bảng LCTT (ID: `tbl_cf`):**
  - Lưu chuyển tiền thuần từ HĐKD Q4/2025 (`tbl_cf_r5_c1`): `(45.000)` triệu đồng.
- **Công văn giải trình (ID: `doc_exp_p1`):**
  - *"Doanh thu thuần và lợi nhuận sau thuế tăng trưởng mạnh nhờ sản lượng tiêu thụ thép xây dựng tăng 18% và giá nguyên liệu đầu vào giảm 5% so với cùng kỳ."* (`doc_exp_p1_s2`)

### 7.2. Danh sách `facts` (trích yếu)
```json
[
  {
    "fact_id": "f_rev_cur",
    "source_id": "tbl_is_r1_c1",
    "raw_text": "1.000.000",
    "normalized_value": "1000",
    "unit": "tỷ đồng",
    "derived": false
  },
  {
    "fact_id": "f_rev_prev",
    "source_id": "tbl_is_r1_c2",
    "raw_text": "800.000",
    "normalized_value": "800",
    "unit": "tỷ đồng",
    "derived": false
  },
  {
    "fact_id": "f_rev_yoy",
    "derived": true,
    "formula": "(f_rev_cur - f_rev_prev) / |f_rev_prev| * 100",
    "input_fact_ids": ["f_rev_cur", "f_rev_prev"],
    "normalized_value": "25.0",
    "unit": "%"
  },
  {
    "fact_id": "f_cfo_cur",
    "source_id": "tbl_cf_r5_c1",
    "raw_text": "(45.000)",
    "normalized_value": "-45",
    "unit": "tỷ đồng",
    "derived": false
  },
  {
    "fact_id": "f_total_debt",
    "derived": true,
    "formula": "tbl_bs_r11_c1 + tbl_bs_r15_c1",
    "input_fact_ids": ["f_st_debt", "f_lt_debt"],
    "normalized_value": "2300",
    "unit": "tỷ đồng"
  }
]
```

### 7.3. Danh sách `gold_extractive_ids`
```json
[
  "tbl_is_r1_c1", "tbl_is_r1_c2", "tbl_is_r3_c1", "tbl_is_r3_c2",
  "tbl_is_r6_c1", "tbl_is_r6_c2", "tbl_is_r10_c1", "tbl_is_r10_c2",
  "tbl_bs_r1_c1", "tbl_bs_r4_c1", "tbl_bs_r4_c2", "tbl_bs_r10_c1",
  "tbl_bs_r11_c1", "tbl_bs_r15_c1", "tbl_bs_r20_c1", "tbl_cf_r5_c1",
  "doc_exp_p1_s2"
]
```

### 7.4. Bản `gold_summary` mẫu (Độ dài thực tế: 268 từ)

- **business_results:**  
  Trong quý 4/2025, Công ty Cổ phần Sản xuất ABC ghi nhận kết quả kinh doanh tăng trưởng tích cực. Doanh thu thuần đạt 1.000 tỷ đồng, tăng 25,0% so với mức 800 tỷ đồng của cùng kỳ năm trước. Lợi nhuận gộp đạt 250 tỷ đồng, tăng 38,9% YoY, giúp biên lợi nhuận gộp cải thiện từ 22,5% lên 25,0%. Lợi nhuận sau thuế đạt 120 tỷ đồng, tăng 50,0% so với mức 80 tỷ đồng cùng kỳ, tương ứng biên lợi nhuận ròng đạt 12,0% (tăng 2,0 điểm phần trăm so với mức 10,0% của quý 4/2024).

- **financial_position_and_cash_flow:**  
  Tại ngày 31/12/2025, tổng tài sản của doanh nghiệp đạt 5.200 tỷ đồng. Tổng nợ phải trả ở mức 3.100 tỷ đồng, trong đó tổng nợ vay tài chính (ngắn hạn và dài hạn) là 2.300 tỷ đồng và vốn chủ sở hữu đạt 2.100 tỷ đồng. Về dòng tiền, lưu chuyển tiền thuần từ hoạt động kinh doanh trong kỳ ghi nhận giá trị âm 45 tỷ đồng.

- **main_drivers:**  
  Theo công văn giải trình biến động lợi nhuận kèm theo báo cáo, đà tăng trưởng doanh thu thuần và lợi nhuận sau thuế trong kỳ chủ yếu đến từ việc sản lượng tiêu thụ thép xây dựng tăng 18% và giá nguyên liệu đầu vào giảm 5% so với cùng kỳ năm trước.

- **risks_and_watch_items:**  
  Doanh nghiệp có một số điểm cần lưu ý về sức khỏe tài chính: (1) Hàng tồn kho cuối kỳ tăng 30,0% từ 1.000 tỷ đồng lên 1.300 tỷ đồng, tăng nhanh hơn tốc độ tăng doanh thu; (2) Lưu chuyển tiền thuần từ hoạt động kinh doanh âm 45 tỷ đồng dù lợi nhuận kế toán dương; (3) Đòn bẩy nợ vay trên vốn chủ sở hữu ở mức cao (109,5%) cùng chi phí lãi vay tăng 66,7% YoY lên 25 tỷ đồng.
