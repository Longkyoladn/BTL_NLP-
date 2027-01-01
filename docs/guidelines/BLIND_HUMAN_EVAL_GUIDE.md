# HƯỚNG DẪN ĐÁNH GIÁ THỦ CÔNG ẨN DANH (BLIND HUMAN EVALUATION)

**Dự án:** Tóm tắt báo cáo tài chính tiếng Việt  
**Phụ trách:** Verification & Evaluation Engineer (TV4)  
**Phạm vi (v2):** Tập Gold Test đóng băng (30–50 báo cáo tài chính độc lập theo doanh nghiệp, tối thiểu 30 mẫu)

---

## 1. Quy trình mã hóa ẩn danh (Blind Review)

Để loại bỏ thiên kiến (bias) khi so sánh giữa các phiên bản mô hình trong ma trận thực nghiệm v2 ([KE_HOACH_THUC_NGHIEM_V2.md](KE_HOACH_THUC_NGHIEM_V2.md)):
1. **3 hệ thống tiêu biểu được so sánh mù:**
   - **M1 / M2** (`Baseline Extractor + BARTpho`)
   - **M3b** (`BiLSTM-Attention + Structural Features + BARTpho`, chưa có Verifier)
   - **M4** (`Full Pipeline`: `BiLSTM-Attention + BARTpho + Numerical Verifier & 1-Retry`)
2. **Mã hóa ngẫu nhiên theo từng báo cáo:** Với mỗi báo cáo (`report_id`), TV4 xáo trộn ngẫu nhiên thứ tự 3 bản tóm tắt và gán nhãn ẩn danh `System_A`, `System_B`, `System_C`.
3. **Bảo mật khóa giải mã (`mapping_key`):** Bảng ánh xạ `System_A/B/C -> tên mô hình thực` chỉ do TV4 lưu giữ riêng trong file khóa và chỉ được giải mã bằng `src/evaluation/human_eval_agg.py` sau khi tất cả người chấm đã nộp phiếu điểm hoàn chỉnh.

---

## 2. Thang điểm Likert 1–5 & Rubric chấm điểm

Mỗi bản tóm tắt được chấm độc lập trên **4 trục đánh giá** theo thang điểm từ **1 (Rất kém)** đến **5 (Xuất sắc)**:

### 2.1. Tính trung thực số liệu (Factuality)
- **5 điểm:** Khớp tuyệt đối 100% số liệu, đơn vị, dấu âm/dương, kỳ báo cáo và phép tính YoY/biên lợi nhuận với BCTC gốc; không có bất kỳ thông tin bịa đặt nào.
- **4 điểm:** Đúng toàn bộ số liệu trọng yếu, chỉ có 1 sai số làm tròn rất nhỏ không làm sai lệch bản chất.
- **3 điểm:** Có 1 lỗi nhẹ (ví dụ: thiếu đơn vị ở 1 câu phụ hoặc diễn đạt chưa rõ kỳ) nhưng các số chính vẫn đúng.
- **2 điểm:** Có ít nhất 1 con số sai lệch rõ rệt, đảo dấu âm/dương hoặc sai phép tính YoY.
- **1 điểm:** Bịa đặt nhiều số liệu, sai kỳ báo cáo hàng loạt hoặc mâu thuẫn nghiêm trọng với BCTC gốc.

### 2.2. Tính đầy đủ thông tin (Completeness)
- **5 điểm:** Bao phủ đầy đủ cả 4 mục cố định (`business_results`, `financial_position_and_cash_flow`, `main_drivers`, `risks_and_watch_items`), đủ các chỉ tiêu cốt lõi và tổng độ dài nằm gọn trong **250–400 từ**.
- **4 điểm:** Đủ 4 mục và độ dài đạt chuẩn, nhưng thiếu 1 chỉ tiêu phụ (ví dụ: thiếu biên lợi nhuận gộp).
- **3 điểm:** Đủ 4 mục nhưng thiếu 2–3 chỉ tiêu quan trọng hoặc độ dài hơi lệch nhẹ khỏi ngưỡng 250–400 từ.
- **2 điểm:** Thiếu hẳn 1 mục bắt buộc hoặc độ dài quá ngắn (<200 từ) / quá dài (>450 từ).
- **1 điểm:** Thiếu từ 2 mục trở lên, nội dung sơ sài, không đáp ứng cấu trúc.

### 2.3. Tính mạch lạc & Dễ đọc (Coherence & Fluency)
- **5 điểm:** Văn phong tài chính tiếng Việt chuẩn mực, tự nhiên, liên kết mượt mà, không lặp từ/lặp câu.
- **4 điểm:** Dễ đọc, đúng ngữ pháp, chỉ có 1–2 chỗ diễn đạt hơi cứng.
- **3 điểm:** Hiểu được nội dung nhưng còn lặp ý hoặc chuyển đoạn chưa mượt.
- **2 điểm:** Lặp câu/từ nhiều, sai ngữ pháp tiếng Việt ở nhiều chỗ gây khó đọc.
- **1 điểm:** Câu văn rời rạc, vô nghĩa hoặc lỗi sinh văn bản nghiêm trọng.

### 2.4. Tính hữu ích phân tích (Analytical Utility)
- **5 điểm:** Nêu đúng nguyên nhân biến động có dẫn chiếu từ công văn giải trình/thuyết minh (hoặc ghi đúng `chưa có giải trình trong tài liệu nguồn`) và chỉ ra chính xác các rủi ro trọng yếu có bằng chứng định lượng.
- **4 điểm:** Nêu đúng nguyên nhân và rủi ro chính, nhưng diễn giải còn chung chung ở một vài chi tiết.
- **3 điểm:** Có nêu nguyên nhân/rủi ro nhưng bỏ sót 1 điểm lưu ý quan trọng trên BCTC.
- **2 điểm:** Nguyên nhân hoặc rủi ro nêu ra mơ hồ, thiếu bằng chứng số liệu đi kèm.
- **1 điểm:** Tự suy diễn nguyên nhân ngoài tài liệu hoặc không đưa ra được nhận định phân tích nào có giá trị.
