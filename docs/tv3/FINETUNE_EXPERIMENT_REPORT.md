# Báo cáo thực nghiệm TV3 · Tóm tắt báo cáo tài chính tiếng Việt

**M3 được chọn làm cấu hình chính để tích hợp M4.** Trên 32 báo cáo validation, M3 tạo đủ 32 bản đúng định dạng, trong đó 27 bản vượt kiểm chứng. M1 đạt 26 bản, chỉ kém M3 một báo cáo. Cần đánh giá trên Gold Test để kiểm tra liệu chênh lệch này có ổn định hay không.

## 1. Thiết kế thực nghiệm

TV3 so sánh năm cách cung cấp thông tin cho BARTpho và đánh giá tác động của hai epoch tinh chỉnh bổ sung. Tập N09 gồm 205 mẫu train và 32 mẫu validation. Nhãn pilot đã qua kiểm tra bằng AI, chưa có xác nhận duyệt thủ công toàn bộ. Gold Test được giữ riêng.

M0 đọc phần đầu tài liệu. M1, M2 và M3 lần lượt dùng Lead-k, TextRank và BiLSTM-Attention để chọn bằng chứng. M5 nhận bằng chứng chuẩn Oracle nhằm ước lượng chất lượng khi bằng chứng được cung cấp sẵn. M5 không đại diện cho tình huống triển khai trên báo cáo chưa gán nhãn.

Mỗi cấu hình được đo trước và sau khi tinh chỉnh với cùng cách sinh trong từng cặp. Hệ thống chọn epoch có validation loss thấp nhất trong mỗi lượt. Việc chọn giữa hai lượt còn xét chất lượng đầu ra. Xem [cấu hình, đường cong loss và nhận diện checkpoint](MODEL_CARD.md).

## 2. Kết quả tương ứng với năm checkpoint bàn giao

| Mô hình | ROUGE-1 | ROUGE-2 | ROUGE-L | Đúng định dạng | VERIFIED | Tỷ lệ VERIFIED | Giây/báo cáo |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 49,95% | 33,90% | 37,44% | 28/32 | 0/32 | 0,00% | 10,62 |
| M1 | 70,76% | 63,23% | 64,71% | 30/32 | 26/32 | 81,25% | 8,01 |
| M2 | 68,33% | 61,24% | 62,60% | 29/32 | 23/32 | 71,88% | 7,62 |
| **M3** | **76,29%** | **67,45%** | **68,46%** | **32/32** | **27/32** | **84,38%** | **7,99** |
| M5 | 92,47% | 90,94% | 91,70% | 32/32 | 27/32 | 84,38% | 8,47 |

Đã đối chiếu [44 tệp có checksum](checkpoint_manifest.json) trong năm ZIP với biên nhận của từng gói. Các chỉ số dưới đây và trong bảng trên được tổng hợp từ lần đánh giá N09 đã lưu. Chưa chạy lại suy luận. Mục 3 trình bày thêm kết quả tinh chỉnh để so sánh.

ROUGE đo độ trùng khớp với tóm tắt tham chiếu. Chương trình tính trung bình trên cả 32 mẫu và dùng chuỗi rỗng cho bản sai định dạng. Một bản hợp lệ phải có đủ bốn mục đúng thứ tự và dài 250–400 từ. VERIFIED là số bản vượt Verifier chia cho toàn bộ 32 mẫu. Chỉ số này không đo tỷ lệ chính xác của từng con số hoặc mức độ đầy đủ của bản tóm tắt.

## 3. Tác động của tinh chỉnh bổ sung

| Mô hình | ROUGE-L trước → sau | Đúng định dạng trước → sau | VERIFIED trước → sau | Lượt giữ lại |
|---|---:|---:|---:|---|
| M0 | 37,44% → 34,68% | 28 → 26 | 0 → 0 | Trước |
| M1 | 64,71% → 67,50% | 30 → 32 | 26 → 15 | Trước |
| M2 | 62,60% → 63,58% | 29 → 30 | 23 → 12 | Trước |
| M3 | 62,95% → 68,46% | 29 → 32 | 27 → 27 | Sau |
| M5 | 91,70% → 89,74% | 32 → 31 | 27 → 30 | Trước |

Quy tắc tự động chỉ đề xuất trọng số mới khi số bản VERIFIED tăng, đồng thời số bản đúng định dạng và ROUGE-L đều không giảm. Cả năm lần chạy đều trả về lựa chọn giữ trọng số ban đầu. M3 là ngoại lệ duy nhất vì ROUGE-L và số bản hợp lệ tăng trong khi số bản VERIFIED giữ nguyên. Cần giữ nguyên các lựa chọn này khi đánh giá Gold Test để tránh chọn lại mô hình theo điểm test.

### M0 · Ảnh hưởng của giới hạn đầu vào

Trong 28 bản hợp lệ của M0, Verifier ghi nhận 256 lỗi xung đột giá trị, 111 phát biểu thiếu bằng chứng, 60 lỗi đơn vị chưa rõ và 32 lỗi sai kỳ. Đây là số lượt lỗi, một báo cáo có thể mắc nhiều lỗi. Cần kiểm tra các dòng nguồn thực sự nằm trong 1.024 token đầu vào trước khi quy nguyên nhân cho việc cắt tài liệu. Giữ trọng số ban đầu làm đối chứng vì tinh chỉnh làm giảm cả ROUGE-L lẫn số bản hợp lệ.

### M1 · Lead-k

M1 đạt 26 bản VERIFIED, cao nhất trong hai phương pháp trích xuất theo quy tắc và xếp hạng câu. Sau tinh chỉnh, 16 trong 17 bản bị từ chối có phát biểu về chi phí lãi vay mà Verifier thiếu dữ liệu đối chiếu. ROUGE-L tăng nhưng số bản VERIFIED giảm 11. Giữ trọng số ban đầu.

### M2 · TextRank

M2 có thời gian sinh trung bình thấp nhất trong các lượt đã đo. Sau tinh chỉnh, một bản mới vượt kiểm chứng nhưng 12 bản từng đạt lại bị từ chối. Cả 12 chỉ ghi nhận thiếu bằng chứng cho chi phí lãi vay. Cần đối chiếu trường `interest_expense` trong báo cáo gốc, bằng chứng được chọn và dữ liệu tham chiếu của Verifier trước khi kết luận sai ở bước nào.

### M3 · BiLSTM-Attention

M3 giữ 27 bản VERIFIED, tăng thêm ba bản đúng định dạng và cải thiện ROUGE-L khoảng 5,51 điểm phần trăm. Đây là lý do chọn trọng số sau tinh chỉnh dù số bản VERIFIED không tăng. Năm bản chưa vượt kiểm chứng là nhóm cần phân tích khi đánh giá tác động của cơ chế sinh lại trong M4.

### M5 · Oracle

M5 đạt ROUGE-L cao nhất trong năm gói nhưng có cùng số bản VERIFIED với M3. Sau tinh chỉnh, M5 có thêm bốn bản vượt kiểm chứng và mất một bản từng đạt. Hai bản chưa đạt gồm một bản sai giá trị doanh thu năm 2021 và một bản lỗi cấu trúc bốn mục. Giữ trọng số ban đầu làm mốc Oracle vì đủ 32 bản đúng định dạng và ROUGE-L cao hơn 1,95 điểm phần trăm. Đổi lại, M5 có ít hơn ba bản VERIFIED so với sau tinh chỉnh.

![Đường cong loss của năm mô hình](loss_selected.png)

## 4. Giới hạn và bàn giao

M1, M2 và M3 dùng hậu xử lý kết hợp để dựng lại một số câu từ số liệu trong bằng chứng. M0 không dùng mã thay thế số liệu. M5 dùng mã chỉ tiêu và bằng chứng Oracle. Vì vậy, khoảng cách giữa các cấu hình phản ánh cả cách trích xuất, mã hóa và hậu xử lý. Chưa thể tách riêng mức đóng góp của BiLSTM. Với 32 mẫu, một báo cáo làm thay đổi tỷ lệ VERIFIED tới 3,125 điểm phần trăm.

[Bảng kết quả validation](validation_submission.csv) ghi nguồn cho mỗi dòng. Đã đối chiếu cùng 32 mã tài liệu trong các ZIP M0, M2, M3 và M5. Số liệu M1 lấy từ lần đọc trước của gói kết quả M1. Gói này chưa có trong lần kiểm tra lại nên chưa xác minh lại danh sách mã của M1.

Trước khi chạy Gold Test, kiểm tra đủ năm bộ trọng số và cấu hình sinh theo [model card](MODEL_CARD.md). TV3 xuất 30 kết quả mỗi cấu hình, giữ cả trạng thái lỗi và thời gian suy luận. TV4 chấm điểm chính thức. TV5 sử dụng M3 để chạy M4 và đối chiếu tác động của Verifier cùng một lượt sinh lại.
