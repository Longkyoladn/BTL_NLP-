# Ý nghĩa các hệ M0–M5

Nguồn đối chiếu trong dự án
• docs/tv3/MODEL_CARD.md
• docs/tv3/FINETUNE_EXPERIMENT_REPORT.md
• src/models/extractor/baselines.py
• scripts/tv3/export_oracle.py
• artifacts/matrix_gold30.json

Cấu hình bàn giao
M0 — Truncate; BARTpho giai đoạn 1, epoch 5; không dùng slot.
M1 — Lead-k; BARTpho giai đoạn 1, epoch 5; slot chỉ tiêu/năm và Hybrid V4.
M2 — TextRank; BARTpho giai đoạn 1, epoch 5; slot chỉ tiêu/năm và Hybrid V4.
M3 — BiLSTM-Attention, 18 đặc trưng; BARTpho giai đoạn 2, epoch 2; slot chỉ tiêu/năm và Hybrid V4.
M4 — Cùng extractor và generator_config với M3 trong matrix Gold30; max_retries=1, trong khi M3=0. Không huấn luyện thêm một checkpoint M4 riêng.
M5 — Oracle từ Gold evidence; BARTpho giai đoạn 1, epoch 5; slot chỉ tiêu, không dùng Hybrid V4 trong cấu hình bàn giao.

Verifier dùng để đánh giá các bản sinh. Khác biệt nổi bật của M4 là phản hồi và tối đa một lần sinh lại.
Vì slot và hậu xử lý không đồng nhất hoàn toàn, cần dùng phép đo riêng ở tầng trích xuất để bổ trợ khi giải thích chênh lệch điểm đầu cuối.

## Hiểu các hệ M0–M5

Trước khi đọc kiến trúc, cần thống nhất ý nghĩa các tên M0 đến M5. Đây là tên các hệ thí nghiệm. Phần sinh cùng dùng họ BARTpho, còn đầu vào và một số cấu hình xử lý khác nhau.

M0 cắt đầu văn bản. M1 lấy các câu đầu. M2 xếp hạng câu bằng đồ thị. M3 dùng BiLSTM-Attention học từ nhãn để chọn câu. M4 mở rộng M3 bằng kiểm chứng và tối đa một lần sinh lại. M5 dùng bằng chứng Gold để ước lượng chất lượng khi đã có đầu vào tốt.

Với các ký hiệu này, chúng ta có thể đọc các cặp so sánh ở trang tiếp theo để hiểu mỗi thí nghiệm trả lời câu hỏi nghiên cứu nào. Kiến trúc chi tiết của từng hệ sẽ được trình bày trong chương Mô hình.

## M0 · Truncate

M0 là cấu hình Truncate. Hệ lấy phần đầu văn bản theo ngân sách token và chuyển trực tiếp sang BARTpho. Khi tài liệu dài hơn giới hạn, phần phía sau không đến được mô hình sinh. M0 không xếp hạng hay tìm các câu quan trọng trên toàn báo cáo.

Vai trò của M0 là làm đối chứng để xem cắt đầu tài liệu có đủ không. Với báo cáo tài chính, giải trình và thuyết minh thường nằm sâu phía sau nên dễ bị bỏ qua. Trong cấu hình validation đã bàn giao, M0 không dùng slot.

M0 được chấm kiểm chứng nhưng không có vòng sinh lại M4. Tiếp theo, M1 thay việc cắt thô bằng cách chọn các câu đầu.

## M1 · Lead-k

M1 dùng Lead-k để ưu tiên các câu xuất hiện sớm trong báo cáo. Trong mã nguồn, điểm câu giảm dần theo thứ tự xuất hiện. Bộ chọn sau đó áp dụng giới hạn số câu và ngân sách token, rồi gửi gói bằng chứng sang BARTpho.

Khác với M0 cắt theo token đầu văn bản, M1 chọn theo đơn vị câu và đóng gói bằng chứng. Hệ này đơn giản, không cần học một bộ trích xuất từ nhãn. Nhưng các phần quan trọng nằm cuối báo cáo vẫn dễ bị bỏ qua.

M1 giúp kiểm tra liệu học chọn câu bằng BiLSTM có tốt hơn quy tắc vị trí hay không. Tiếp theo là một cách xếp hạng nhìn trên toàn văn bản.

## M2 · TextRank

M2 dùng TextRank. Mỗi câu được biểu diễn bằng TF-IDF. Độ tương đồng cosine tạo liên kết giữa các câu, sau đó thuật toán kiểu PageRank phân phối điểm quan trọng trên đồ thị. Những câu có điểm cao được chọn trong ngân sách đầu vào.

TextRank không cần nhãn chọn câu và có thể tìm câu ở nhiều vị trí, thay vì chỉ đầu báo cáo. Tuy nhiên một câu giống nhiều câu khác chưa chắc chứa chỉ tiêu tài chính quan trọng hoặc đủ thông tin về kỳ và đơn vị.

Vai trò của M2 là đối chứng không giám sát cho bộ trích xuất học có giám sát. Tiếp theo là M3, mô hình chính do nhóm thiết kế.

## M4 · M3 + kiểm chứng + retry

M4 dùng lại bộ trích xuất và checkpoint BARTpho của M3. Phần bổ sung nằm ở điều khiển quy trình sau khi có bản nháp. Bộ kiểm chứng đối chiếu các claim số với nguồn. Nếu có lỗi, hệ gửi thông tin lỗi về bộ sinh và cho phép chạy lại tối đa một lần.

Nếu bản sau vẫn lỗi thì trả REJECTED kèm audit. Hệ không tự thay số bằng giá trị gần nhất. Các cấu hình còn lại cũng được chấm bằng Verifier, nhưng không có vòng thử lại này.

M4 giúp đo số bản được phục hồi và số lỗi được chặn. Gold30 hiện chưa cho thấy tăng tỷ lệ chấp nhận. Tiếp theo là M5, đối chứng dùng bằng chứng chuẩn.

## M5 · Oracle

M5 được gọi là Oracle vì đầu vào của bộ sinh được lấy từ bằng chứng đã gán nhãn chuẩn. Công cụ xuất Oracle chọn câu theo gold_extractive_ids và lấy các fact từ nhãn. Hệ không đưa nguyên bản tóm tắt tham chiếu vào để chép lại.

Ý nghĩa của M5 là xem BARTpho làm được đến đâu khi vấn đề chọn bằng chứng đã được hỗ trợ bằng Gold. Chênh lệch với M3 gợi ý phần chất lượng còn có thể cải thiện ở đầu vào. M5 vẫn có thể sinh sai và vẫn phải được đánh giá.

M5 cần nhãn có sẵn, nên chỉ là đối chứng nghiên cứu. Do slot và hậu xử lý còn khác nhau, chênh lệch điểm cuối cũng không chỉ phản ánh riêng bộ trích xuất.

