# M5 thử nghiệm với mã chỉ tiêu

Dùng notebook `artifacts/m5-slots/TV3_M5_slots.ipynb` trong phiên mới. Gắn dataset pilot 205/32 cũ và thêm `artifacts/m5-slots/tv3_m5_slots.zip` vào dataset riêng tư. Bật GPU, Internet và quyền đọc secret HF_TOKEN của tài khoản đã được truy cập BARTpho. Không dùng lại checkpoint M5 cũ vì từ vựng đã thay đổi.

1. Chạy kiểm tra với hai cờ RUN_TRAIN và RUN_PREDICT đều False. Xác nhận audit trả ready=true và masked_mentions=6089.
2. Bật cả hai cờ rồi chạy từ ô tham số đến cuối. Các kết quả lưu trong `tv3_slots_runs/M5`. Chỉ dùng resume với cùng phiên bản code và checkpoint của thí nghiệm này.
3. Lưu riêng tư thư mục best_model gồm cả tokenizer đã mở rộng. Tải M5_slots_results.zip để phân tích. ZIP nhỏ này không chứa trọng số.
4. Đối chiếu format_compliance_rate, verified_draft_rate, ROUGE-L và các lỗi ở M5_validation.checks.json. Xem raw_text, used_slots và restored_text để biết mô hình đã chọn chỉ tiêu và kỳ nào. Mẫu lỗi định dạng vẫn tính vào mẫu số. diagnostic_raw_rougeL chỉ dùng để chẩn đoán.

## Phạm vi

Đây là thí nghiệm M5 Oracle. Chỉ tiêu khả dụng được xác định từ các fact thực sự nằm trong input. Khi tạo nhãn huấn luyện, chỉ thay giá trị khớp duy nhất sau quy đổi Decimal, gồm đơn vị và dấu. Trường hợp mơ hồ giữ nguyên. Lúc sinh, mã không có bằng chứng bị chặn. Mô hình vẫn có thể sinh số trực tiếp hoặc chọn sai mã. Cần kiểm tra số liệu và ngữ nghĩa sau khi sinh.

Bốn nhãn mục và các mã số dùng token nguyên tử được giữ lại khi giải mã. Tắt chặn lặp cụm ba token để cho phép lặp cấu trúc câu giữa kỳ hiện tại và kỳ trước. Dùng repetition_penalty 1,03. Cả biểu diễn số và cách giải mã đều thay đổi, do đó không suy ra tác động riêng của từng kỹ thuật từ một lần so sánh.

Theo dõi 4 mẫu Validation đầu tiên sau mỗi epoch. Bản tốt nhất vẫn theo validation loss của 32 mẫu. So sánh giữa các phiên bản bằng đầu ra sau khôi phục số liệu trên đủ 32 báo cáo vì loss phụ thuộc từ vựng và chuỗi đích. Không dùng Gold Test để chọn cấu hình.
