# TV3 · Bản chạy thử 205/32

Dữ liệu TV1 mở rộng đã qua kiểm tra tự động cho M0, M1, M2 và M5. Không có Gold Test trong gói Kaggle. M3 chờ TV2 cung cấp đầu ra BiLSTM. Cần xác nhận quy trình duyệt thủ công trước khi sử dụng kết quả chính thức.

- M0 dùng chuỗi đầu báo cáo, M1 dùng Lead-k và M2 dùng TextRank với số liệu từ tài liệu nguồn. M5 dùng Oracle.
- Bộ đóng gói tiếng Việt hiện có trên main đã giữ các fact trong ngân sách cho toàn bộ 237 mẫu của bản chạy thử. Đây là kiểm tra đóng gói, chưa đánh giá độ chính xác mô hình.
- Kiểm thử CPU với mBART thu nhỏ và tokenizer BARTpho trên dữ liệu thật đã chạy một bước M0 và M5. Chưa fine-tune trọng số BARTpho trên GPU.
- Xem [hướng dẫn](KAGGLE_GUIDE.md), [báo cáo kiểm tra](INPUT_READINESS.json) và [cấu hình](../../configs/generator/train_kaggle.json).
