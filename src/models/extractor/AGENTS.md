# Quy tắc làm việc của TV2

- Đọc `docs/PHAN_CONG_CONG_VIEC.md` trên `main` trước khi đổi phạm vi hoặc giao diện.
- Giữ thay đổi trong module extractor, config, test và tài liệu TV2. Phối hợp với owner qua issue/ADR và PR riêng khi cần đổi contract chung.
- Giữ nguyên ID, trang, văn bản, thứ tự và tọa độ nguồn. Chỉ gắn fact dựa trên tham chiếu evidence sẵn có. Khi thiếu bằng chứng trả `NO_EVIDENCE`.
- Ghi rõ bản nháp của bundle và fixture synthetic. Dùng nhãn đã duyệt cho đánh giá chính thức. Lưu dữ liệu thô, checkpoint, secret và notebook output ngoài Git.
- Chạy unit test, CLI trên fixture TV1, và các kiểm tra lint, format, type của nhóm khi có cấu hình dùng chung.
- Làm việc trên nhánh riêng. Để maintainer review và merge qua PR, tuân thủ yêu cầu xác nhận của người dùng trước khi commit, push hoặc tạo PR.
