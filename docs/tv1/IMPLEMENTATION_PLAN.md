# Kế hoạch triển khai TV1

Ngày bắt đầu: 2026-12-01. Nhánh: `congviectv1-son`.

Nguồn yêu cầu: `docs/PHAN_CONG_CONG_VIEC.md` và master prompt TV1. Không sửa tài liệu phân công, README chung hoặc module của TV2–TV5.

1. M0: kiểm tra môi trường, khảo sát năm dataset/nguồn chính thức, ghi license và giới hạn bằng chứng.
2. M1: downloader/importer có raw bất biến, checksum, provenance; producer DocumentRecordV1 đề xuất; preprocessing theo trang; fixture synthetic được nhận diện rõ; thử pilot 20 báo cáo khi có quyền và metadata hợp lệ.
3. M2: OCR fallback, bảng/cell có provenance, Decimal, validator, exact/near duplicate, split theo nhóm công ty, chặn leakage; mở pilot 100 khi M1 đạt.
4. M3: version/config/commit/checksum, resume, thống kê và annotation input; chỉ mở corpus 1.000+ sau pilot và kiểm tra tài nguyên.
5. M4: test/coverage, kiểm tra Git, Data Card, hướng dẫn PowerShell/Colab và bàn giao có trạng thái thật.

## Ranh giới và dependency

- Contract chung chưa tồn tại: producer nằm trong `src/preprocess/`, trạng thái proposal, chờ TV5 duyệt.
- Fact candidate chỉ giữ bằng chứng/biểu diễn số; không kiểm chứng claim hoặc tính factuality. TV4 quyết định guideline, adjudication và gold test.
- Metadata index cần snapshot có ngày hiệu lực và nguồn. Không tự gán VN30/VN100 cho báo cáo quá khứ.
- Tỷ lệ split 80/10/10 và ngưỡng near duplicate là cấu hình khởi tạo chờ review, không phải kết quả tối ưu.
- Nguồn chưa rõ quyền dùng hoặc chưa xác minh metadata được giữ pending/quarantine; không tải corpus để đủ số lượng.
- Fixture synthetic không được tính vào pilot. Không tự commit/push/merge/PR.

## Kiểm chứng

Unit test network mock, số Việt Nam, Unicode, provenance, OCR lỗi/timeout, bảng, metadata, integrity, leakage xuyên công ty, version/resume và smoke riêng tầng dữ liệu. Đo coverage thật; giữ cả tài liệu thất bại trong mẫu số thống kê. Lưu tiến độ và lệnh tái lập tại `PROGRESS.md`.
