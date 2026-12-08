# Bàn giao annotation cho TV4

Trạng thái **PARTIAL**: đã có input và 100 mẫu số thật, chưa có guideline chính thức và chưa có human review. TV1 không ban hành guideline thay TV4, không phân xử và không đóng băng nhãn test.

Đường dẫn cục bộ: đọc `data/tv1-local/manifests/latest.json`, mở `processed/<data_version>/annotation/`:

- `inputs.jsonl`: 100 document, metadata/trang/câu/bảng/cell/candidate/provenance; gold_summary null và gold_extractive_ids rỗng.
- `manual_numbers.jsonl`: tối đa 100 evidence số duy nhất, seed 42; raw_number/raw_evidence, parser_output_value nếu parse được, expected_value_human null, unit/period có thể null, review_status pending.
- `summary.json`: số có thể chọn/đã chọn/thiếu và human_reviewed=0; bản aggregate an toàn tại `reports/tv1/pilot100_annotation_summary.json`.

Không suy ra expected gold từ parser_output_value; reviewer phải xem raw source. Không đánh dấu mẫu reviewed khi chỉ có code chạy. ID câu/cell là local theo document; page marker OCR chưa được đối chiếu PDF. Bảng merged giữ HTML gốc nhưng không có grid suy đoán. Nguồn OCR có thể chứa tên/chữ ký; không upload dữ liệu sang dịch vụ ngoài.

TV4 cần review fact schema, cách chọn mẫu, guideline bốn mục và 250–400 từ, metric/unit/period/report scope, rounding/comparison/YoY, tiêu chí nguyên nhân/rủi ro và xử lý OCR/bằng chứng mâu thuẫn. Tài liệu này chỉ liệt kê dependency, không quyết định các quy tắc chuyên môn đó.

Training: một annotator thuộc TV1–TV3, một reviewer khác, TV4 phân xử bất đồng. Validation/test: hai annotator độc lập, TV4 phân xử và chốt nhãn. Hiện chưa có split chính thức nên không gán mẫu hiện tại thành test gold hoặc tuyên bố đã đáp ứng quy trình independent annotation.

TV1 có thể bắt đầu phần annotation được giao sau khi guideline/assignment sẵn sàng. Bộ 100 mẫu số không đồng nghĩa với 100 tài liệu đã human-review, không thay thế bộ verifier gold test của TV4.
