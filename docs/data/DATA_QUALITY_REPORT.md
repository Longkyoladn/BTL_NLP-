# Chất lượng corpus TV1 V2

| Kiểm tra | Kết quả |
|---|---|
| Đã chọn / đã xử lý / qua schema / có packet | 360 / 360 / 360 / 359 |
| Lỗi build hoặc nội dung | 1 |
| Báo cáo xử lý `partial` | 18 |
| Chất lượng trang trong ZIP | {'empty_text': 39, 'logical_page_not_verified': 0, 'needs_review': 40, 'total': 23915} |
| Công ty trùng split | 0 |
| Exact / near duplicate pairs | 0 / 0 |
| Leakage | clean |
| Fact Sheets có ô đủ kỳ và đơn vị | 351/359 |
| Ô số chuẩn hóa / ô đủ kỳ và đơn vị | 82258 / 75259 |
| Unit unresolved / period unresolved | 5969 / 2609 |
| Evidence sai trong package kiểm lại | 0 |
| Section trên câu | 450078 ({'CĐKT': 24924, 'KQKD': 10883, 'Khác': 195516, 'LCTT': 9638, 'Thuyết minh': 209117}) |
| Báo cáo có fact resolved theo bảng chính | {'balance_sheet': 348, 'cash_flow_statement': 308, 'income_statement': 309} |
| Báo cáo có tham chiếu thuyết minh trọng yếu | 263 |

Validator kiểm cấu trúc, raw checksum và sentence spans. Gộp ô theo vị trí vật lý để số chỉ xuất hiện ở ô gốc, rồi suy kỳ/đơn vị từ header có bằng chứng. Bảng lỗi giữ HTML cùng warning. Token điều khiển OCR đã biết được bỏ khỏi text chuẩn hóa, raw vẫn giữ nguyên. Câu không nhận diện được mục có `section=Khác`. Những giới hạn còn lại gồm OCR sai ký tự/số, bảng không có cấu trúc, header bị đứt và dữ liệu thiếu căn cứ để tách kỳ hoặc đơn vị. Các lỗi nội dung và sample keys nằm trong báo cáo JSON.

Tỷ lệ schema giữ mẫu số toàn bộ ứng viên. Các báo cáo bị loại qua kiểm tra nội dung, thiếu fact đủ kỳ/đơn vị hoặc bản trùng ngoài canonical không đi vào ZIP. Không đo độ chính xác OCR tuyệt đối khi chưa có gold. Bản raw và kết quả trung gian phục vụ truy vết vẫn giữ cục bộ.


## Kiểm tra cuối ngày 14/12/2026

- Nhận lại 351 record trong thư mục sạch và đối chiếu checksum. Xác minh lại toàn bộ Fact Sheet trong ZIP, section câu, source spans qua loader TV2, split cô lập và slot chưa điền. Gói dữ liệu giữ nguyên version. Báo cáo baseline ghi phép so Jaccard trên toàn corpus đã xử lý và 0 cặp gần trùng.
- Giữ loại HDG 2023 vì kỳ trên nguồn là 2022. Tám báo cáo thiếu ô xác định được cả kỳ và đơn vị vẫn nằm ngoài ZIP.
- Kiểm tra 98 fact trực tiếp của sáu draft với ô OCR nguồn và BCTC gốc. Trong đó 5 giá trị cần đọc lại hàng/cột trên ảnh trang PDF do OCR dùng lúc đối chiếu nhận nhầm ký tự. Đủ 98/98 giá trị và dấu sau đối chiếu. Có 110 claim số `VERIFIED` và 0 tham chiếu lỗi. Một số ô thiếu đơn vị trong Fact Sheet chỉ được xác nhận riêng trong bản nháp bằng tiêu đề và đơn vị in trên BCTC gốc. Bản dữ liệu đã đóng gói vẫn giữ giá trị unresolved ở các trường tương ứng.
- Đối chiếu thêm 92 ô thuộc sáu báo cáo khác bằng cách đọc lại markup OCR gốc. Các gói này lưu thông tin tham khảo cho review sau khi có bản gán nhãn của người khác.
