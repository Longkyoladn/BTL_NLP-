# Data Card TV1 V2

`tv1-v2-fe90287adcf47561` là corpus chuẩn bị Silver Train và Gold Test từ OCR báo cáo tài chính hợp nhất năm 2020–2025. Chọn 360 ứng viên. Qua kiểm tra kỹ thuật và tạo packet cho 359 báo cáo, gồm 285 train, 32 validation, 42 test. Package giữ 351 báo cáo có Fact Sheet với ô xác định được cả kỳ và đơn vị, sau lọc trùng. Phân bố package gồm 278 train, 32 validation, 41 test.

| Chỉ số | Kết quả |
|---|---|
| Số công ty trong ZIP | 58 train, 7 validation, 10 test |
| Company overlap | 0 |
| Schema valid trên số ứng viên | 360/360 (100.00%) |
| Đủ cấu trúc và qua kiểm tra nội dung | 359/360 (99.72%) |
| Eligibility chính thức | 0 đã phê duyệt, 359 báo cáo chờ phân loại chính thức |
| Verified Silver / Gold | 0 / 0 |

Company/year/sector và số ô theo section có trong `reports/corpus_v2_readiness.json`. Mỗi câu giữ `section_type` và có `section` cho TV2. Fact Sheet giữ Decimal string, source cell và page khi có. Unresolved unit/period được lưu để kiểm tra, chưa coi là số đã xác minh. Bảng scan thiếu cấu trúc và lỗi số OCR còn nguyên trong nguồn. Xem [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md).

Định danh source theo [DATA_SOURCES.md](DATA_SOURCES.md). Corpus-24 vẫn là bộ smoke v1. Draft cũ chưa được đưa vào V2 vì quy trình Gold khác và producer V2 có thay đổi cấu trúc ô. Các packet test chỉ chứa dữ liệu đầu vào và hai slot trống để TV4 phân công.


## Rà soát ngày 14/12/2026

Theo `period_end`, **350/351** báo cáo trong ZIP có căn cứ kỹ thuật VN100, phân bố 277/32/41. `HSG_2020_annual_consolidated` thiếu hồ sơ HOSE bao phủ ngày khóa sổ 30/09/2020. Bản kê giao dịch ETF trong tháng 9 cung cấp căn cứ tham khảo. View tuyển mẫu theo `membership_finalization.reports` giữ riêng mẫu còn thiếu bằng chứng. Hai ZIP giữ nguyên version và gồm cả dữ liệu chuẩn bị.

Đề xuất test gồm **30 mẫu thuộc 10 công ty**, mỗi công ty ba mẫu, và **11 mẫu dự phòng** cùng test split. `proposed_test_cohort` liệt kê sample ID. Trạng thái của tập đề xuất là `TECHNICAL_PROPOSAL_NOT_FROZEN`. Sáu bản nháp AI và sáu gói đối chiếu lưu trong thư mục riêng cục bộ. Các slot đánh giá chính thức vẫn chờ quy trình gán nhãn và đóng băng của nhóm.
