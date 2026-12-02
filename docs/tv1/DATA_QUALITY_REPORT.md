# Báo cáo chất lượng dữ liệu TV1

Ngày đo: **2026-12-01**, Windows, Python 3.12.10. Bằng chứng máy đọc được: `reports/tv1/pilot20_statistics.json`, `pilot100_statistics.json`, `pilot100_validation_report.json`, `pilot100_integrity.json`, `pdf_probe_statistics.json` và `verification.json`.

## Pilot 20 và mở rộng 100

| Chỉ số | Pilot 20 | Pilot 100 |
|---|---:|---:|
| Input thực tế / attempted | 20 / 20 | 100 / 100 |
| Records tạo ra | 20 | 100 |
| Schema hợp lệ | 20 | 99 |
| Schema lỗi | 0 | 1 |
| Không tạo được record | 0 | 0 |
| Pass / records tạo ra | 100% | 99% |
| Pass / toàn bộ input | 100% | 99% |
| Tài liệu partial | 1 | 19 |
| Trang cần review | 1 | 43 |
| Company directory IDs | 9 | 9 |
| Training-ready | 0 | 0 |

Sau pilot 20 đã xem chất lượng, giữ trang lỗi và metadata pending, mới tải tiếp lên 100 theo quyền người dùng. Mọi failed/invalid outcome giữ trong manifest, không lọc trước mẫu số. Bộ 100 vẫn là **thử nghiệm OCR text nhập sẵn**, không phải 100 PDF đã extract/OCR thành công.

Một record lỗi schema: source path `financial_statements/FPT/2020/FPT_financial_statements_2020_separate/FPT_financial_statements_2020_separate_extracted.txt`, raw SHA-256 `1dd0cff79d5ab552f10f43f1c37d9b25b9ba0765a873e2c73d346d6a5a5685fe`. Parser chưa tìm được date string đủ căn cứ theo rule hiện tại, nên `period_end=null`. Không tự điền 31/12 từ tên file. Cần kiểm tra tài liệu nguồn và metadata này trước khi đưa vào corpus chính. `build` và `validate` trả exit code 1 đúng thiết kế, mặc dù aggregate schema pass đạt mục tiêu khởi tạo 95%.

## Bảng, số và provenance

Pilot 100 có 6.676 table markup và 98.917 cell trong các grid đơn giản parse được. Các bảng merged/HTML không đủ điều kiện giữ markup gốc với warning và grid rỗng. Số lượng markup không được diễn giải thành số bảng đã trích hoàn chỉnh. Bảng PDF, HTML upstream và OCR engine là ba nguồn khác nhau trong extraction_method.

Trạng thái parse cell: 10.285 parsed, 71.198 ambiguous, 14.658 missing, 2.776 invalid. Locale nguồn chưa đủ bằng chứng nên giữ null; không tự xem mọi dấu chấm là nghìn. Các số nguyên parse được vẫn có thể là mã chỉ tiêu/năm, chưa phải fact tài chính đã xác minh. Unit/period và metric candidate còn pending, không tính number precision/recall thay TV4.

Giữ raw file/checksum, raw text theo trang, source PAGE markers, HTML/spans và normalized sentence spans. Page marker là assertion upstream chưa đối chiếu PDF. Một cell không có bbox/span riêng giữ null và truy vết qua document/page/table/raw HTML. Không tạo tọa độ giả, không tự sửa OCR, không ghép bảng xuyên trang.

## Probe PDF thật và giới hạn OCR

Đã tải một PDF TiniX HPG năm 2024 riêng lẻ, 4.757.059 byte, checksum `bda4c02f4a605f08d82f31f1d27715c98fa87d0ecf45546cd36c4254ef05e2c1`. Có **40 trang scan**, không có text layer dùng được. Adapter thử fallback theo trang nhưng không tìm được Tesseract; failure manifest có diagnostic trang và `UNREADABLE:NO_USABLE_PAGE_TEXT`, không sinh record rỗng.

Hai PDF công bố chính thức Hòa Phát chưa tải: robots.txt host file trả HTTP 403, đã chặn và lưu download_failures. Không vượt hạn chế. Khảo sát thêm IR FPT thấy tài liệu được liệt kê qua giao diện nhưng chưa có đường tải/điều khoản phù hợp được chốt; không tự tải từ mirror không rõ quyền.

Kết quả unit PDF parsing/table extraction là trên PDF **synthetic**, OCR-success là **mock**. Chúng kiểm logic implementation, không thay thế kiểm chất lượng PDF tài chính/OCR thực tế. OCR CER/WER, độ chính xác số/bảng và đánh giá người đều **NOT MEASURED**.

## Dedupe, leakage và split

Pilot 20/100 không có cặp vượt điều kiện exact hoặc Jaccard 0,85 theo cấu hình khởi tạo. Chưa có human review ngưỡng, nên không kết luận không tồn tại near duplicate theo mọi cách đo. Raw không bị xóa; chỉ nhóm liên kết được dùng chống leakage.

Không tạo train/validation/test thật vì toàn bộ corpus thiếu xác minh sàn/ngành/index snapshot và còn record lỗi. Leakage trên split chính **N/A** (chưa có split), không ghi “0 leakage” để ngụ ý đã có evaluation set. Splitter/leakage checker được kiểm trên synthetic fixtures, có ca cùng công ty, checksum, gần trùng, parent/related/revision, HNX và quá ít nhóm.

100 annotation input và 100 mẫu số được chuẩn bị; human-reviewed=0, gold summary=0, guideline pending TV4. Không thay nhãn test hoặc adjudicate.

## Tái lập và hành động tiếp theo

Checksum raw/processed/manifest được kiểm trước xuất aggregate bằng `scripts.tv1.verify_artifacts`; data version/input/output/config/source-tree hash được lưu. Version cũ giữ nguyên; source/config/runtime thay đổi tạo version mới. Resume không thay artifact tốt bằng lỗi. Báo cáo số đo được tạo từ output thật, không hardcode EDA trong code.

Ưu tiên tiếp: cài OCR Việt/Anh khi người vận hành sẵn sàng; audit 43 trang và bảng merged; xác minh kỳ của FPT 2020; bổ sung snapshot chỉ số đúng kỳ và sector/scope; TV4 review bộ 100 số và guideline; TV5/consumer duyệt contract và split. Chưa mở 1.000+ báo cáo vì quyền pilot chỉ tối đa 100 text và dedup hiện dành cho pilot.
