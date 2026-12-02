# Data Card — TV1 local preprocessing pilot

**Phiên bản tài liệu: 2026-12-01. Trạng thái dataset: PARTIAL, exploratory local only.**

## Mục đích và phạm vi thực tế

Kiểm tra khả năng nhập OCR text BCTC Việt Nam, chuẩn hóa NFC/số, giữ cấu trúc nguồn và tạo DocumentRecordV1. Không phải dataset summarization có gold, không phải corpus chính thức VN30/VN100. Module không đưa ra kết luận đầu tư.

Đã tải và thử preprocessing **100 report text**, từ **9 mã công ty nguồn**, theo inventory giới hạn 100 tại revision cố định: 50 annual_consolidated, 50 annual_separate. Ngày có bằng chứng thuộc 2019–2024, một record chưa xác định được ngày kết thúc kỳ. Chi tiết nằm trong `reports/tv1/pilot100_statistics.json`; không suy ra độ bao phủ thị trường. Company ID là thư mục nguồn; sàn/ngành/thành phần chỉ số và tính thuần nhất scope trong báo cáo còn pending. Không tự gán nhóm chỉ số hoặc coi đủ đại diện doanh nghiệp phi tài chính.

## Thu thập và quyền sử dụng

Nguồn chính là phần OCR text của ViFinQA tại `706b744564a3ee50100f22180625e17cf3a25bad`, kế thừa CC BY-NC 4.0 từ TiniX tại `efd2d198d0e0c9f467bbc7a4682cc27aeb4d290f`. Xem `DATA_SOURCES.md` để biết attribution, URL và bằng chứng license. Người dùng đã cho phép tối đa 100 text, phi thương mại/học thuật, cục bộ, không upload/commit. Không tải question/answer annotations.

Downloader chỉ nhận inventory tường minh, HTTPS/host/path cho phép, robots, rate limit và retry có giới hạn; kiểm status/content type/size/signature/checksum, raw theo content hash không ghi đè. Từng acquisition lưu revision, UTC timestamp, terms, attribution, size và SHA-256 tính từ bytes. Raw/processed/annotation thật đều nằm trong thư mục bị Git exclude.

Một PDF TiniX 4.757.059 byte được thử **riêng**, ngoài 100 text. Đây là scan, thiếu OCR engine nên UNREADABLE; không tính là thành công của PDF/OCR. Hai link PDF Hòa Phát được khảo sát nhưng downloader chặn do robots HTTP 403.

## Tiền xử lý và cấu trúc

Giữ nguyên raw file, raw page, marker trang/HTML nguồn. Text qua NFC, xử lý whitespace/control chars bảo thủ; không sửa số OCR bằng đoán, không xóa dấu hoặc header/footer. Sentence spans tính trên normalized page, ID ổn định theo trang/thứ tự. Section detection dùng từ khóa tiêu đề và được coi là heuristic.

Bảng HTML nguồn giữ markup/span. Bảng đơn giản có rows/cells/header; bảng merged giữ raw HTML và warning, không giả lập grid. PDF table extractor dùng pdfplumber đường kẻ và bbox khi có. Không nối bảng xuyên trang, không huấn luyện table detector.

Number normalizer dùng Decimal và string; không FX, không tính YoY, không kiểm chứng claim. Quy ước dấu phân cách chưa xác định giữ ambiguous. Locale pilot là null, nên số tiền có dấu phân cách phần lớn chưa normalize. Metric, unit và kỳ của candidate chưa đủ ngữ cảnh giữ pending/null; không phải gold facts.

Schema chi tiết tại `DATA_CONTRACT_PROPOSAL.md`: pages/sentences/tables/cells/facts/provenance/quality/version. Đây là producer proposal của TV1, chờ contract chung TV5. Import structured JSON cho phép bổ sung text/bảng có nguồn khi OCR chưa sẵn sàng.

## Chất lượng đo được

| Chỉ số pilot text | Kết quả |
|---|---:|
| Input / attempted / records | 100 / 100 / 100 |
| Schema pass / fail | 99 / 1 |
| Pass trên record tạo ra / toàn bộ input | 99% / 99% |
| Partial documents / pages cần review | 19 / 43 |
| Không tạo được record / UNREADABLE text | 0 / 0 |
| Công ty nguồn | 9 |
| Training-ready / main corpus | 0 / 0 |
| Tables có markup / cells trong grid đơn giản | 6.676 / 98.917 |
| Annotation inputs / manual number samples | 100 / 100 |
| Human reviewed / gold summary | 0 / 0 |

99% là **schema validation**, không chứng minh text, số hay bảng đúng 99%. Một record chưa có bằng chứng ngày kết thúc kỳ và vẫn được giữ trong thống kê lỗi. Partial có nghĩa ít nhất một trang bị heuristic đánh dấu; không đưa vào training. Số table bao gồm bảng còn giữ dạng raw HTML, không phải 6.676 bảng đã trích hoàn chỉnh. Không có gold OCR để đo CER/WER hoặc độ chính xác số; những chỉ số này NOT MEASURED.

## Trùng lặp, split và annotation

Exact raw SHA-256 và normalized checksum; near duplicate dùng exact shingle Jaccard, width 5, threshold 0,85 khởi tạo, không tối ưu bằng gold. Chỉ tạo nhóm liên kết, không xóa raw hoặc bỏ báo cáo khác kỳ/scope. Cần xem `pilot100_duplicate_report.json` cho số đo trên pilot; không có cặp vượt ngưỡng không chứng minh hoàn toàn không có template/revision overlap.

Splitter gom connected groups theo company/checksum/near duplicate/revision/parent/related/leakage group. Tỷ lệ 80/10/10 seed 42 là đề xuất. **Không có split thật**: corpus gate đang BLOCKED vì metadata/readiness chưa đủ. Leakage trên split chính N/A; unit test có tình huống leakage đúng/sai synthetic. HNX là external, không vào test chính. Không đóng băng test nhãn thay TV4.

Annotation input giữ evidence và ô nhãn trống. 100 mẫu số là hàng chờ review; parser output tách khỏi expected_value_human. TV4 cung cấp guideline/adjudication; training cần annotator + reviewer, validation/test hai người độc lập. Chưa có nhãn được human review.

## Version, tái tạo và giới hạn

Data version hiện tại là `tv1-3decf33446879b80fbb8`, processing version `tv1-0.1.0`. Raw text tổng cộng 17.070.445 byte; lineage checksums thực tế nằm trong `reports/tv1/pilot100_integrity.json`. Source tree hash bổ sung cho commit vì thay đổi chưa commit. Resume thật trên 100 tài liệu đã giữ nguyên version/manifest checksum, bằng chứng tại `reports/tv1/reproducibility.json`. Chạy theo `README.md` với inventory revision cố định, download limit20 rồi100 và build exploratory. Các timestamp vận hành tách khỏi nội dung định danh; mọi resume kiểm raw/processed checksums.

Tái tạo yêu cầu Internet, phiên bản dependency phù hợp, nguồn còn truy cập được và quyền dùng còn hiệu lực. Kết quả đã kiểm trên Windows/Python 3.12; chưa chạy Linux/Colab. OCR Tesseract chưa cài, table merged/borderless và encoding lỗi còn hạn chế; word count là whitespace words, không phải BARTpho tokens. Không mở corpus 1.000+ hoặc upload dữ liệu nếu chưa có quyền và công cụ dedup quy mô phù hợp.

Không phù hợp: huấn luyện/evaluation chính thức ngay từ pilot này, đánh giá summarization bằng nhãn chưa review, tư vấn đầu tư, sử dụng thương mại trái license, công bố lại raw/processed, hoặc dùng schema pass làm độ chính xác số.
