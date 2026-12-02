# DocumentRecordV1 — producer proposal TV1

**Trạng thái: PENDING TV4/TV5 và owner consumer review.** Không có schema chung trong repository tại thời điểm triển khai. Model dataclass của producer nằm ở `src/preprocess/document_record.py`; không tạo `schemas/` hoặc sửa interface của thành viên khác.

## Field và kiểu

| Field | Kiểu/ý nghĩa |
|---|---|
| schema_version, contract_status | string `1`, `proposal_tv1` |
| document_id | `sha256:` + 64 hex của raw bytes; đổi file là đổi ID |
| company_id, exchange, index_group, sector_type | string hoặc null nếu chưa xác minh; directory ticker được ghi là assertion của nguồn, không phải xác nhận chỉ số |
| report_type | annual/quarterly kết hợp consolidated/separate; pending không vượt schema readiness |
| period_end | ISO date hoặc null; validator yêu cầu date hợp lệ cho schema pass |
| source_url, provenance | URL gốc, raw relative path, raw SHA-256, source ID/revision/license, attribution/terms/approval và bằng chứng ngày nếu lấy từ text |
| pages | document_id, page, raw_text, text NFC, extraction_method, status/warnings; tọa độ/các tham số OCR khi thực sự có |
| sentences | sentence_id, document_id, page, text, source_order, source_span, span_coordinate, section_type |
| tables | table_id, page, title/section/unit/currency nếu có, headers/rows/cells, bbox, method/warnings; HTML gốc/span nếu nguồn cung cấp |
| facts | Các cell số được parse, giữ row/column labels và evidence_ids; candidate pending, không phải gold hay claim đã xác minh |
| gold_extractive_ids, gold_summary, annotation_status | `[]`, `null`, `unlabeled`; producer không cấp trạng thái reviewed |
| processing_status | success/partial; UNREADABLE xuất failure outcome, không xuất record rỗng |
| corpus_status, training_ready | pending/main_eligible/external_hnx và boolean; schema pass không đồng nghĩa training_ready |
| data_version, processing_version, config_hash, normalized_checksum | Lineage và tái lập |

## ID và tọa độ

- Page number bắt đầu từ 1; marker OCR giữ đúng số trang nguồn, không tự đánh lại. Marker được gắn `source_ocr_page_marker_unverified`, không khẳng định đã đối chiếu PDF. TXT không có marker chỉ là logical page và bị chặn khỏi readiness.
- Sentence ID `pN-sK`, table `pN-tK`, cell `pN-tK-rR-cC`; dùng cùng document_id. Cell row/column bắt đầu từ 0. `source_order` câu bắt đầu từ 0, liên tục trong tài liệu.
- Sentence span là `[start,end)` trên **normalized page**, tính bằng Unicode code points của Python; `span_coordinate=normalized_page_unicode_codepoints`. Giữ nguyên raw page và raw file cho audit. Không giả vờ đây là offset trên raw.
- PDF bbox theo pdfplumber `(x0, top, x1, bottom)` đơn vị point, gốc phía trên trái. Không có bbox thì null. OCR TSV hiện chỉ dùng text/confidence thật; không phát sinh bbox giả.
- TXT HTML giữ `raw_html`, `raw_page_span` trên raw page. Cell chưa có offset/bbox thì null; truy vết qua document/page/table/cell và HTML gốc. Không coi table span là bbox cell.
- Bảng có rowspan/colspan giữ nguyên HTML và warning, không đoán grid hoặc nối bảng xuyên trang. Header lấy hàng đầu chỉ là heuristic cần review.

## Số và fact candidate

`normalize_number` giữ raw_value/raw_unit, normalized_value là Decimal string hoặc null, scale_factor string, unit/currency, parsing_status và warnings. Chỉ dùng dấu chấm nghìn/dấu phẩy thập phân khi `number_locale=vi` được cung cấp rõ. Pilot OCR không có bằng chứng quy ước cho toàn tài liệu nên locale để null; các chuỗi như `1.234` giữ ambiguous. Dấu gạch không thành zero. Không quy đổi FX.

Fact chứa value string, raw_value, metric là row label chưa map ontology, metric_status=pending, unit/period null khi thiếu, page/evidence_ids. Không tính YoY/biên lợi nhuận, không gán verified/unsupported/conflict. TV4 quyết định ontology metric, diễn giải kỳ/unit và guideline.

## Gate và lỗi

Validator trả danh sách lỗi theo field, kiểm identity/page/sentence span/order/cell parent/evidence/decimal/annotation/raw integrity. Readiness cần snapshot có checksum, source URL, index_group, effective_from/effective_to và company_ids; không dùng snapshot không đúng kỳ. Partial bị chặn.

Mã lỗi chính: `UNREADABLE`, `RAW_CHECKSUM_MISMATCH`, `PROCESSED_CHECKSUM_MISMATCH`, `NO_INPUT_DOCUMENTS`, `NO_ELIGIBLE_MAIN_CORPUS`, `TOO_FEW_INDEPENDENT_GROUPS`, `LEAKAGE_DETECTED`. CLI trả nonzero khi bước yêu cầu thất bại; preprocessing vẫn xuất outcome riêng cho từng tài liệu lỗi để batch có thể audit.

## Cần thống nhất

TV5 duyệt tên field, version và contract consumer; TV4 duyệt fact schema, annotation guideline, quality gate và bộ manual samples; TV2 review table representation/câu/source_order. Split 80/10/10 và Jaccard 0,85 là khởi tạo, không phải tỷ lệ/ngưỡng đã phê duyệt. Không đóng băng nhãn test hoặc công bố dataset release trong module này.
