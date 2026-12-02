# Báo cáo triển khai TV1 — 2026-12-01

## A. Tóm tắt kết quả

Đã trực tiếp triển khai module TV1, tải hợp lệ 100 report text và chạy preprocessing/validation/dedup/EDA/annotation preparation. Pilot 20 đã được xử lý và đánh giá trước khi mở rộng. Có 99/100 record đạt schema, nhưng **0 record training-ready** vì metadata corpus chính chưa xác minh. Trạng thái nghiệm thu toàn phần TV1: **PARTIAL**.

Đã kiểm thử riêng một PDF scan thật có license rõ: 40 trang, UNREADABLE khi thiếu Tesseract. Không dùng kết quả nhập OCR text để tuyên bố PDF extraction/OCR thành công. Nguồn PDF IR Hòa Phát bị robots HTTP 403 và được chặn đúng chính sách.

Blocker: Tesseract vie+eng; snapshot HOSE đúng kỳ/sector/scope metadata; một record thiếu date evidence; TV4 guideline/review; TV5/consumer duyệt producer contract và split policy. Không mở thêm corpus ngoài 100 text được phép.

## B. Cấu trúc thực tế

```text
BTL_NLP-/
├── README.md                              # nguyên trạng
├── requirements-tv1.txt
├── configs/data/
│   ├── pilot.json
│   ├── sources.json
│   ├── pdf_probe.json
│   ├── pdf_probe_items.json
│   ├── tinix_pdf_probe.json
│   └── tinix_pdf_probe_items.json
├── src/data/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── source_registry.py
│   ├── downloader.py
│   ├── dataset_importer.py
│   ├── manifest.py
│   ├── validator.py
│   ├── deduplication.py
│   ├── splitter.py
│   ├── versioning.py
│   ├── statistics.py
│   └── annotation.py
├── src/preprocess/
│   ├── __init__.py
│   ├── document_record.py
│   ├── processor.py
│   ├── pdf_reader.py
│   ├── ocr.py
│   ├── text_reader.py
│   ├── text_normalizer.py
│   ├── sentence_splitter.py
│   ├── section_detector.py
│   ├── table_extractor.py
│   └── number_normalizer.py
├── scripts/tv1/
│   ├── prepare_pilot.py
│   └── verify_artifacts.py
├── tests/tv1/
│   ├── conftest.py
│   ├── test_cli.py
│   ├── test_data.py
│   ├── test_downloader.py
│   ├── test_pdf.py
│   ├── test_preprocess.py
│   └── fixtures/
│       ├── extracted.json
│       ├── source.json
│       └── document_record_v1.json
├── docs/
│   ├── PHAN_CONG_CONG_VIEC.md              # nguyên trạng
│   └── tv1/
│       ├── IMPLEMENTATION_PLAN.md
│       ├── PROGRESS.md
│       ├── README.md
│       ├── DATA_SOURCES.md
│       ├── DATA_CONTRACT_PROPOSAL.md
│       ├── DATA_CARD.md
│       ├── DATA_QUALITY_REPORT.md
│       ├── ANNOTATION_HANDOFF.md
│       ├── HANDOFF.md
│       └── FINAL_REPORT.md
├── reports/tv1/                            # aggregate/checksum, không có text nguồn
│   ├── verification.json
│   ├── source_audit.json
│   ├── reproducibility.json
│   ├── report_types.svg
│   ├── report_years.svg
│   ├── pilot20_*.json
│   ├── pilot100_*.json
│   ├── pdf_probe_*.json
│   └── local/                             # ignored: log/coverage/render tạm
├── data/                                  # ignored, chỉ cục bộ
│   ├── tv1-local/                         # 100 text; raw/metadata/manifests/processed
│   ├── tv1-pdf-probe/                     # failure log của hai link IR
│   └── tv1-tinix-pdf/                     # một PDF scan thật + diagnostic
└── .venv-tv1/                             # ignored
```

Dấu `*` ở cây trên nhóm các báo cáo aggregate đã tạo; danh sách đầy đủ có thể lấy bằng `git ls-files --others --exclude-standard`. Không tạo thư mục model/verifier/evaluation/pipeline/schema chung.

## C. Module, input/output và dependency

| Module | Input → output | Dependency và giới hạn |
|---|---|---|
| source_registry, downloader | Source approval + inventory URL → bytes đã kiểm tra hoặc failure event | stdlib urllib/robots; rate limit/retry/timeout/cap; HF cache/CDN redirect có allowlist và kiểm robots |
| dataset_importer, manifest | PDF/TXT/structured JSON + metadata → immutable raw + SHA-256 + acquisition events | stdlib, pathlib; cap/phạm vi từng nguồn; không sửa raw |
| pdf_reader, ocr | PDF theo trang → native/OCR text, methods/warnings và tables | pdfplumber/PDFium; Tesseract ngoài Python phải có sẵn; engine thiếu được báo lỗi |
| text_reader, table_extractor | OCR PAGE/HTML hoặc PDF grid → pages/tables/cells/raw spans/bbox khi có | stdlib HTMLParser + pdfplumber; merged grid giữ raw thay vì đoán |
| text_normalizer, sentence_splitter, section_detector | Raw page → NFC/câu/span/thứ tự/section | stdlib, heuristic bảo thủ; không extractor/salience |
| number_normalizer | Raw numeric representation + locale/unit đã biết → Decimal string/status | Decimal; ambiguous giữ null, không kiểm chứng claim |
| processor, document_record, validator | Raw manifest + config → producer proposal + field errors/readiness | Dataclass; gold rỗng/unlabeled; snapshot/readiness gate |
| deduplication, splitter | Records/checksums/metadata → duplicate groups và connected company splits | Exact shingle Jaccard pilot, không xóa raw; chặn corpus pending/leakage/quá ít nhóm |
| versioning | Input/config/code/runtime → immutable data version + outcomes/quarantine/resume | Commit/source-tree/input/output/config hashes; không release chung |
| statistics, annotation | Actual records + outcomes → EDA/statistics và unreviewed annotation inputs | Không hardcode số EDA; giữ failures trong mẫu số; không gold generation |

Runtime/development packages khai riêng trong `requirements-tv1.txt`; không sửa lock chung. Phiên bản cài thực tế và coverage scope lưu tại `reports/tv1/verification.json`.

## D. Thống kê thực tế

| Chỉ số | Pilot text | Probe PDF riêng |
|---|---:|---:|
| Nguồn tìm thấy | API có 1.973 tệp report text; chọn 100 | 1 PDF TiniX chọn tải; hai link IR khác bị chặn robots |
| Đã tải/import | 100 | 1 |
| Đã thử preprocessing | 100 | 1 |
| Record tạo ra | 100 | 0 |
| Record hợp lệ / lỗi schema | 99 / 1 | 0 / 0 |
| UNREADABLE | 0 | 1 |
| Schema pass trên record tạo ra | 99% | N/A, không có record |
| Record hợp schema / toàn bộ input | 99% | 0% |
| Company source IDs | 9 | 1 (HPG, đã nằm trong pilot text) |
| Partial / trang cần review | 19 / 43 | 40 trang scan không đọc được |
| Exact/near pairs vượt cấu hình | 0 / 0 | N/A |
| Train / validation / test chính | 0 / 0 / 0 | 0 / 0 / 0 |
| Leakage trên split chính | N/A — chưa có split đủ điều kiện | N/A |
| Annotation document inputs | 100 | 0 |
| Mẫu số chuẩn bị manual review | 100 | 0 |
| Human-reviewed / gold summary | 0 / 0 | 0 / 0 |

Nếu tính cả hai loại đầu vào đã tải: 101 tài liệu đã thử, 100 record tạo ra, 99 hợp schema, một lỗi schema và một PDF UNREADABLE; số record hợp schema trên mọi input là 99/101 ≈ 98,02%. Không dùng tỷ lệ đó để gọi OCR hoặc chất lượng số đạt 98,02%.

Text pilot có 6.676 table markup, 98.917 cells trong grid parse được; số parse cell: parsed 10.285, ambiguous 71.198, missing 14.658, invalid 2.776. Một record FPT 2020 separate thiếu date evidence được giữ nguyên null. Xem `DATA_QUALITY_REPORT.md`; schema pass khác training readiness và khác độ chính xác số.

## E. Kiểm thử

**82 test pass, 0 fail, 0 skip; statement coverage 94,79522%** cho `src.data` và `src.preprocess`. Lint, format, mypy và compileall pass trên Windows/Python 3.12.10. Bằng chứng có trong `reports/tv1/verification.json`; XML/coverage chi tiết giữ cục bộ.

Test bao gồm HTTP mock/status/retry/checksum/robots, raw bất biến/encoding, Decimal Việt Nam/ambiguous/OCR lỗi, span/ID/evidence/schema, bảng/PDF bytes synthetic, OCR adapter thiếu engine/timeout/mock success, connected company splits/leakage/frozen immutable output, version/corrupt resume, CLI và failure denominator. Regression test bảo đảm OCR phục hồi tốt không bị warning native ép partial. Test synthetic/mock không được tính vào pilot thật.

Hạn chế chưa qua nghiệm thu: OCR engine thực chưa chạy thành công; PDF scan và bảng phức tạp chưa có gold review; split chính và human annotation chưa hình thành; chưa kiểm Linux/Colab.

## F. Hướng dẫn chạy PowerShell

Chạy từ repository root; hướng dẫn chi tiết/Colab/OCR/import ở `README.md` của TV1.

```powershell
py -3.12 -m venv .venv-tv1
.\.venv-tv1\Scripts\python.exe -m pip install --timeout 120 -r requirements-tv1.txt
.\.venv-tv1\Scripts\python.exe -m scripts.tv1.prepare_pilot
.\.venv-tv1\Scripts\python.exe -m src.data download --limit 20
.\.venv-tv1\Scripts\python.exe -m src.data preprocess --limit 20
.\.venv-tv1\Scripts\python.exe -m src.data validate
.\.venv-tv1\Scripts\python.exe -m src.data deduplicate
.\.venv-tv1\Scripts\python.exe -m src.data split
.\.venv-tv1\Scripts\python.exe -m src.data stats
.\.venv-tv1\Scripts\python.exe -m src.data prepare-annotation
.\.venv-tv1\Scripts\python.exe -m pytest tests/tv1 -q --cov=src.data --cov=src.preprocess
.\.venv-tv1\Scripts\python.exe -m src.data download --limit 100
.\.venv-tv1\Scripts\python.exe -m src.data build --limit 100 --exploratory
.\.venv-tv1\Scripts\python.exe -m scripts.tv1.verify_artifacts --label pilot100
```

Sau khi root đã có 100 raw, limit20 của preprocessing chọn deterministic 20 raw theo ID; pilot20 đo ban đầu được thực hiện khi root mới có 20 báo cáo. Để tái lập đúng cohort20 ban đầu cần tải 20 inventory đầu vào root mới rồi build20. Không xóa root hiện có. Dữ liệu hiện tại làm `validate/build100` exit1 vì một record invalid; `split` bị chặn vì corpus gate, không phải thiếu implementation.

Import file thủ công hợp lệ dùng `python -m src.data import --file <file> --metadata <metadata.json> --source-id <source được duyệt>` cùng config source thích hợp, như README. Không dùng source ViFinQA để nhập file ngoài text được phép.

## G. Artifact bàn giao

- TV2: `src/preprocess/`, fixture synthetic `tests/tv1/fixtures/document_record_v1.json`, thống kê độ dài; dữ liệu thật `data/tv1-local/processed/<version>/records/` và `documents.jsonl`, chỉ cục bộ và chưa training-ready.
- TV4: local `annotation/inputs.jsonl`, `manual_numbers.jsonl`, `summary.json`, cell/raw evidence/candidate; `ANNOTATION_HANDOFF.md`, `DATA_QUALITY_REPORT.md`.
- TV5: producer proposal, CLI/config/dependency riêng/test/fixture, reports/checksums và hướng dẫn tái tạo; `HANDOFF.md`.
- Version thực tế và checksum raw/processed/config/input/output/source tree: `reports/tv1/pilot100_integrity.json`; pointer cục bộ `data/tv1-local/manifests/latest.json`.
- Version cuối `tv1-3decf33446879b80fbb8`; resume thật 100 input giữ nguyên manifest checksum, bằng chứng `reports/tv1/reproducibility.json`. Biểu đồ aggregate từ số đo: `reports/tv1/report_types.svg`, `report_years.svg`.

## H. Các quyết định chưa phê duyệt

Contract chung; metric/fact ontology/guideline của TV4; nguồn dùng cho corpus chính, index snapshot và sector/scope; tỷ lệ split 80/10/10, ngưỡng Jaccard 0,85; freeze test và storage/release chung. `approved` trong local source registry không thay những quyết định này. ViFinTab GPL cần TV5 xem xét trước sử dụng; OpenHust chưa rõ license không tải.

## I. Git status

Nhánh `congviectv1-son`, HEAD ban đầu `6b83cf1`; giữ nguyên tên nhánh người dùng. Toàn bộ triển khai là file mới trong vùng TV1; hai file tracked ban đầu không sửa. Đã bảo vệ `/data/`, venv, cache/coverage và local reports bằng `.git/info/exclude`, không đổi chính sách repo chung. Không có raw/processed dataset trong danh sách Git untracked được bàn giao; không có file bàn giao >10 MB. Chưa staging/commit/push/merge/PR/upload.

Đề xuất chia review/commit: acquisition+provenance; preprocessing+producer; quality+dedup+split+version; test+docs. PR lớn do codebase TV1 được tạo từ đầu cần review theo phần; không tự tạo PR trong phiên này.

## J. Xác nhận phạm vi

Đã đối chiếu file mới với ownership TV1. Không triển khai BiLSTM-Attention, embedding/extractor/baseline salience/EvidenceBundle, BARTpho/ViT5/fine-tune/generator/SummaryDraft, Numerical Verifier/claim checking/evaluation harness, CI/CD/branch protection/CODEOWNERS/release/frontend/API hoặc pipeline end-to-end NLP. Không sửa contract chung/README/phân công, không quyết định gold review/freeze thay TV4/TV5. `build` chỉ là luồng dữ liệu TV1 được yêu cầu.
