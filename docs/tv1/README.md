# Module dữ liệu TV1

Module chạy CPU, hỗ trợ Windows/Linux/Colab, không gọi model, generator hay verifier. Producer contract đang là đề xuất. Dữ liệu hiện có chỉ phục vụ thử nghiệm cục bộ; không được coi là corpus huấn luyện chính thức.

## Cài đặt trên Windows PowerShell

Chạy tại repository root. Máy hiện tại có Python 3.12 nhưng alias `python` của Windows Store có thể không chạy trong sandbox; dùng `py -3.12` để tạo môi trường, sau đó gọi trực tiếp interpreter của venv. Không cần activate hoặc sửa ExecutionPolicy.

```powershell
py -3.12 -m venv .venv-tv1
.\.venv-tv1\Scripts\python.exe -m pip install --timeout 120 -r requirements-tv1.txt
.\.venv-tv1\Scripts\python.exe -m src.data --help
```

Dependencies riêng, không thay lock chung: pdfplumber MIT để lấy text/bbox/bảng; transitive pdfminer.six MIT, Pillow HPND và PDFium renderer pypdfium2 Apache-2.0/BSD; pytest MIT/pytest-cov MIT để test/coverage, ruff MIT/Apache-2.0 và mypy MIT để kiểm code. Không tải framework học sâu. Môi trường thực tế ghi trong `reports/tv1/verification.json`; dung lượng venv là cục bộ, không đưa lên Git.

## Tạo pilot và chạy từng bước

JSON config được chọn để dùng standard library, không cần YAML parser. Đường dẫn tương đối được tính từ thư mục làm việc; chạy các lệnh từ repo root. `--root` ghi đè nơi lưu dữ liệu. Chỉ chạy một acquisition job trên mỗi root để bảo toàn event log/cap nguồn.

```powershell
.\.venv-tv1\Scripts\python.exe -m src.data audit-sources
.\.venv-tv1\Scripts\python.exe -m scripts.tv1.prepare_pilot
.\.venv-tv1\Scripts\python.exe -m src.data download --limit 20 --dry-run
.\.venv-tv1\Scripts\python.exe -m src.data download --limit 20
.\.venv-tv1\Scripts\python.exe -m src.data preprocess --limit 20
.\.venv-tv1\Scripts\python.exe -m src.data validate
.\.venv-tv1\Scripts\python.exe -m src.data deduplicate
.\.venv-tv1\Scripts\python.exe -m src.data stats
.\.venv-tv1\Scripts\python.exe -m src.data prepare-annotation
```

Sau khi đánh giá pilot 20, giới hạn tối đa **100** report text đã được người dùng duyệt cho phiên này:

```powershell
.\.venv-tv1\Scripts\python.exe -m src.data download --limit 100
.\.venv-tv1\Scripts\python.exe -m src.data build --limit 100 --exploratory
.\.venv-tv1\Scripts\python.exe -m scripts.tv1.verify_artifacts --label pilot100
```

`build` chỉ điều phối tầng dữ liệu TV1. Nó lưu preprocessing/validation/dedup/EDA/annotation trước khi trả nonzero nếu có input/schema lỗi. Với corpus hiện tại 99/100 record hợp schema, vì vậy nonzero là hành vi mong muốn: không bỏ mẫu thiếu ngày để làm đẹp kết quả. `--exploratory` tạo gate BLOCKED cho corpus chính, không tạo train/validation/test.

## Import thủ công

Chuẩn bị source record có URL/terms/accessed_at, license hoặc quyền sử dụng cụ thể, approval_reference và allowed_formats; metadata có company_id, report_type, period_end, source_url và các thông tin đã xác minh. Giá trị chưa xác minh để null. Thêm nguồn hợp lệ vào một file cấu hình riêng của bạn; không dùng source ViFinQA để nhập QA/JSON/PDF ngoài phạm vi quyền dùng.

```powershell
.\.venv-tv1\Scripts\python.exe -m src.data import --config configs/data/pilot.json --file path/to/report.txt --metadata path/to/metadata.json --source-id your_approved_source
```

Lệnh mẫu có placeholder; source/file của bạn phải có thật. Có thể import PDF, TXT hoặc JSON có `pages: [{page, raw_text, extraction_method, tables: [...]}]`. Xem fixture synthetic tại `tests/tv1/fixtures/extracted.json` cho dạng bảng. Importer giữ raw theo SHA-256, không sửa raw.

## PDF và OCR

```powershell
.\.venv-tv1\Scripts\python.exe -m src.data download --config configs/data/tinix_pdf_probe.json --limit 1
.\.venv-tv1\Scripts\python.exe -m src.data preprocess --config configs/data/tinix_pdf_probe.json --limit 1
.\.venv-tv1\Scripts\python.exe -m src.data stats --config configs/data/tinix_pdf_probe.json
```

Probe TiniX hiện là scan và trả UNREADABLE khi thiếu engine. Probe Hòa Phát trong `pdf_probe.json` đã xác định đúng URL nhưng robots.txt HTTP 403; downloader chặn, không bypass. Không coi thử nghiệm OCR text nhập sẵn là kiểm thử PDF/OCR thành công.

OCR dùng Tesseract **cục bộ**, ngôn ngữ `vie+eng`, DPI/timeout/pixel cap cấu hình được. Windows: cài Tesseract từ nguồn phân phối bạn tin cậy, cài `vie.traineddata` và `eng.traineddata`, thêm executable vào PATH, xác nhận bằng `tesseract --version` và `tesseract --list-langs`. Không tự cài công cụ hệ thống trong phiên này. Khi thêm engine, runtime identity thay đổi và tạo version dữ liệu mới. Tesseract Apache-2.0; không gửi ảnh lên cloud.

PDF có text tốt không OCR; trang text quá ngắn/lỗi encoding được thử fallback. Nếu tất cả trang không dùng được, giữ failure manifest và không sinh record rỗng. Bảng PDF hiện dùng đường kẻ; không bảo đảm bảng không đường kẻ/scan. Bảng OCR HTML có merged cells giữ markup gốc và cảnh báo, không tự khôi phục cell.

## Split, leakage và version

```powershell
.\.venv-tv1\Scripts\python.exe -m src.data split
```

Trên pilot hiện tại lệnh này **phải thất bại**: metadata chỉ số/ngành chưa xác minh và có record lỗi schema. Khi đủ corpus chính, cung cấp snapshot đúng kỳ có checksum/source_url/index_group/effective_from/effective_to/company_ids; mọi nhóm công ty, parent/related report, revision, checksum và near duplicate được nối trước khi chia. Cần ít nhất ba nhóm độc lập. HNX bị giữ ngoài corpus chính. Artifact split nằm trong version + hash của quyết định chia; immutable, không ghi đè test cũ. Việc đóng băng nhãn/test chính thức thuộc TV4/TV5.

Version gắn raw manifest semantic checksum + config + processing/schema version + git commit + hash source TV1 + runtime PDF/OCR. Timestamp nằm trong event/run metadata. Resume luôn kiểm raw/record checksums. Chạy lại cùng input/config/code giữ version và nội dung; code/config thay đổi tạo version mới. Không chạy đồng thời writer vào cùng root. Jaccard chính xác giới hạn 500 tài liệu; cần audit MinHash/LSH trước corpus 1.000+.

## Kiểm thử

```powershell
.\.venv-tv1\Scripts\python.exe -m pytest tests/tv1 -q --cov=src.data --cov=src.preprocess --cov-report=term-missing
.\.venv-tv1\Scripts\python.exe -m ruff check --isolated --select E4,E7,E9,F,I src/data src/preprocess scripts/tv1 tests/tv1
.\.venv-tv1\Scripts\python.exe -m ruff format --isolated --line-length 100 --check src/data src/preprocess scripts/tv1 tests/tv1
.\.venv-tv1\Scripts\python.exe -m mypy --namespace-packages --explicit-package-bases --ignore-missing-imports src/data src/preprocess scripts/tv1
```

Tất cả network trong unit test được mock; PDF kiểm thử tổng hợp có nhãn synthetic, không được tính vào pilot. `test_pdf.py` thực sự parse bytes PDF và bảng đường kẻ synthetic; OCR success trong test là mock, không phải kết quả engine thực.

## Colab/Linux

```bash
python3 -m venv .venv-tv1
.venv-tv1/bin/python -m pip install -r requirements-tv1.txt
.venv-tv1/bin/python -m scripts.tv1.prepare_pilot
.venv-tv1/bin/python -m src.data download --limit 20
.venv-tv1/bin/python -m src.data build --limit 20 --exploratory
```

Nếu người vận hành chủ động cài OCR trên Colab: `apt-get install tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng`. Không mount/upload dataset sang Drive tự động. Quyền dùng hiện tại giới hạn cục bộ; cần xác nhận quyền lưu ở môi trường cloud trước khi chuyển dữ liệu thật sang Colab. Các lệnh Colab là hướng dẫn, chưa được chạy trên Linux trong phiên này.

## Bảo vệ artifact

Session đã thêm **Git exclude cục bộ** cho `/data/`, `/.venv-tv1/`, coverage/cache, `/reports/tv1/local/`, `/tmp/`. Không đổi chính sách ignore chung/CI. Xác nhận `git check-ignore data/tv1-local/raw/...` trước khi staging thủ công; clone mới phải thiết lập exclude tương đương trước tải. Không dùng `git add .`. Đề nghị TV5 bổ sung ignore rule chuẩn. Báo cáo aggregate/checksum và fixture synthetic nhỏ có thể review trên Git; raw/processed/annotation thật giữ cục bộ, không upload.
