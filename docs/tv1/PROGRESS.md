# Tiến độ TV1

## M0 — DONE (nguồn sử dụng có điều kiện)

- Đã đọc toàn bộ phân công, README và master prompt.
- Git sạch ban đầu, nhánh `congviectv1-son`, origin đúng dự án, HEAD `6b83cf1`.
- Repository ban đầu chỉ có README và tài liệu phân công; không có AGENTS.md/schema chính thức.
- Python qua Windows Store alias bị sandbox từ chối; `py -3.12` chạy ngoài sandbox, Python 3.12.10. Đã tạo `.venv-tv1` riêng và cài dependency TV1.
- Không tìm thấy Tesseract/Poppler trong PATH. Không tự cài phần mềm hệ thống.
- Đã khảo sát năm nguồn dataset/nguồn chính thức; source card/API và revision có bằng chứng tại `DATA_SOURCES.md`, `reports/tv1/source_audit.json`.
- Người dùng đã duyệt tối đa 100 ViFinQA text cho local academic noncommercial preprocessing. Đã xác minh phần BCTC text kế thừa CC BY-NC 4.0 từ TiniX. Không tải QA/annotation. Phần chưa xác minh giữ pending.

## M1 — DONE cho pilot OCR text, PARTIAL cho nghiệm thu corpus chính

- `python -m scripts.tv1.prepare_pilot`, `python -m src.data download --limit 20`, `python -m src.data build --limit 20 --exploratory` đã chạy thực tế.
- Pilot 20: 20 input/attempted/record, 20 schema pass, 0 fail, 9 source company IDs, 1 partial/1 trang cần review. Không có record training-ready vì sàn/ngành/index snapshot chưa xác minh.
- Artifact bằng chứng: `reports/tv1/pilot20_statistics.json`, `pilot20_validation.json`, `pilot20_duplicates.json`; raw/processed giữ cục bộ, Git exclude.
- Source metadata là assertion nguồn, không giả định VN30/VN100. Không đổi source/contract thành approved chung.

## M2 — DONE cho chạy 100 text và kiểm thử code, PARTIAL cho OCR/PDF chất lượng thực

- Sau đánh giá 20, đã chạy `download --limit 100` và `build --limit 100 --exploratory`.
- 100 input thực, 100 attempted, 100 records, 99 schema pass, 1 fail (FPT 2020 separate thiếu date evidence), 0 record thất lạc, 19 partial và 43 trang cần review. Pass/record = 99%, pass/input = 99%. Không loại mẫu lỗi khỏi mẫu số.
- Build/validate exit 1 đúng thiết kế vì record thiếu ngày; artifacts/diagnostic vẫn được lưu. Không tự điền ngày để pass.
- Bảng nguồn: 6.676 markup; 98.917 cells ở grid parse được. Đây không phải số bảng PDF/OCR hoàn chỉnh.
- Dedup đã chạy với exact checksum/Jaccard 0,85; không có cặp vượt ngưỡng khởi tạo. Không xóa raw. Split chính BLOCKED: 0 training-ready; leakage chính N/A.
- Chuẩn bị 100 annotation input và 100 manual number samples thật, tất cả pending/unlabeled, human reviewed=0. Còn chờ guideline/review TV4.
- PDF probe riêng: một PDF TiniX HPG 2024 riêng lẻ, 40 trang scan, raw 4.757.059 bytes. Không có text layer sử dụng được; thiếu Tesseract nên UNREADABLE, 0 record. Đây là kiểm thử failure thật, không phải OCR thành công. Diagnostic từng trang nằm trong processed manifest.
- Hai PDF IR Hòa Phát bị robots.txt HTTP 403; đã dừng, không bypass. Đã tìm được TiniX PDF hợp license thay thế để probe.

## M3 — BLOCKED mở rộng corpus chính/1.000+

- Giới hạn được duyệt là 100 text, đã đạt và dừng tải. Chưa có snapshot chỉ số đúng kỳ/sector/scope metadata được review.
- Không mở 1.000+, không gán nhãn tự động, không công bố split test. Jaccard hiện giới hạn 500, cần đánh giá MinHash/LSH trước mở rộng.

## M4 — DONE cho artifact module; PARTIAL cho nghiệm thu TV1 toàn phần

- Hoàn thiện acquisition/import/manifest/raw integrity, preprocessing PDF/text/HTML table/OCR adapter, producer proposal, validation, dedup/group split/leakage, version/resume, EDA và annotation preparation.
- Tests cuối: **82 passed, 0 failed, 0 skipped**; statement coverage **94,79522%** trên `src.data` và `src.preprocess`. Test PDF parse bảng là synthetic, OCR success/network là mock. Không tính chúng vào pilot.
- Lint E4/E7/E9/F/I, format line length 100, mypy và compileall đã chạy pass. Exact commands trong README và `reports/tv1/verification.json`.
- Đã sửa lỗi test fixture mới thiếu import Path rồi chạy lại toàn bộ suite; số cuối là kết quả chạy lại, không dùng lượt test lỗi.
- Review cuối phát hiện warning native LOW_TEXT vẫn ép trang được OCR phục hồi tốt thành partial; đã sửa để quyết định chất lượng từ text hiện tại, giữ warning lịch sử cho audit, và thêm regression test.
- `verify_artifacts` kiểm lại raw/processed/output manifest trước xuất báo cáo; fixture producer JSON nhỏ có checksum khớp fixture raw.
- Version cuối `tv1-3decf33446879b80fbb8`, raw text 17.070.445 byte. Đã chạy resume thật 100 input, version/manifest checksum không đổi và source hash khớp mã hiện tại; xem `reports/tv1/reproducibility.json`.
- Đã render/xem trực quan trang đầu PDF probe: báo cáo riêng Hòa Phát kết thúc 31/12/2024, phù hợp filename nguồn; ảnh chỉ lưu tại `reports/tv1/local/`, không xuất lên Git.
- Git giữ nhánh người dùng `congviectv1-son`; chỉ thêm vùng TV1, không sửa README/phân công, không tạo model/verifier/evaluation/pipeline/CI/shared schema.
- Đã dùng `.git/info/exclude` cục bộ bảo vệ data, venv, cache/coverage/local reports. Không staging, commit, push, merge, PR hoặc upload.

## File và lệnh chính để tiếp tục

- Source: `src/data/`, `src/preprocess/`; configs `configs/data/`; scripts `scripts/tv1/`; tests/fixtures `tests/tv1/`.
- Docs: README, DATA_SOURCES, DATA_CARD, DATA_CONTRACT_PROPOSAL, DATA_QUALITY_REPORT, ANNOTATION_HANDOFF, HANDOFF và FINAL_REPORT dưới `docs/tv1/`.
- Run: `python -m src.data build --limit 100 --exploratory` (exit 1 hiện là mong đợi vì một record invalid).
- Audit checksum/export: `python -m scripts.tv1.verify_artifacts --label pilot100`.
- Latest local version: đọc `data/tv1-local/manifests/latest.json`; metadata version kiểm trong `reports/tv1/pilot100_integrity.json`. Không ghi đè version cũ khi sửa pipeline.
- Test: `python -m pytest tests/tv1 -q --cov=src.data --cov=src.preprocess`; interpreter hiện tại dùng `.\.venv-tv1\Scripts\python.exe`.

## Dependency/blocker còn lại

TV5/consumer duyệt contract, source/dependency và split policy; xác minh snapshot HOSE đúng kỳ, sector/scope; TV4 guideline/annotation/review/freeze test; cài Tesseract vie+eng khi người vận hành sẵn sàng; kiểm chất lượng PDF/bảng/OCR với gold thực. Không đánh dấu TV1 hoàn thành toàn phần khi những điều kiện này chưa đạt.
