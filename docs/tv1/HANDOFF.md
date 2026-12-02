# Bàn giao TV1

## TV2

- Producer: `src/preprocess/processor.py`, dataclass `document_record.py`; input raw manifest + config, output DocumentRecordV1 đề xuất.
- Fixture nhỏ an toàn: `tests/tv1/fixtures/extracted.json`, `source.json`, `document_record_v1.json`. Tất cả synthetic, không có nhãn vàng.
- Thử nghiệm thật giữ cục bộ: `data/tv1-local/processed/<version>/documents.jsonl` và `records/`; tìm version qua `manifests/latest.json`.
- Có sentences/source_order/page/span, cấu trúc bảng khi parse được và HTML gốc khi chưa được. `gold_summary=null`, `annotation_status=unlabeled`; không đủ để train/evaluate summarization.
- Độ dài và chất lượng tại `reports/tv1/pilot100_statistics.json`, Data Card và Quality Report. Main-corpus readiness hiện bằng 0; không dùng mặc định cho model.

## TV4

- Candidate/normalizer: `src/preprocess/number_normalizer.py`, `table_extractor.py`; Decimal string, raw evidence, labels/unit/period nullable.
- `annotation/inputs.jsonl`, `annotation/manual_numbers.jsonl`, `annotation/summary.json` trong local version; 100 mẫu số chờ review, không có mẫu reviewed.
- Chi tiết dependency/quy trình: `ANNOTATION_HANDOFF.md`; schema fact và cách diễn giải evidence cần TV4 duyệt. Không triển khai Numerical Verifier hoặc metric factuality.

## TV5

- Contract proposal: `DATA_CONTRACT_PROPOSAL.md`, producer + synthetic fixture; không có thay đổi `schemas/` chung.
- CLI: `python -m src.data --help`; reproduction: `README.md`, `configs/data/`, `scripts/tv1/prepare_pilot.py`, `verify_artifacts.py`.
- Dependency riêng `requirements-tv1.txt`; test `tests/tv1/`. Lint/format/type/coverage ghi tại `reports/tv1/verification.json`.
- Aggregate reports/checksums tại `reports/tv1/`; raw/processed/annotation thật bị local Git exclude, không upload/commit. TV5 cần tạo ignore rule chung trước clone/tích hợp và kiểm license theo quy định nhóm.
- Current branch `congviectv1-son` giữ nguyên tên người dùng; khác mẫu `feat/<module>-<issue>` trong phân công nên cần TV5 xác nhận khi chuẩn bị PR. Chưa commit/push/merge/PR.

## Điều kiện bàn giao còn mở

1. TV5/owner consumer duyệt contract proposal và dependency; source approval cục bộ không đồng nghĩa phê duyệt corpus chung.
2. Xác minh snapshot chỉ số đúng kỳ, sàn/ngành, report scope và kỳ thiếu trước readiness/split chính.
3. Cài Tesseract và ngôn ngữ Việt/Anh để kiểm thử OCR thật; review bảng scan/merged và chất lượng số bằng người.
4. TV4 ban hành guideline, review 100 mẫu, điều phối nhãn và freeze test chính thức.
5. Review ngưỡng dedup và tỷ lệ split trên corpus đủ điều kiện. MinHash/LSH trước khi mở 1.000+; giới hạn hiện tại không được âm thầm bỏ qua.

Đề xuất review theo các phần độc lập: (a) acquisition/provenance/license; (b) preprocessing + producer; (c) validation/dedup/split/version; (d) test và tài liệu. Thay đổi lớn vì repository khởi đầu chưa có code; không trộn module model/CI/release. Không tạo PR tự động trong phiên này.
