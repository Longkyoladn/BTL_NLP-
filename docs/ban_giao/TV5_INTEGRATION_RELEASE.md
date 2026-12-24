# Phiếu bàn giao công việc — TV5 (Maintainer, Integration & Release)

- **Phụ trách:** Long (`Longkyoladn`)
- **Phạm vi mã nguồn:** `schemas/`, `src/pipeline/`, `.github/`, `scripts/`, `tests/test_contracts.py`, `tests/test_pipeline.py`
- **Nhánh làm việc đề xuất:** `feat/tv5-v2-integration` (tạo mới từ `origin/main`)
- **Mục tiêu đợt v2:** Giữ toàn bộ hệ thống khớp hợp đồng và chạy tái lập 1 lệnh: merge `origin/tv3`, nối checkpoint thật của TV2 (`BiLSTM`) và TV3 (`BARTpho`) vào `src/pipeline`, bổ sung runner tổng hợp `M0 → M5` và chốt release `v2.0.0`.

---

## 1. Bối cảnh bàn giao
Toàn bộ nhánh TV1 (Corpus V2), TV2 (Oracle), TV3 (BARTpho basic) và TV4 (4 Probes + bảng 30 Gold Test) đã được merge vào `main` và dọn nhánh cũ; các file tàn dư V1 (`pilot`, `corpus-24`, `demo_verifier`) đã được dọn gọn và `src/pipeline` đã nối `--extractor bilstm --extractor-checkpoint`. Trọng tâm còn lại: hoàn thành 12 mẫu Gold Test, dựng runner tổng hợp M4/M0–M5, thêm `.github/CODEOWNERS` và gắn tag `v2.0.0`.

## 2. Hạng mục cần thực hiện

### Hạng mục 1 — Điều phối Merge & Quản trị Repo *(Đã hoàn thành cơ bản)*
- [x] Review và merge TV1, TV2, TV3, TV4 vào `main` và dọn sạch các nhánh cũ trên `origin`.
- [x] Dọn tàn dư V1 và cập nhật script `scripts/annotation/*` sang V2.
- [ ] Tạo `.github/CODEOWNERS`.

### Hạng mục 2 — Nâng cấp `src/pipeline` nối model thật & bổ sung test biên *(Đã hoàn thành)*
- [x] Mở rộng `src/pipeline/__main__.py` và `src/pipeline/runner.py`: hỗ trợ `--extractor bilstm --extractor-checkpoint <path/to/best.ckpt>` và `--generator bartpho --generator-config <config.json>`.
- [x] Bổ sung test biên trong `tests/test_contracts.py` và `tests/test_pipeline.py` (biên 250/400 từ, retry thất bại → exit code `2`, tính tất định `run_id`, `NO_EVIDENCE`, `textrank`, `bilstm`).

### Hạng mục 3 — Xây dựng Runner thực nghiệm M0 → M5 & Tích hợp cuối *(Đang triển khai)*
- [x] Chuẩn hóa `scripts/annotation/` (`build_corpus_v2.py`, `validate_annotations.py`, `export_model_datasets.py`) mặc định cho Corpus V2.
- [ ] Viết script điều phối chạy trọn luồng **M4** trên toàn bộ Gold Test sau khi có checkpoint TV2/TV3, bàn giao output cho TV4 tổng hợp bảng báo cáo.
- [ ] (Tùy chọn) Dựng nhánh đối chứng **M6 (Multi-Agent LLM + Verifier Tool)** chạy trên cùng 30 Gold Test.
- [ ] Tham gia gán nhãn **6 báo cáo chính (`GT_25`–`GT_30`) + 6 báo cáo review chéo (`GT_19`–`GT_24`)** trong tập Gold Test.
- [ ] Kiểm tra chạy lại sạch từ `README.md`, xác nhận CI xanh toàn bộ và gắn tag **`v2.0.0`**.

## 3. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [x] TV1/TV2/TV3/TV4 đã merge vào `main`; `src/pipeline` chạy được cả `BiLSTM` checkpoint lẫn `BARTpho` checkpoint.
- [x] Toàn bộ test suite CI xanh (bao gồm các test biên mới cho contract & pipeline).
- [ ] Có `.github/CODEOWNERS`, release checklist và tag `v2.0.0` trên `main` khi hoàn tất báo cáo.
