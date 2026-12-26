# Phiếu bàn giao công việc — TV5 (Maintainer, Integration & Release)

- **Phụ trách:** Long (`Longkyoladn`)
- **Phạm vi mã nguồn:** `schemas/`, `src/pipeline/`, `.github/`, `scripts/`, `tests/test_contracts.py`, `tests/test_pipeline.py`
- **Nhánh làm việc đề xuất:** `feat/tv5-v2-integration` (tạo mới từ `origin/main`)
- **Mục tiêu đợt v2:** Giữ toàn bộ hệ thống khớp hợp đồng và chạy tái lập 1 lệnh: merge `origin/tv3`, nối checkpoint thật của TV2 (`BiLSTM`) và TV3 (`BARTpho`) vào `src/pipeline`, bổ sung runner tổng hợp `M0 → M5` và chốt release `v2.0.0`.

---

## 1. Bối cảnh bàn giao
Toàn bộ nhánh TV1 (Corpus V2 mở rộng 205 Train / 32 Val + compact renderer), TV2 (M3b Structural + N06–N08 optimization), TV3 (BARTpho basic) và TV4 (4 Probes + bảng 30 Gold Test) đã được merge vào `main`; các file tàn dư V1 đã dọn sạch, **30/30 Gold Test V2 đã hoàn tất (`VERIFIED`) & đóng băng SHA-256** tại `reports/tv4/frozen_test_v2_manifest.json`, `.github/CODEOWNERS` và batch runner M0–M5/M4 (`scripts/tv5/run_experiment_matrix.py`) đã sẵn sàng. Việc còn lại chỉ chờ checkpoint fine-tuned BARTpho của TV3 để chạy thật `M4` / `M0–M5` và gắn tag `v2.0.0`.

## 2. Hạng mục cần thực hiện

### Hạng mục 1 — Điều phối Merge & Quản trị Repo *(Đã hoàn thành)*
- [x] Review và merge TV1, TV2 (kể cả đợt N06–N08), TV3, TV4 vào `main` và dọn các nhánh cũ đã merge trên `origin`.
- [x] Dọn tàn dư V1 và cập nhật script `scripts/annotation/*` sang V2.
- [x] Tạo `.github/CODEOWNERS`.

### Hạng mục 2 — Nâng cấp `src/pipeline` nối model thật & bổ sung test biên *(Đã hoàn thành)*
- [x] Mở rộng `src/pipeline/__main__.py` và `src/pipeline/runner.py`: hỗ trợ `--extractor bilstm --extractor-checkpoint <path/to/best.ckpt>`, `--extractor-tokenizer`, `--section-bonus`, `--fact-policy`, `--generator bartpho --generator-config <config.json>`, và tái sử dụng bundle/draft M3b cho M4.
- [x] Bổ sung test biên trong `tests/test_contracts.py` và `tests/test_pipeline.py` (biên 250/400 từ, retry thất bại → exit code `2`, tính tất định `run_id`, `NO_EVIDENCE`, `textrank`, `bilstm`, M3b/M4 parity).

### Hạng mục 3 — Xây dựng Runner thực nghiệm M0 → M5 & Tích hợp cuối *(Chờ checkpoint TV3)*
- [x] Chuẩn hóa `scripts/annotation/` (`build_corpus_v2.py`, `validate_annotations.py`, `export_model_datasets.py`) mặc định cho Corpus V2.
- [x] Hoàn thiện toàn bộ **30/30 mẫu Gold Test V2 (`VERIFIED`)** và đóng băng SHA-256 tại `reports/tv4/frozen_test_v2_manifest.json`.
- [x] Viết script batch điều phối `scripts/tv5/run_experiment_matrix.py` (+ `tests/test_tv5_experiment_runner.py`) chạy trọn luồng **M0–M5 / M4** (hỗ trợ cả chạy live lẫn replay bundle/draft M3b, kiểm tra SHA-256 frozen manifest và xuất `ablation_metrics.json` thẳng sang `scripts/tv4/run_tv4_experiments.py`).
- [ ] Chạy thực nghiệm thật **M4** (và tổng hợp **M0–M5**) trên 30 Gold Test ngay khi TV3 bàn giao checkpoint BARTpho fine-tuned; bàn giao output cho TV4 chốt bảng báo cáo cuối.
- [ ] (Tùy chọn) Dựng nhánh đối chứng **M6 (Multi-Agent LLM + Verifier Tool)** chạy trên cùng 30 Gold Test.
- [ ] Kiểm tra chạy lại sạch từ `README.md`, xác nhận CI xanh toàn bộ và gắn tag **`v2.0.0`**.

## 3. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [x] TV1/TV2/TV3/TV4 đã merge vào `main`; `src/pipeline` chạy được cả `BiLSTM` checkpoint lẫn `BARTpho` checkpoint và tái sử dụng bundle M3b cho M4.
- [x] Toàn bộ test suite CI xanh (bao gồm test biên contract/pipeline và batch runner TV5).
- [x] Đã có `.github/CODEOWNERS`, 30 Gold Test đóng băng SHA-256 và script batch `scripts/tv5/run_experiment_matrix.py`.
- [ ] Chạy xong bảng thực nghiệm thật M0–M5/M4 khi có checkpoint TV3 và gắn tag `v2.0.0` trên `main`.
