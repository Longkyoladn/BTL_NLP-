# Phiếu bàn giao công việc — TV5 (Maintainer, Integration & Release)

- **Phụ trách:** Long (`Longkyoladn`)
- **Phạm vi mã nguồn:** `schemas/`, `src/pipeline/`, `.github/`, `scripts/`, `tests/test_contracts.py`, `tests/test_pipeline.py`
- **Nhánh làm việc đề xuất:** `feat/tv5-v2-integration` (tạo mới từ `origin/main`)
- **Mục tiêu đợt v2:** Giữ toàn bộ hệ thống khớp hợp đồng và chạy tái lập 1 lệnh: merge `origin/tv3`, nối checkpoint thật của TV2 (`BiLSTM`) và TV3 (`BARTpho`) vào `src/pipeline`, bổ sung runner tổng hợp `M0 → M5` và chốt release `v2.0.0`.

---

## 1. Bối cảnh bàn giao
Nền tảng v1 (`schemas/contracts.py`, `src/pipeline/`, CI/CD, 239 tests) đã chạy ổn định. Các nhánh thừa đã merge của TV4 đã được dọn trên `origin`. Hiện còn 2 nhánh remote có code mới cần điều phối xử lý: `origin/tv3` (TV3 cơ bản) và `origin/exp/week2-eval-and-freeze` (TV4).

## 2. Hạng mục cần thực hiện

### Hạng mục 1 — Điều phối Merge & Quản trị Repo *(Ngày 1)*
- Review và merge `origin/tv3` vào `main` (đảm bảo CI xanh cả 259 tests, không tải trọng số BARTpho thật trong CI).
- Trao đổi với TV4 về nhánh `origin/exp/week2-eval-and-freeze` (`57f13ba`): chỉ merge phần khung runner tái sử dụng được cho v2, tránh đưa số liệu tạm của 4 mẫu test vào báo cáo chính thức.
- Dọn các nhánh local/remote đã merge còn lại (`feat/tv5-long`, `feat/long-annotation-pipeline-24`, `demo/tv2-stage1`, `feat/extractor-tv2` sau khi xác nhận không còn commit chưa merge).
- Tạo `.github/CODEOWNERS` và commit bản cập nhật `.gitignore` đang pending.

### Hạng mục 2 — Nâng cấp `src/pipeline` nối model thật & bổ sung test biên *(Ngày 2–4)*
- Mở rộng `src/pipeline/__main__.py` và `src/pipeline/runner.py`:
  - Hỗ trợ thêm `--extractor bilstm --extractor-checkpoint <path/to/best.ckpt>` (nối trực tiếp vào `src/models/extractor/infer.py` của TV2).
  - Hỗ trợ `--generator bartpho --generator-config <config.json>` (kế thừa từ `origin/tv3`) để chạy **M4 (BiLSTM + BARTpho + Verifier + 1-Retry)** end-to-end bằng một lệnh.
- Bổ sung các case biên còn thiếu trong `tests/test_contracts.py` và `tests/test_pipeline.py` theo §7.3:
  - Biên độ dài `SummaryDraftV1Contract`: pass ở `250`/`400` từ, reject ở `249`/`401` từ và khi thiếu 1 trong 4 mục.
  - Nhánh retry thất bại cả 2 lần → `overall_status == "REJECTED"` và CLI `--strict-verified` trả exit code `2`.
  - Tính tất định của `run_id` và nhánh extractor trả `NO_EVIDENCE` / `--extractor textrank`.

### Hạng mục 3 — Xây dựng Runner thực nghiệm M0 → M5 & Tích hợp cuối *(Ngày 5–7)*
- Cập nhật `scripts/annotation/` (từ `corpus-24` sang tổng quát hóa theo `--manifest`) để hỗ trợ chạy pipeline Silver Train + Export cho corpus v2 (200–300 train / 30 val / ≥30 test).
- Viết script điều phối chạy trọn luồng **M4** (và xuất artifact có `run_id`, `commit`, `data_version`, `model_version`) trên toàn bộ Gold Test, bàn giao output cho TV4 tổng hợp bảng báo cáo.
- (Tùy chọn nếu kịp tiến độ Ngày 6) Dựng nhánh đối chứng **M6 (Multi-Agent LLM + Verifier Tool)** chạy trên cùng 30 Gold Test để so sánh định lượng với M4.
- Tham gia gán nhãn **6 báo cáo chính + 6 báo cáo review chéo** trong tập Gold Test.
- Kiểm tra chạy lại sạch từ `README.md`, xác nhận CI xanh toàn bộ và gắn tag **`v2.0.0`**.

## 3. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [ ] `origin/tv3` đã merge vào `main`; `src/pipeline` chạy được cả `BiLSTM` checkpoint lẫn `BARTpho` checkpoint.
- [ ] Toàn bộ test suite CI xanh (bao gồm các test biên mới cho contract & pipeline).
- [ ] Có `.github/CODEOWNERS`, release checklist và tag `v2.0.0` trên `main` khi hoàn tất báo cáo.
