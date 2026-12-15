# Phiếu bàn giao công việc — TV4 (Numerical Verifier, Diagnostic Probes & Evaluation)

- **Phụ trách:** Hoàng (`Perfect-Kopiko`)
- **Phạm vi mã nguồn:** `src/verifier/`, `src/evaluation/`, `scripts/tv4/`, `docs/*GUIDE*`
- **Nhánh làm việc:** Rà soát nhánh mới `origin/exp/week2-eval-and-freeze` (commit `57f13ba`) để merge phần dùng chung, sau đó làm tiếp trên `feat/tv4-diagnostic-probes`
- **Mục tiêu đợt v2:** Làm "trọng tài chất lượng" của toàn bộ thí nghiệm: dùng Verifier lọc sạch tập Silver Train, điều phối & khóa SHA-256 tập **≥30 Gold Test**, triển khai **4 Diagnostic Probes (P1–P4)** xen kẽ TV2–TV3 và tổng hợp toàn bộ bảng kết quả M0–M5 + Blind Human Eval.

---

## 1. Bối cảnh bàn giao
Các nhánh v1 đã merge của TV4 (`verifier-core`, `30-cases`, `evaluation-harness`, `adjudicator`, `ablation`, `human-eval`, `demo` — 9 nhánh thừa) đã được dọn gọn trên `origin`. Nhánh mới nhất `origin/exp/week2-eval-and-freeze` (`57f13ba`) vẫn được giữ nguyên để bạn và TV5 kiểm tra trước khi tích hợp lên v2.

## 2. Hạng mục cần thực hiện

### Hạng mục 1 — Triển khai 4 bộ Diagnostic Probes xen kẽ TV2 ↔ TV3 *(Ngày 1–3)*
Tạo module `src/evaluation/probes.py` (kèm unit test tại `tests/test_probes.py`) hiện thực hóa đặc tả trong [KE_HOACH_THUC_NGHIEM_V2.md](../KE_HOACH_THUC_NGHIEM_V2.md#3-đặc-tả-4-bộ-test-chẩn-đoán-trung-gian-diagnostic-probes-giữa-tv2--tv3):
1. **Probe 1 (`evaluate_information_bottleneck`):** Tính `Gold Fact Recall@1024`, `Sentence Recall@1024` và `Section Coverage Rate` (đủ 4 mục hay không) trực tiếp trên `EvidenceBundleV1`.
2. **Probe 2 (`attribute_verification_errors`):** Với mỗi claim bị `verify_summary()` gắn lỗi, truy ngược vào `EvidenceBundleV1` để phân loại tự động:
   - `extraction_miss` (Loại A — lỗi BiLSTM chọn sót bằng chứng),
   - `generation_distortion` (Loại B — bằng chứng có đủ nhưng BARTpho chép/tính sai),
   - `context_unit_severance` (Loại C — có số nhưng bị cắt rời đơn vị/kỳ/scope).
3. **Probe 3 (`build_noisy_bundles` + đánh giá):** Sinh phiên bản `EvidenceBundleV1` có bơm 10% / 25% / 50% câu nhiễu (từ thuyết minh phụ/năm cũ) để TV3 chạy infer và đo đường cong tụt `Number Precision`.
4. **Probe 4 (`build_perturbed_bundles` + `evaluate_perturbation_faithfulness`):** Biến đổi có kiểm soát giá trị của 2 chỉ số chính trong `EvidenceBundleV1` trên ≥10 mẫu test và đo `Evidence Faithfulness Rate` (tỷ lệ mẫu BARTpho cập nhật đúng số mới thay vì học thuộc).

### Hạng mục 2 — Lọc tập Silver Train & Điều phối khóa 30 Gold Test *(Ngày 2–4)*
- Chạy `Numerical Verifier` làm bộ lọc cứng cho tập **200–300 Silver Train** (chỉ nhận mẫu 100% `VERIFIED`, đủ 4 mục, 250–400 từ); điều phối audit tay ngẫu nhiên 15–20% tập Silver và lập báo cáo tỷ lệ nhiễu.
- Phân bổ **30 báo cáo Gold Test** cho 5 thành viên (6 mẫu chính + 6 mẫu review chéo/người), chạy `adjudicator.py` xử lý bất đồng, tính Cohen's Kappa và khóa manifest SHA-256 (`reports/tv4/frozen_test_v2_manifest.json`).

### Hạng mục 3 — Đánh giá cuối M0 → M5 & Blind Human Evaluation *(Ngày 5–6)*
- Tổng hợp bảng kết quả đầy đủ cho **M0, M1, M2, M3a, M3b, M4, M5** (và **M6** nếu nhóm chạy nhánh đối chứng Multi-Agent LLM).
- Tổ chức **Blind Human Evaluation** trên tập Gold Test (ẩn tên hệ thống `System_A/B/C`) cho 3 cấu hình tiêu biểu (`M1/M2` vs `M3b` vs `M4`) bằng `human_eval_agg.py` theo [BLIND_HUMAN_EVAL_GUIDE.md](../BLIND_HUMAN_EVAL_GUIDE.md).
- Xuất báo cáo Markdown + JSON cuối cùng vào `reports/tv4/` (không kèm văn bản nhạy cảm chưa phép).

## 3. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [ ] `src/evaluation/probes.py` + `tests/test_probes.py` pass CI xanh (Ruff, Mypy, Pytest).
- [ ] Báo cáo độ sạch tập Silver Train (tỷ lệ pass lọc Verifier + kết quả audit tay 15–20%).
- [ ] Manifest SHA-256 khóa cứng ≥30 mẫu Gold Test + chỉ số Cohen's Kappa.
- [ ] Đầy đủ Bảng 1 (M0–M5), Bảng 2 (Error Attribution A/B/C), biểu đồ Noise Robustness, chỉ số Perturbation Faithfulness và kết quả Blind Human Eval.

## 4. Điểm lưu ý kỹ thuật
- Khi mở PR mới, lưu ý kiểm tra không commit `__pycache__/*.pyc` (CI hiện sẽ fail tự động nếu có `.pyc`).
- Nhánh `origin/exp/week2-eval-and-freeze` đang chạy trên cấu trúc `corpus-24`; đề xuất tách phần script đánh giá tái sử dụng được để nâng cấp lên `corpus-v2` (≥30 test) thay vì giữ số liệu cũ của 4 mẫu test.
