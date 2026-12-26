# Hồ sơ bàn giao công việc nội bộ (Đợt nâng cấp v2)

> **Cập nhật:** 27/12/2026  
> **Tài liệu nền:** [Kế hoạch dự án & phân công v2](../PHAN_CONG_CONG_VIEC.md) · [Kế hoạch thực nghiệm M0–M5 & 4 Probes](../KE_HOACH_THUC_NGHIEM_V2.md) · [Phân công 30 Gold Test](../GOLD_TEST_ASSIGNMENT.md)

Thư mục này chứa phiếu bàn giao công việc cho từng thành viên theo đúng ranh giới module của repo. Dữ liệu Train/Val mở rộng (`205/32`, TV1), Extractor `M3b` + N06–N08 (TV2), **30/30 Gold Test đóng băng SHA-256** và batch runner `M0–M5/M4` (TV5) đều đã hoàn tất trên `main`; nút thắt duy nhất còn lại là **TV3 hoàn thiện `train.py` & fine-tune checkpoint BARTpho (`M0–M5`)** để chạy tổng hợp kết quả cuối kỳ.

---

## 1. Danh sách phiếu bàn giao theo thành viên

| Thành viên | Vai trò | Phiếu bàn giao | Nhánh làm việc đề xuất | Trạng thái hiện tại |
|---|---|---|---|---|
| **TV1 — Sơn** | Data & Preprocess | [TV1_DATA_SCALE.md](TV1_DATA_SCALE.md) | *(đã merge `main`)* | Đã chốt gói mở rộng chính thức `205 Train / 32 Val` (100% VERIFIED), compact renderer TV3 & báo cáo kiểm định |
| **TV2 — Bảo** | BiLSTM-Attention Extractor | [TV2_EXTRACTOR_V2.md](TV2_EXTRACTOR_V2.md) | `feat/tv2-n06-n07-optimization` *(đã merge `main`)* | Đã train xong `M3b (E4)`, xuất bundles 3 split, hoàn tất N06–N08 & bản thảo RQ1; N09 chờ checkpoint TV3 |
| **TV3 — Nam** | BARTpho Generator | [TV3_GENERATOR_V2.md](TV3_GENERATOR_V2.md) | `feat/tv3-finetune-loop` | Đã merge BARTpho cơ bản; **đang cần hoàn thiện `train.py` Colab & chạy fine-tune M0–M5** |
| **TV4 — Hoàng** | Verifier, Probes & Evaluation | [TV4_VERIFIER_PROBES.md](TV4_VERIFIER_PROBES.md) | `feat/tv4-gold-freeze-eval` | Đã merge 4 Probes (P1–P4) & bản vá Probe 1; chờ checkpoint TV3 để xuất bảng tổng hợp M0–M5 & Blind Eval |
| **TV5 — Long** | Maintainer, Integration & Release | [TV5_INTEGRATION_RELEASE.md](TV5_INTEGRATION_RELEASE.md) | *(đã đồng bộ `main`)* | Đã chốt **30/30 Gold Test & đóng băng SHA-256**, merge TV2 N06–N08, tạo `.github/CODEOWNERS` & batch runner `scripts/tv5/run_experiment_matrix.py`; chờ checkpoint TV3 để chạy M4 & gắn tag `v2.0.0` |

---

## 2. Luồng bàn giao liên nhóm (Handoff Dependencies)

```text
Ngày 1–2:
  [TV1] Xuất manifest 260–380 báo cáo (0% leakage) + Fact Sheet ──> [TV4 + Cả nhóm] Tạo Silver Train & gán 30 Gold Test
  [TV5] Merge origin/tv3 vào main ────────────────────────────────> [TV3] Bắt đầu nhánh training loop BARTpho
  [TV2] Thêm Oracle Labeling + Structural Features (test cục bộ)
  [TV4] Viết 4 Diagnostic Probes (P1–P4) & unit test

Ngày 3–4:
  [TV4] Khóa dataset v2 (200–300 Silver Train + 30 Val + 30 Gold Test) ──> [TV2] Train BiLSTM (M3a, M3b) & xuất bundles M1/M2/M3
                                                                       ──> [TV3] Chuẩn bị dữ liệu M0 & M5 (Oracle)

Ngày 5–6:
  [TV2] Bàn giao checkpoint BiLSTM + bundles M1/M2/M3 ──> [TV3] Fine-tune 5 bản BARTpho (M0, M1, M2, M3, M5) trên Colab Pro
  [TV3] Bàn giao 5 checkpoint + outputs trên Gold Test ──> [TV5] Chạy M4 (Verifier + Retry) qua src/pipeline
                                                       ──> [TV4] Chạy bảng M0–M5, 4 Probes (A/B/C, Noise, Perturbation) & Blind Eval

Ngày 7:
  [Cả nhóm] Hoàn thiện phân tích lỗi vào báo cáo ──> [TV5] Kiểm tra CI xanh & gắn tag v2.0.0
```

---

## 3. Phân bổ gán nhãn 30 mẫu Gold Test (5 thành viên)
Để đảm bảo tập Test **100% Gold** không bị nghẽn vào một người, sau khi TV1 xuất manifest v2, TV4 chia đều **30 báo cáo Gold Test** (ưu tiên 10–15 doanh nghiệp khác hoàn toàn tập Train):
- Mỗi thành viên (TV1, TV2, TV3, TV4, TV5): **gán nhãn chính 6 báo cáo** + **kiểm tra chéo độc lập 6 báo cáo** theo [ANNOTATION_GUIDELINE.md](../ANNOTATION_GUIDELINE.md).
- Mọi bất đồng số liệu chuyển TV4 phân xử dựa trên BCTC gốc trước khi khóa SHA-256.
