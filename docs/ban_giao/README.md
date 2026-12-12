# Hồ sơ bàn giao công việc nội bộ (Đợt nâng cấp v2)

> **Cập nhật:** 13/12/2026  
> **Tài liệu nền:** [Kế hoạch dự án & phân công v2](../PHAN_CONG_CONG_VIEC.md) · [Kế hoạch thực nghiệm M0–M5 & 4 Probes](../KE_HOACH_THUC_NGHIEM_V2.md)

Thư mục này chứa phiếu bàn giao công việc cho từng thành viên theo đúng ranh giới module của repo. **Nguyên tắc chung:** kế thừa toàn bộ nền tảng code v1 đang chạy xanh (239 tests trên `main`), không viết lại từ đầu; tập trung nâng cấp dữ liệu lên **200–300 Verified Silver Train + ≥30 Gold Test**, chạy đủ ma trận **M0 → M5** và **4 Diagnostic Probes** xen kẽ giữa `BiLSTM` và `BARTpho`.

---

## 1. Danh sách phiếu bàn giao theo thành viên

| Thành viên | Vai trò | Phiếu bàn giao | Nhánh làm việc đề xuất | Trạng thái đầu vào |
|---|---|---|---|---|
| **TV1 — Sơn** | Data & Preprocess | [TV1_DATA_SCALE.md](TV1_DATA_SCALE.md) | `feat/tv1-corpus-v2-scale` | Chạy mở rộng ngay từ nguồn `ViFinQA/TiniX` |
| **TV2 — Bảo** | BiLSTM-Attention Extractor | [TV2_EXTRACTOR_V2.md](TV2_EXTRACTOR_V2.md) | `feat/tv2-oracle-structural` | Làm ngay Oracle + Structural Features trên fixture, sau đó nhận corpus v2 từ TV1 |
| **TV3 — Nam** | BARTpho Generator | [TV3_GENERATOR_V2.md](TV3_GENERATOR_V2.md) | `feat/tv3-finetune-loop` *(sau khi merge `origin/tv3`)* | Phối hợp TV5 merge `origin/tv3`, viết ngay training loop Colab |
| **TV4 — Hoàng** | Verifier, Probes & Evaluation | [TV4_VERIFIER_PROBES.md](TV4_VERIFIER_PROBES.md) | `feat/tv4-diagnostic-probes` *(cân nhắc gộp từ `exp/week2-eval-and-freeze`)* | Xây ngay 4 Probes trên fixture + sẵn sàng lọc Silver & freeze 30 Gold Test |
| **TV5 — Long** | Maintainer, Integration & Release | [TV5_INTEGRATION_RELEASE.md](TV5_INTEGRATION_RELEASE.md) | `feat/tv5-v2-integration` | Merge `origin/tv3` & rà `exp/week2-eval-and-freeze`, nối checkpoint BiLSTM + runner M0–M5 |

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
