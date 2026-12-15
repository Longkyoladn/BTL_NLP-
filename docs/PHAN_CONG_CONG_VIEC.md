# Kế hoạch dự án & Phân công công việc (v2): Tóm tắt báo cáo tài chính tiếng Việt

> **Tài liệu điều phối nội bộ nhóm** — Phiên bản v2 (cập nhật 13/12/2026)  
> **Trạng thái nền tảng:** Hạ tầng mã nguồn v1 đã hoàn thiện cho TV1, TV2, TV4, TV5 (239 unit/contract/integration tests trên `main`; phần cơ bản TV3 đang ở `origin/tv3`). Phiên bản v2 **giữ nguyên toàn bộ kiến trúc và contract v1**, không viết lại từ đầu; trọng tâm nâng cấp là **mở rộng dữ liệu**, **chứng minh học thuật mô hình 2 giai đoạn `BiLSTM-Attention → BARTpho`** và **bổ sung tầng kiểm thử chẩn đoán trung gian giữa hai mô hình**.

---

## 1. Bối cảnh cập nhật v2 & Mục tiêu học thuật

### 1.1 Lý do điều chỉnh so với kế hoạch v1
Kế hoạch v1 chốt 24 báo cáo (16 train / 4 validation / 4 test) chỉ đủ cho mức chạy thử kỹ thuật (proof-of-concept), nhưng bộc lộ hai hạn chế lớn khi đánh giá như một bài tập lớn môn NLP:
1. **Quy mô dữ liệu quá nhỏ:** 16 mẫu train không đủ để huấn luyện `BiLSTM-Attention` từ đầu và fine-tune `BARTpho` mà không overfit; 4 mẫu test không có ý nghĩa thống kê.
2. **Thiếu bằng chứng nhân quả giữa hai tầng mô hình:** Chỉ chấm điểm ở đầu ra cuối không trả lời được khi bản tóm tắt sai số liệu thì lỗi đến từ bộ trích xuất (`BiLSTM`), bộ sinh (`BARTpho`) hay đứt gãy ngữ cảnh giữa hai tầng.

### 1.2 Câu hỏi nghiên cứu (Research Questions)
Đồ án v2 tập trung trả lời 3 câu hỏi nghiên cứu cốt lõi:
- **RQ1 (Hiệu quả nén ngữ cảnh):** Trên BCTC tiếng Việt dài 60–125 trang (vượt xa giới hạn 1.024 token của `BARTpho`), việc bổ sung `BiLSTM-Attention` (có đặc trưng cấu trúc tài chính) phía trước có cải thiện đồng thời `ROUGE/BERTScore` và `Number Precision` so với cắt ngắn (`Truncate-only`), `Lead-k` và `TextRank` không?
- **RQ2 (Phân rã lỗi liên tầng):** Khi sai sót xảy ra trong pipeline 2 giai đoạn, tỷ trọng lỗi thuộc về từng nhóm là bao nhiêu — **Loại A (Extraction Miss)**, **Loại B (Generation Distortion)** hay **Loại C (Context/Unit Severance)** — và cơ chế **Numerical Verifier + 1-Retry** khắc phục được bao nhiêu % lỗi?
- **RQ3 (Đối chứng hệ thống gọn nhẹ vs Multi-Agent LLM — tùy chọn mở rộng):** So với kiến trúc Multi-Agent LLM lớn chạy trên cùng tập Gold Test, pipeline 2 tầng gọn nhẹ chạy cục bộ (`BiLSTM + BARTpho + Verifier`) đánh đổi thế nào giữa độ chính xác số liệu, độ trễ và tài nguyên?

---

## 2. Kiến trúc hệ thống (Modular Monolith + Diagnostic Gate)

Giữ nguyên kiến trúc **modular monolith bằng Python** và hợp đồng V1 tại `schemas/contracts.py`. Bổ sung **tầng chẩn đoán trung gian (`Diagnostic Probes`)** kẹp giữa TV2 và TV3 để đo sai sót liên tầng.

```text
PDF / OCR Text + HTML Tables (ViFinQA / TiniX)
    |
    v
[TV1] Tiền xử lý + Bóc bảng Decimal + Provenance
    |  --> DocumentRecordV1
    v
[TV2] Extractor (Truncate / Lead-k / TextRank / BiLSTM-Attention + Structural Features)
    |  --> EvidenceBundleV1 (ngân sách cố định <= 1.024 token BARTpho)
    |
    +---> [TV4] Intermediate Diagnostic Probes (P1: Fact Recall, P2: Error Attribution,
    |           P3: Noise Robustness, P4: Perturbation Check)
    v
[TV3] BARTpho Generator (fine-tuned, 4 mục cố định, 250–400 từ)
    |  --> SummaryDraftV1
    v
[TV4] Numerical Verifier (Decimal) + Evaluation Harness
    |  --> VerifiedSummaryV1 / REJECTED (tối đa 1 lần retry có feedback)
    v
[TV5] Pipeline Integration, Ablation Runner M0–M5, CI & Release
```

### Ràng buộc đầu ra bắt buộc (không đổi so với v1)
- Độ dài bản tóm tắt: **250–400 từ**, đủ và đúng thứ tự **4 mục**:
  1. `business_results` (Kết quả kinh doanh)
  2. `financial_position_and_cash_flow` (Tình hình tài chính & Dòng tiền)
  3. `main_drivers` (Nguyên nhân biến động chính — nếu nguồn không nêu, ghi rõ `chưa có giải trình trong tài liệu nguồn`)
  4. `risks_and_watch_items` (Điểm lưu ý / Rủi ro có bằng chứng)
- Mọi giá trị số tài chính lưu bằng `Decimal`/chuỗi chuẩn hóa, **tuyệt đối không dùng `float`**.
- **Không** tự động sửa số sai bằng suy đoán; không đưa ra tư vấn đầu tư.

---

## 3. Chiến lược dữ liệu v2 (Verified Silver Train + 100% Gold Test)

Tận dụng nguồn `ViFinQA` / `TiniX` (1.973 báo cáo từ 100 công ty, CC BY-NC 4.0 đã khảo sát tại `docs/tv1/DATA_SOURCES.md`) để nâng quy mô từ 24 lên **260–380 báo cáo doanh nghiệp phi tài chính**, chia tuyệt đối theo `company_id` (0% rò rỉ giữa các split):

| Split | Quy mô mục tiêu | Quy trình tạo nhãn | Vai trò |
|---|---:|---|---|
| **Train** | **200 – 300 báo cáo** | **Verified Silver Data** (xem bên dưới) + nhóm audit thủ công ngẫu nhiên 15–20% mẫu để báo cáo độ sạch | Huấn luyện `BiLSTM-Attention` (TV2) và fine-tune `BARTpho` (TV3) |
| **Validation** | **~30 báo cáo** | Người review tối thiểu 1 vòng (ưu tiên double-blind nếu kịp tiến độ) | Chọn hyperparameter, chọn checkpoint tốt nhất |
| **Test (đóng băng)** | **30 – 50 báo cáo** *(tối thiểu 30)* | **100% Gold do con người gán nhãn & kiểm chéo độc lập**, TV4 phân xử và khóa SHA-256 | Đánh giá cuối cùng M0–M5, Diagnostic Probes và Blind Human Eval |

### Quy trình tạo nhãn nhanh và minh bạch cho tập Train (Silver)
1. **Nhãn Abstractive (`gold_summary` + `facts`):**
   - TV1 xuất **Structured Fact Sheet** (`Decimal`) từ bảng BCTC kèm các đoạn thuyết minh trọng yếu.
   - Sinh bản nháp tóm tắt 4 mục chỉ dựa trên Fact Sheet + thuyết minh.
   - **Lọc cứng (Rejection Sampling):** Chỉ đưa vào tập Train các mẫu đi qua **TV4 Numerical Verifier** đạt **100% `VERIFIED`**, đủ 4 mục và đúng khung 250–400 từ. Không dùng dữ liệu bị `REJECTED` để huấn luyện.
2. **Nhãn Extractive (`gold_extractive_ids`) cho TV2:**
   - Dùng thuật toán **Greedy Oracle Extractive Labeling** (chuẩn *SummaRuNNer / PreSumm*): chọn tập câu tối thiểu từ báo cáo gốc tối đa hóa `ROUGE + Fact Coverage` đối chiếu với bản tóm tắt của mẫu đó.
3. **Chống thiên lệch đánh giá:** Tập Validation và Test **tuyệt đối tách công ty** với tập Train và **tuyệt đối không dùng bản sinh tự động chưa qua người kiểm định làm nhãn Test**.

---

## 4. Ma trận thực nghiệm M0 → M5 & Bộ test chẩn đoán trung gian

Chi tiết kỹ thuật, siêu tham số và công thức chấm điểm nằm tại [docs/KE_HOACH_THUC_NGHIEM_V2.md](KE_HOACH_THUC_NGHIEM_V2.md). Tóm tắt 6 cấu hình đối chứng bắt buộc (giữ cố định cùng tập train/val/test, ngân sách đầu vào **1.024 token** và cùng cấu hình decoding của `BARTpho`):

| Cấu hình | Extractor | Generator | Verifier & Retry | Ý nghĩa đối chứng |
|---|---|---|---|---|
| **M0** | Truncate-only (1.024 token đầu) | BARTpho fine-tuned | Không | Chứng minh giới hạn độ dài khi không lọc bằng chứng |
| **M1** | Lead-k | BARTpho fine-tuned | Không | Baseline heuristic theo vị trí |
| **M2** | TF-IDF / TextRank | BARTpho fine-tuned | Không | Baseline extractive không giám sát |
| **M3** | **BiLSTM-Attention (+ Structural Features)** | BARTpho fine-tuned | Không | Mô hình đề xuất chính (so trực tiếp với M0–M2) |
| **M4** | **BiLSTM-Attention (+ Structural Features)** | BARTpho fine-tuned | **Có (max 1 retry)** | Hệ thống đầy đủ (chứng minh hiệu quả cổng kiểm chứng) |
| **M5** | Oracle / Gold Evidence | BARTpho fine-tuned | Không | **Trần trên (Upper Bound)** đo giới hạn tối đa của BARTpho |
| *(M6 - mở rộng)* | *Multi-Agent LLM + Python Tool* | *LLM lớn* | *Agent Auditor* | *Đối chứng tham khảo trên cùng 30 Gold Test (chất lượng vs chi phí/offline)* |

### 4 bộ test chẩn đoán xen kẽ giữa TV2 (`BiLSTM`) và TV3 (`BARTpho`)
1. **Probe 1 — Information Bottleneck (`Fact Recall@1024` & `Section Balance`):** Đo tỷ lệ chỉ tiêu tài chính quan trọng còn giữ được sau bộ lọc BiLSTM và mức độ cân bằng giữa 4 nhóm thông tin.
2. **Probe 2 — Error Attribution Matrix (Loại A / B / C):** Truy ngược từng claim lỗi từ TV4 Verifier vào `EvidenceBundleV1` để phân định rõ lỗi do BiLSTM chọn sót (**A**), BARTpho bịa/biến dạng số (**B**), hay BiLSTM cắt rời số khỏi đơn vị/kỳ (**C**).
3. **Probe 3 — Noise Injection Robustness:** Bơm thêm 10% / 25% / 50% câu nhiễu vào `EvidenceBundle` để đo độ tụt `Number Precision` của BARTpho.
4. **Probe 4 — Counterfactual / Perturbation Check:** Thay đổi có chủ đích 1 chỉ số trong `EvidenceBundle` (ví dụ doanh thu `1.000` → `2.500`) để kiểm tra BARTpho có thực sự đọc từ bằng chứng hay học thuộc lòng.

---

## 5. Phân công 5 thành viên & Tài liệu bàn giao chi tiết

Mỗi thành viên tiếp tục giữ **tỷ trọng 20%** và ranh giới sở hữu mã nguồn như v1. Tài liệu bàn giao ngắn gọn cho từng vị trí nằm trong thư mục [docs/ban_giao/](ban_giao/README.md):

| Vai trò | Phụ trách | Thư mục sở hữu | Nhiệm vụ trọng tâm trong đợt nâng cấp v2 | Tài liệu bàn giao |
|---|---|---|---|---|
| **TV1** | Sơn (`NguyenSyTruongSon`) | `src/data/`, `src/preprocess/`, `configs/data/` | Mở rộng corpus từ `ViFinQA/TiniX` lên 260–380 báo cáo phi tài chính sạch, 0% leakage; xuất Structured Fact Sheet phục vụ tạo Silver Train và gói gán nhãn Gold Test. | [TV1_DATA_SCALE.md](ban_giao/TV1_DATA_SCALE.md) |
| **TV2** | Bảo (`Bao Nguyen Xuan`) | `src/models/extractor/`, `configs/extractor/` | Cài đặt Greedy Oracle Extractive Labeling; bổ sung đặc trưng cấu trúc tài chính cho `BiLSTM-Attention`; train & xuất `EvidenceBundleV1` cho M1/M2/M3 (cả train/val/test) phục vụ TV3 & Probes. | [TV2_EXTRACTOR_V2.md](ban_giao/TV2_EXTRACTOR_V2.md) |
| **TV3** | Nam (`Nam1115`) | `src/models/generator/`, `configs/generator/` | Merge nhánh `origin/tv3` vào `main`; hoàn thiện training loop fine-tune `BARTpho` (mixed precision, gradient accumulation, resume Colab); chạy fine-tune và inference cho M0, M1, M2, M3, M5. | [TV3_GENERATOR_V2.md](ban_giao/TV3_GENERATOR_V2.md) |
| **TV4** | Hoàng (`Perfect-Kopiko`) | `src/verifier/`, `src/evaluation/`, `docs/*GUIDE*` | Dùng Verifier lọc tập Silver Train & báo cáo audit nhiễu; điều phối kiểm chéo & đóng băng 30–50 Gold Test; triển khai 4 Diagnostic Probes (P1–P4), bảng Error Attribution và Blind Human Eval. | [TV4_VERIFIER_PROBES.md](ban_giao/TV4_VERIFIER_PROBES.md) |
| **TV5** | Long (`Longkyoladn`) | `schemas/`, `src/pipeline/`, `.github/`, `scripts/` | Review & merge `origin/tv3`; nối checkpoint `BiLSTM` + `BARTpho` vào `src/pipeline`; dựng script chạy tự động M0–M5; duy trì CI xanh, `CODEOWNERS` và đóng gói release cuối. | [TV5_INTEGRATION_RELEASE.md](ban_giao/TV5_INTEGRATION_RELEASE.md) |

> **Phân bổ gán nhãn Gold Test (cả 5 thành viên cùng tham gia):** Để đạt tối thiểu **30 mẫu Gold Test**, mỗi thành viên (TV1–TV5) đảm nhận gán nhãn ban đầu **6 báo cáo** và kiểm tra chéo **6 báo cáo** của thành viên khác theo [ANNOTATION_GUIDELINE.md](ANNOTATION_GUIDELINE.md); TV4 tổng hợp bất đồng và khóa SHA-256 trước khi đánh giá.

---

## 6. Lộ trình thực hiện v2 (7 ngày tập trung)

Ước lượng compute thực tế cho trọn bộ `M0 → M5`: **4–6 giờ trên Colab Pro (L4/A100)** hoặc **8–12 giờ trên Colab T4**.

| Giai đoạn | Mục tiêu chính | Đầu ra bàn giao (Gate) |
|---|---|---|
| **Ngày 1 – 2: Chốt Data v2 & Mở khóa TV3** | TV1 xuất 260–380 `DocumentRecordV1` sạch + split theo công ty; TV5 merge `origin/tv3`; TV3 hoàn thiện training loop `BARTpho` (smoke train pass); TV2 thêm Oracle labeling + structural features; cả nhóm bắt đầu gán Gold Test. | Manifest corpus v2 (0% leakage); `origin/tv3` vào `main`; smoke train TV3 chạy được trên Colab. |
| **Ngày 3 – 4: Hoàn tất Silver Train, Gold Test & Probes** | Sinh và lọc 200–300 mẫu Silver Train qua TV4 Verifier (audit 15–20%); hoàn tất & freeze 30 Gold Test + 30 Validation; TV4 hoàn thiện code 4 Diagnostic Probes; TV2 train xong `BiLSTM-Attention` và xuất bundle M1/M2/M3. | Bộ dataset train/val/test v2 đóng băng; checkpoint `BiLSTM` tốt nhất trên validation; 4 Probes pass unit test. |
| **Ngày 5 – 6: Chạy thực nghiệm M0 → M5** | TV3 fine-tune `BARTpho` cho 5 cấu hình (`M0, M1, M2, M3, M5`) trên Colab Pro; TV5 chạy pipeline `M4` (Verifier + Retry); TV4 chạy toàn bộ bảng metric tự động, 4 Diagnostic Probes (A/B/C, Noise, Perturbation) và Blind Human Eval. | Đầy đủ bảng số liệu M0–M5, biểu đồ Error Attribution và báo cáo Blind Human Eval. |
| **Ngày 7: Tổng hợp báo cáo, Freeze & Release** | Đóng băng mã nguồn, chạy kiểm thử tái lập từ `README.md`, viết phân tích lỗi và giới hạn hệ thống vào báo cáo cuối kỳ; TV5 gắn release tag `v2.0.0`. | CI xanh toàn bộ, release tag `v2.0.0`, báo cáo học thuật & bản demo chạy ổn định. |

---

## 7. Luật Git, Review & Tiêu chí nghiệm thu

### Quy tắc phối hợp bắt buộc
1. **Không push trực tiếp vào `main`**; nhánh đặt tên theo mẫu `feat/<module>-<mo-ta>`, `fix/...`, `exp/...`, `docs/...` và xóa nhánh ngay sau khi PR được merge.
2. **Cấm commit dữ liệu lớn & artifact:** Không đưa raw dataset, PDF, `*.ckpt`, `*.pt`, `__pycache__/*.pyc`, hay file > 10 MB lên Git; dữ liệu và checkpoint lưu trên Google Drive / Colab storage kèm file manifest + SHA-256 trên Git.
3. **Chốt hợp đồng trước khi sửa code:** Mọi thay đổi trong `schemas/contracts.py` phải mở PR riêng và báo TV5 + các owner liên quan trước khi cập nhật implementation.
4. **SLA review 24 giờ:** Owner module review chuyên môn; TV5 kiểm tra contract/CI và merge (TV4 là reviewer/merge dự phòng khi TV5 vắng mặt).

### Tiêu chí hoàn thành đồ án v2
- [ ] Có bộ dữ liệu v2 sạch (200–300 Verified Silver Train có báo cáo audit + ≥30 Gold Test đóng băng SHA-256, 0% company leakage).
- [ ] Có đầy đủ kết quả đối chứng công bằng **M0 → M5** trên cùng tập Gold Test và cùng ngân sách 1.024 token.
- [ ] Có kết quả đầy đủ **4 bộ Diagnostic Probes** xen kẽ giữa `BiLSTM` và `BARTpho` (đặc biệt là bảng phân rã lỗi Loại A / B / C và Perturbation Check).
- [ ] Có đánh giá tự động (`ROUGE`, `BERTScore`, `Number Precision/Recall`, `Rejection Rate`) kết hợp `Blind Human Evaluation` trên tập Test.
- [ ] Toàn bộ test suite CI xanh, pipeline chạy tái lập bằng 1 lệnh và đã gắn release tag.
