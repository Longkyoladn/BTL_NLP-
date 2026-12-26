# Phiếu bàn giao công việc — TV2 (BiLSTM-Attention Extractor)

- **Phụ trách:** Bảo (`Bao Nguyen Xuan`)
- **Phạm vi mã nguồn:** `src/models/extractor/`, `configs/extractor/`, `docs/tv2/`
- **Nhánh làm việc đề xuất:** `feat/tv2-oracle-structural` (tạo mới từ `origin/main`)
- **Mục tiêu đợt v2:** Nâng cấp `BiLSTM-Attention` đủ mạnh để vượt các baseline (`Lead-k`, `TextRank`) trên BCTC thật thông qua **Oracle Extractive Labeling** và **Structural Features**, sau đó train và xuất `EvidenceBundleV1` chuẩn 1.024 token cho ma trận thực nghiệm M1–M3.

---

## 1. Bối cảnh bàn giao
Module TV2 trên `main` đã rất vững (86 tests, coverage ~95%, đã xác minh train/resume CUDA BF16 trên RTX 4050). Ở đợt v2, trọng tâm là giải quyết bài toán học thuật cốt lõi: chứng minh `BiLSTM-Attention` thực sự mang lại lợi ích khi đặt trước `BARTpho`.

## 2. Đầu vào nhận từ đồng nghiệp
- **Từ TV1 & TV4 (Ngày 3):** Bộ dataset v2 đóng băng (`tv2_extractor_manifest.json` quy mô 200–300 train / 30 val / ≥30 test), kèm nhãn `section` của câu nếu có.
- **Lưu ý chống chờ:** Hạng mục 1 và 2 làm ngay trên fixture synthetic & gói `data/received-v2/preparation` của TV1, không cần chờ toàn bộ nhãn Silver hoàn tất.

## 3. Hạng mục cần thực hiện

### Hạng mục 1 — Cài đặt Greedy Oracle Extractive Labeling *(Ngày 1–2)*
- Viết tiện ích tạo nhãn extractive `0/1` tự động cho tập Silver Train (có thể đặt tại `src/models/extractor/oracle.py` hoặc tích hợp vào exporter):
  - Đầu vào: `DocumentRecordV1` + `gold_summary` + `facts`.
  - Thuật toán: chọn tham lam (greedy) từng câu sao cho mỗi bước tăng tối đa `0.5 * ROUGE-L_gain + 0.5 * Fact_Coverage_gain` trong giới hạn ngân sách token.
  - Đầu ra: danh sách `gold_extractive_ids` + thống kê độ phủ fact của tập Oracle (làm cơ sở cho cấu hình **M5 — Upper Bound**).

### Hạng mục 2 — Bổ sung đặc trưng cấu trúc tài chính cho BiLSTM (`M3b`) *(Ngày 1–2)*
Để `BiLSTM-Attention` train from scratch không bị hụt hơi trước `TextRank` trên văn bản tài chính nhiều số liệu, bổ sung tùy chọn (bật/tắt qua config để so sánh **`M3a` BiLSTM thuần** vs **`M3b` BiLSTM + Structural Features**):
- Vector đặc trưng mức câu nối vào sentence representation trước lớp BiLSTM:
  1. Vị trí tương đối của câu trong tài liệu (`source_order / total_sentences`).
  2. Nhóm mục (`section`: KQKD / CĐKT / LCTT / Thuyết minh / Khác — one-hot hoặc embedding nhỏ).
  3. Mật độ chữ số / cờ chứa đơn vị tiền tệ hoặc `%` (`tỷ`, `triệu`, `%`, số âm trong ngoặc).
  4. Cờ chứa từ khóa tài chính trọng yếu (`doanh thu`, `lợi nhuận`, `tài sản`, `nợ vay`, `lưu chuyển tiền`, `giải trình`, `tồn kho`, `phải thu`).

### Hạng mục 3 — Huấn luyện & Xuất `EvidenceBundleV1` cho TV3 và TV4 *(Ngày 3–4)*
- Train 2 biến thể `M3a` (thuần) và `M3b` (+ structural features) trên 200–300 mẫu Train với seed cố định `42` (chạy rất nhanh trên RTX 4050 hoặc Colab T4: ~15–30 phút/lượt), chọn checkpoint tốt nhất bằng `Recall@token-budget` + `val BCE` trên tập Validation.
- Xuất sẵn toàn bộ `EvidenceBundleV1` (cố định budget phù hợp **1.024 token BARTpho**, giữ nguyên table `cell_id` facts) cho cả `train`, `validation`, `test` theo 3 phương pháp:
  - `M1`: `Lead-k`
  - `M2`: `TF-IDF / TextRank`
  - `M3a` & `M3b`: `BiLSTM-Attention`
- Bàn giao checkpoint tốt nhất (`best.ckpt` + SHA-256) lên kho lưu chung để TV5 nối vào `src/pipeline`.

### Hạng mục 4 — Tham gia gán nhãn Gold Test *(Ngày 2–4)*
- Gán nhãn chính **6 báo cáo** + kiểm tra chéo **6 báo cáo** thuộc tập Gold Test theo phân công của TV4.

## 4. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [ ] Code Oracle labeling + Structural Features có unit test mới; toàn bộ `tests/extractor/` + Ruff + Mypy xanh.
- [ ] Bảng so sánh nội bộ tầng Extractor trên tập Validation & Test (`Lead-k` vs `TextRank` vs `M3a` vs `M3b`) gồm `Precision`, `Recall@1024`, `F1`, `Gold Fact Recall@1024`.
- [ ] Bàn giao đầy đủ file JSONL/JSON `EvidenceBundleV1` của M1, M2, M3 cho TV3 (để fine-tune BARTpho) và TV4 (để chạy Probe 1 & Probe 2).

## 5. Điểm lưu ý kỹ thuật
- **Giữ tương thích ngược checkpoint:** Config mới của `M3b` lưu rõ `use_structural_features: true` trong checkpoint payload để loader không đọc nhầm checkpoint cũ.
- Khi xuất `EvidenceBundleV1` cho TV3, luôn bật `include_page_table_facts=True` để không làm rơi `cell_id` của bảng tài chính (đã thống nhất trong `schemas/contracts.py`).

## 6. Bàn giao tích hợp N08-CLOSE

N06, N07, N08 và N08-FIX đã hoàn thành về mặt kỹ thuật. E4 là cấu hình chính thức. S1/S3a là ứng viên downstream. N09 chờ checkpoint BARTpho M3 fine-tuned của TV3. Hồ sơ nghiệm thu ghi chênh lệch S4 giữa lịch sử và replay cùng giới hạn của bằng chứng hiện có. [Kết quả xác minh S4](../tv2/N08_OPTIMIZATION.md#14-xác-minh-n08-fix--replay-s4-và-tái-sử-dụng-bundle)

- **TV3:** Review renderer với evidence nhiều dòng, ngân sách 1.024 token và đường retry. Bundle lịch sử có thể tiếp tục dùng cho renderer. Khi cần đưa vào M4, dùng hướng dẫn E4 để tái xuất từ tài liệu nguồn và cache E3, tạo bundle mới có fingerprint. Thông báo khi checkpoint M3 fine-tuned cùng checksum và cấu hình inference sẵn sàng.
- **TV4:** Review Probe 1 báo lỗi khi lệch `document_id` hoặc thiếu nhãn câu hợp lệ, và đối chiếu S4 trên 32 Validation. Replay trước/sau bản vá khớp hoàn toàn trên cùng cache C2. Mức chênh 0,2460 điểm phần trăm so với lịch sử chưa đủ để quy nguyên nhân cho sai số số học.
- **TV5:** Review cổng provenance và facts khi M4 tái sử dụng bundle, `run_id` cho bundle/draft đầu vào và tương thích đối số vị trí của `PipelineConfig`. Kiểm tra CI và mergeability trước khi quyết định merge.
