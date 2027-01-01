# Tài liệu Dự án — Tóm tắt Báo cáo Tài chính Tiếng Việt

Thư mục `docs/` được tổ chức theo 4 nhóm chức năng chính:

## 1. Quy chuẩn & Kế hoạch (`guidelines/`)
- [ANNOTATION_GUIDELINE.md](guidelines/ANNOTATION_GUIDELINE.md) — Hướng dẫn gán nhãn, công thức tính toán, chuẩn cấu trúc 4 mục (250–400 từ) và ví dụ mẫu.
- [BLIND_HUMAN_EVAL_GUIDE.md](guidelines/BLIND_HUMAN_EVAL_GUIDE.md) — Hướng dẫn đánh giá mù 4 tiêu chí (Factuality, Completeness, Coherence, Analytical Utility).
- [EXPERIMENT_PLAN.md](guidelines/EXPERIMENT_PLAN.md) — Kế hoạch thực nghiệm ma trận M0–M5 và 4 phép thử chẩn đoán.
- [TEAM_ALLOCATION.md](guidelines/TEAM_ALLOCATION.md) — Phân công công việc của 5 thành viên trong nhóm.

## 2. Dữ liệu & Tiền xử lý (`data/`)
- [DATA_CARD.md](data/DATA_CARD.md) — Thẻ mô tả bộ dữ liệu BCTC doanh nghiệp phi tài chính VN100/HOSE.
- [DATA_SOURCES.md](data/DATA_SOURCES.md) — Nguồn dữ liệu (ViFinQA, TiniX), phiên bản và quy tắc chọn lọc.
- [DATA_QUALITY_REPORT.md](data/DATA_QUALITY_REPORT.md) — Báo cáo kiểm tra chất lượng và chống rò rỉ theo công ty (`0%` overlap).
- [DATA_FINAL_REPORT.md](data/DATA_FINAL_REPORT.md) — Báo cáo tổng kết khâu tiền xử lý và bóc bảng `Decimal`.

## 3. Bộ trích xuất bằng chứng (`extractor/`)
- [EXTRACTOR_EVALUATION.md](extractor/EXTRACTOR_EVALUATION.md) — Đánh giá bộ trích xuất BiLSTM-Attention (E1–E4) so với Lead-k và TextRank dưới ngân sách 1.024 token.
- [FACT_CORRECTION_REPORT.md](extractor/FACT_CORRECTION_REPORT.md) — Báo cáo hiệu chỉnh quy tắc đọc bảng (257/438 → 430/438 khớp giá trị và đơn vị).

## 4. Bộ sinh tóm tắt BARTpho (`generator/`)
- [MODEL_CARD.md](generator/MODEL_CARD.md) — Cấu hình huấn luyện, lựa chọn trọng số và kiểm tra toàn vẹn SHA-256.
- [FINETUNE_EXPERIMENT_REPORT.md](generator/FINETUNE_EXPERIMENT_REPORT.md) — Báo cáo thực nghiệm tinh chỉnh BARTpho và phân tích lỗi trên tập hiệu chỉnh.
- [checkpoint_manifest.json](generator/checkpoint_manifest.json), [loss_by_epoch.csv](generator/loss_by_epoch.csv), [validation_submission.csv](generator/validation_submission.csv) và các biểu đồ `loss_phase_1.png`, `loss_phase_2.png`, `validation_comparison.png`.
