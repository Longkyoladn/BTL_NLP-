# Phiếu bàn giao công việc — TV1 (Dữ liệu & Tiền xử lý)

- **Phụ trách:** Sơn (`NguyenSyTruongSon`)
- **Phạm vi mã nguồn:** `src/data/`, `src/preprocess/`, `configs/data/`, `docs/tv1/`
- **Nhánh làm việc đề xuất:** `feat/tv1-corpus-v2-scale` (tạo mới từ `origin/main`)
- **Mục tiêu đợt v2:** Mở rộng bộ dữ liệu từ 24 báo cáo lên **260–380 báo cáo phi tài chính sạch**, đảm bảo 0% rò rỉ theo công ty, và xuất **Structured Fact Sheet (`Decimal`)** để mở khóa bước tạo Silver Train và gán nhãn 30 Gold Test.

---

## 1. Bối cảnh bàn giao
Code TV1 trên `main` đã hoàn thiện và chạy xanh 82 tests (~94.8% coverage). Chúng ta **giữ nguyên toàn bộ bộ parser/normalizer và schema `DocumentRecordV1`**, chỉ mở rộng tập dữ liệu đầu vào từ nguồn `ViFinQA` / `TiniX` (1.973 báo cáo từ 100 công ty) đã khảo sát tại [docs/tv1/DATA_SOURCES.md](../tv1/DATA_SOURCES.md).

## 2. Hạng mục cần thực hiện

### Hạng mục 1 — Chốt manifest Corpus v2 (260–380 báo cáo) *(Ưu tiên #1 — Ngày 1–2)*
- Lọc danh sách doanh nghiệp **phi tài chính** (loại bỏ ngân hàng, bảo hiểm, chứng khoán) từ 100 công ty trong `ViFinQA/TiniX`.
- Chia split **tuyệt đối theo `company_id`** (không trùng công ty giữa các tập):
  - `train`: **200 – 300 báo cáo**
  - `validation`: **~30 báo cáo**
  - `test`: **30 – 50 báo cáo** *(tối thiểu 30)*
- Chạy `src/data` để kiểm tra schema, deduplication (kiểm chứng trùng lặp & cảnh báo gần trùng) và xác nhận `leakage_status: "clean"`.
- Lưu manifest chuẩn tại `configs/data/corpus_v2_manifest.json` và báo cáo tổng hợp tại `reports/corpus_v2_readiness.json` (raw/processed vẫn giữ cục bộ trong `data/`, **không commit lên Git**).

### Hạng mục 2 — Xuất Structured Fact Sheet & Section Metadata *(Ngày 1–2)*
- Bổ sung hoặc chuẩn hóa đầu ra hỗ trợ tạo nhãn Silver cho TV4/TV5: với mỗi `DocumentRecordV1`, đảm bảo các câu có nhãn `section` rõ ràng (KQKD / CĐKT / LCTT / Thuyết minh / Khác) để TV2 khai thác làm *Structural Features* cho BiLSTM.
- Xuất kèm bảng tóm tắt các ô số đã chuẩn hóa `Decimal` (kèm `cell_id`, `period`, `unit`, `page`) dưới dạng `fact_sheet.json` trong gói cục bộ để bước sinh Silver Train không phải đọc thô toàn bộ 100 trang text.

### Hạng mục 3 — Tham gia gán nhãn Gold Test *(Ngày 2–4)*
- Gán nhãn chính **6 báo cáo** + kiểm tra chéo **6 báo cáo** thuộc tập Gold Test theo phân công của TV4.

## 3. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [ ] File `configs/data/corpus_v2_manifest.json` + `reports/corpus_v2_readiness.json` đã merge vào `main`.
- [ ] Tỷ lệ pass schema trên toàn bộ corpus v2 ≥ 98%; **0% công ty trùng giữa train / validation / test** (có unit test kiểm chứng tương tự `tests/test_annotation_pipeline.py`).
- [ ] Không commit raw data/PDF/file > 10 MB; toàn bộ 82+ tests trong `tests/tv1/` và CI xanh.
- [ ] Gửi link kho lưu trữ dùng chung (Drive/Colab) chứa gói `processed/` v2 kèm file checksum SHA-256 cho TV2, TV3, TV4, TV5.

## 4. Điểm lưu ý kỹ thuật
- Không sửa phá vỡ tương thích các field trong `schemas/contracts.py`; nếu cần thêm metadata `section` vào câu, dùng field tùy chọn để giữ tương thích ngược với TV2.
- Nhánh cũ `origin/congviectv1-son` đã được tích hợp vào `main`; vui lòng tạo nhánh mới từ `origin/main` mới nhất trước khi làm để tránh conflict ở `table_extractor.py`.
