# BẢNG PHÂN CÔNG GÁN NHÃN MÙ ĐÔI TẬP GOLD TEST V2 (30 MẪU)

**Phụ trách điều phối & phân xử:** Verification & Evaluation Lead (TV4)  
**Tài liệu hướng dẫn chuẩn:** [`docs/ANNOTATION_GUIDELINE.md`](./ANNOTATION_GUIDELINE.md)  
**Hiện trạng dữ liệu trên repo:**
- Manifest Corpus v2 đã được merge vào `main` tại [`configs/data/corpus_v2_manifest.json`](../configs/data/corpus_v2_manifest.json) (360 báo cáo phi tài chính VN100; 351 đóng gói cục bộ trong 2 ZIP, gồm **41 ứng viên test** thuộc 10 công ty tách biệt hoàn toàn với train/validation).
- Đề xuất 30 mẫu mục tiêu (`proposed_test_cohort.target`) và 11 mẫu dự phòng (`reserve`) nằm tại [`reports/corpus_v2_readiness.json`](../reports/corpus_v2_readiness.json). Sau khi nhóm chốt chính thức danh sách 30 `sample_key` Gold Test v2, điền đúng mã vào khung xoay vòng dưới đây.

---

## 1. Bảng phân công xoay vòng mù đôi (5 thành viên × 6 chính + 6 chéo)

> **Quy tắc mù đôi (Double-Blind):** Người gán chính và người kiểm tra chéo làm việc **độc lập hoàn toàn**, tuyệt đối không xem bài, không trao đổi kết quả của nhau trước khi nộp cho TV4. Mọi bất đồng sẽ do **TV4** đọc BCTC gốc và phân xử, sau đó đóng băng SHA-256 (`reports/tv4/frozen_test_v2_manifest.json`).

| Thành viên | 6 mẫu Gán nhãn chính (Annotator A) | 6 mẫu Kiểm tra chéo độc lập (Annotator B) |
|---|---|---|
| **TV1 (Sơn)** | `GT_01` → `GT_06` | `GT_25` → `GT_30` |
| **TV2** | `GT_07` → `GT_12` | `GT_01` → `GT_06` |
| **TV3** | `GT_13` → `GT_18` | `GT_07` → `GT_12` |
| **TV4 (Hoàng)** | `GT_19` → `GT_24` | `GT_13` → `GT_18` |
| **TV5** | `GT_25` → `GT_30` | `GT_19` → `GT_24` |

---

## 2. Quy tắc gán nhãn cốt lõi (bắt buộc)

1. **Độ dài & Cấu trúc `gold_summary`:**
   - Tổng độ dài bắt buộc nằm trong khoảng **250 – 400 từ** (tính theo từ tiếng Việt tách bằng khoảng trắng).
   - Chia đúng **4 mục cố định**:
     - `business_results` (Doanh thu thuần, LN gộp/LNST, biên lợi nhuận, tăng/giảm YoY)
     - `financial_position_and_cash_flow` (Tổng tài sản, nợ phải trả/nợ vay, lưu chuyển tiền thuần HĐKD - CFO)
     - `main_drivers` (Nguyên nhân biến động có dẫn chiếu từ công văn giải trình/thuyết minh; nếu không có giải trình, bắt buộc ghi nguyên văn: `"chưa có giải trình trong tài liệu nguồn"`)
     - `risks_and_watch_items` (Hàng tồn kho/phải thu tăng >20%, chi phí lãi vay tăng >20%, nợ vay/VCSH >1,0, hoặc CFO âm)
2. **Định dạng số liệu (`facts`):**
   - Lưu giá trị dưới dạng **chuỗi số chuẩn hóa (`Decimal`/string)**, tuyệt đối không dùng `float` (ví dụ: `"1250.5"`, `"-45.2"`).
   - Nếu số trong tóm tắt là kết quả tính toán (YoY, biên lợi nhuận), lưu cả fact nguồn và fact suy diễn kèm `formula`.
3. **Bằng chứng trích xuất (`gold_extractive_ids`):**
   - Chỉ chọn các `sentence_id` hoặc `cell_id` thực sự làm bằng chứng trực tiếp cho `gold_summary` (không đánh dấu cả trang PDF).

---

## 3. Đường dẫn dữ liệu đầu vào & Định dạng JSON đầu ra

- **Dữ liệu đầu vào:** `data/corpus-v2/test/<document_id>.json` (hoặc `data/corpus-24/test/` đối với 4 mẫu pilot hiện có).
- **Định dạng file JSON nộp lại cho TV4** (`<document_id>_<annotator_id>.json`):

```json
{
  "document_id": "VNM_2025_Q4_consolidated",
  "company_id": "VNM",
  "annotator_id": "TV1",
  "gold_extractive_ids": ["s_12", "s_15", "tbl_is_r1_c1"],
  "facts": [
    {
      "fact_id": "f_rev_cur",
      "metric": "revenue",
      "value": "1000",
      "unit": "billion_VND",
      "period": "2025-Q4",
      "report_type": "consolidated",
      "evidence_ids": ["tbl_is_r1_c1"],
      "formula": null
    }
  ],
  "gold_summary": {
    "business_results": "...",
    "financial_position_and_cash_flow": "...",
    "main_drivers": "...",
    "risks_and_watch_items": "..."
  }
}
```
