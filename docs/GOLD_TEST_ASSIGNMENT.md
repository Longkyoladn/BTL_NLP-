# BẢNG PHÂN CÔNG GÁN NHÃN MÙ ĐÔI TẬP GOLD TEST V2 (30 MẪU)

**Phụ trách điều phối & phân xử:** Verification & Evaluation Lead (TV4 — Hoàng)  
**Tài liệu hướng dẫn chuẩn:** [`docs/ANNOTATION_GUIDELINE.md`](./ANNOTATION_GUIDELINE.md)  
**Nguồn dữ liệu chốt (V2):**
- Manifest Corpus v2: [`configs/data/corpus_v2_manifest.json`](../configs/data/corpus_v2_manifest.json) (360 báo cáo phi tài chính VN100; 0% trùng công ty giữa các split).
- Báo cáo kiểm định TV1: [`reports/corpus_v2_readiness.json`](../reports/corpus_v2_readiness.json) (`tv1-v2-fe90287adcf47561`, 351 báo cáo đóng gói trong 2 ZIP tách biệt; 350/351 có đủ bằng chứng VN100 tại `period_end` sau khi loại `HSG_2020_annual_consolidated` khỏi Train).
- Gói đề Test: `tv1-v2-fe90287adcf47561-test-inputs.zip` (41 ứng viên test thuộc 10 công ty tách biệt hoàn toàn với Train/Val: **30 mẫu mục tiêu chính thức bên dưới** + 11 mẫu dự phòng).

---

## 1. Khung xoay vòng mù đôi (5 thành viên × 6 chính + 6 chéo = 12 mẫu/người)

> **Quy tắc mù đôi (Double-Blind — bắt buộc):**  
> - Mỗi báo cáo có đúng **2 người gán nhãn độc lập**: `Annotator A` điền `annotator_a.json`, `Annotator B` điền `annotator_b.json`.  
> - Hai người làm cùng một báo cáo **tuyệt đối không xem bài, không trao đổi số liệu hay đoạn viết của nhau** trước khi nộp cho TV4.  
> - Mọi điểm khác biệt sẽ do **TV4 (Hoàng)** đối chiếu trực tiếp BCTC gốc, tính Cohen's Kappa bằng `src/evaluation/adjudicator.py`, chốt bản cuối và đóng băng SHA-256 tại `reports/tv4/frozen_test_v2_manifest.json`.  
> - Phương án đã chốt: **Lựa chọn 1 — giữ cân bằng đúng 3 báo cáo × 10 công ty = 30 mẫu**, đã **rải đều các mẫu khó** (bảng CĐKT/KQKD cần tra tay thêm) cho cả 5 cụm để công bằng khối lượng.

| Thành viên | 6 mẫu Gán nhãn chính (`annotator_a.json`) | 6 mẫu Kiểm tra chéo độc lập (`annotator_b.json`) | Tổng |
|---|---|---|---:|
| **TV1 (Sơn)** | `GT_01` → `GT_06` | `GT_25` → `GT_30` *(chéo bài TV5)* | 12 |
| **TV2 (Bảo)** | `GT_07` → `GT_12` | `GT_01` → `GT_06` *(chéo bài TV1)* | 12 |
| **TV3 (Nam)** | `GT_13` → `GT_18` | `GT_07` → `GT_12` *(chéo bài TV2)* | 12 |
| **TV4 (Hoàng)** | `GT_19` → `GT_24` | `GT_13` → `GT_18` *(chéo bài TV3)* | 12 |
| **TV5 (Long)** | `GT_25` → `GT_30` | `GT_19` → `GT_24` *(chéo bài TV4)* | 12 |

---

## 2. Danh sách chi tiết 30 mẫu Gold Test chính thức (`GT_01` → `GT_30`)

| Mã | `sample_key` | Công ty | Năm | Ngành | Annotator A (Chính) | Annotator B (Chéo) | Trang | Fact resolved | Ghi chú tra cứu |
|---|---|---|---:|---|---|---|---:|---:|---|
| `GT_01` | `CRE_2024_annual_consolidated` | CRE | 2024 | Real estate | **TV1 (Sơn)** | **TV2 (Bảo)** | 60 | 219/219 | Tra tay thêm `total_liabilities`, `equity` |
| `GT_02` | `CTR_2024_annual_consolidated` | CTR | 2024 | Industrials | **TV1 (Sơn)** | **TV2 (Bảo)** | 104 | 207/207 | Đủ 6/6 chỉ tiêu lõi |
| `GT_03` | `DGW_2024_annual_consolidated` | DGW | 2024 | Consumer discretionary | **TV1 (Sơn)** | **TV2 (Bảo)** | 47 | 229/229 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_04` | `GEG_2023_annual_consolidated` | GEG | 2023 | Utilities | **TV1 (Sơn)** | **TV2 (Bảo)** | 90 | 242/242 | Đủ 6/6 chỉ tiêu lõi |
| `GT_05` | `GMD_2024_annual_consolidated` | GMD | 2024 | Industrials | **TV1 (Sơn)** | **TV2 (Bảo)** | 55 | 131/261 | **Khó:** tra tay bảng CĐKT (`total_assets`, `liabilities`, `equity`) |
| `GT_06` | `REE_2024_annual_consolidated` | REE | 2024 | Industrials | **TV1 (Sơn)** | **TV2 (Bảo)** | 70 | 258/258 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_07` | `CTR_2023_annual_consolidated` | CTR | 2023 | Industrials | **TV2 (Bảo)** | **TV3 (Nam)** | 50 | 206/206 | Đủ 6/6 chỉ tiêu lõi |
| `GT_08` | `DGW_2023_annual_consolidated` | DGW | 2023 | Consumer discretionary | **TV2 (Bảo)** | **TV3 (Nam)** | 47 | 217/217 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_09` | `HHV_2024_annual_consolidated` | HHV | 2024 | Industrials | **TV2 (Bảo)** | **TV3 (Nam)** | 104 | 249/249 | Đủ 6/6 chỉ tiêu lõi |
| `GT_10` | `PAN_2023_annual_consolidated` | PAN | 2023 | Consumer staples | **TV2 (Bảo)** | **TV3 (Nam)** | 69 | 246/246 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_11` | `VCG_2023_annual_consolidated` | VCG | 2023 | Industrials | **TV2 (Bảo)** | **TV3 (Nam)** | 79 | 276/276 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_12` | `DHC_2023_annual_consolidated` | DHC | 2023 | Consumer staples | **TV2 (Bảo)** | **TV3 (Nam)** | 40 | 217/217 | **Khó:** tra tay thêm `net_profit`, `cfo` (có 40 notes) |
| `GT_13` | `REE_2022_annual_consolidated` | REE | 2022 | Industrials | **TV3 (Nam)** | **TV4 (Hoàng)** | 70 | 264/264 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_14` | `REE_2023_annual_consolidated` | REE | 2023 | Industrials | **TV3 (Nam)** | **TV4 (Hoàng)** | 70 | 262/262 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_15` | `PAN_2025_annual_consolidated` | PAN | 2025 | Consumer staples | **TV3 (Nam)** | **TV4 (Hoàng)** | 65 | 263/263 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_16` | `HHV_2025_annual_consolidated` | HHV | 2025 | Industrials | **TV3 (Nam)** | **TV4 (Hoàng)** | 108 | 252/252 | Đủ 6/6 chỉ tiêu lõi |
| `GT_17` | `VCG_2021_annual_consolidated` | VCG | 2021 | Industrials | **TV3 (Nam)** | **TV4 (Hoàng)** | 73 | 286/286 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_18` | `GMD_2023_annual_consolidated` | GMD | 2023 | Industrials | **TV3 (Nam)** | **TV4 (Hoàng)** | 55 | 128/256 | **Khó:** tra tay bảng CĐKT (`total_assets`, `liabilities`, `equity`) |
| `GT_19` | `GEG_2022_annual_consolidated` | GEG | 2022 | Utilities | **TV4 (Hoàng)** | **TV5 (Long)** | 83 | 248/248 | Đủ 6/6 chỉ tiêu lõi |
| `GT_20` | `GEG_2021_annual_consolidated` | GEG | 2021 | Utilities | **TV4 (Hoàng)** | **TV5 (Long)** | 80 | 245/245 | Đủ 6/6 chỉ tiêu lõi |
| `GT_21` | `DGW_2025_annual_consolidated` | DGW | 2025 | Consumer discretionary | **TV4 (Hoàng)** | **TV5 (Long)** | 50 | 234/234 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_22` | `HHV_2023_annual_consolidated` | HHV | 2023 | Industrials | **TV4 (Hoàng)** | **TV5 (Long)** | 102 | 233/233 | Đủ 6/6 chỉ tiêu lõi |
| `GT_23` | `CRE_2023_annual_consolidated` | CRE | 2023 | Real estate | **TV4 (Hoàng)** | **TV5 (Long)** | 56 | 223/223 | Đủ 6/6 chỉ tiêu lõi |
| `GT_24` | `DHC_2022_annual_consolidated` | DHC | 2022 | Consumer staples | **TV4 (Hoàng)** | **TV5 (Long)** | 38 | 205/205 | **Khó:** tra tay thêm `net_profit`, `cfo` (có 40 notes) |
| `GT_25` | `CTR_2025_annual_consolidated` | CTR | 2025 | Industrials | **TV5 (Long)** | **TV1 (Sơn)** | 54 | 212/212 | Đủ 6/6 chỉ tiêu lõi |
| `GT_26` | `PAN_2020_annual_consolidated` | PAN | 2020 | Consumer staples | **TV5 (Long)** | **TV1 (Sơn)** | 69 | 258/258 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_27` | `DHC_2020_annual_consolidated` | DHC | 2020 | Consumer staples | **TV5 (Long)** | **TV1 (Sơn)** | 36 | 205/205 | Đủ 6/6 chỉ tiêu lõi, có 40 câu thuyết minh |
| `GT_28` | `CRE_2021_annual_consolidated` | CRE | 2021 | Real estate | **TV5 (Long)** | **TV1 (Sơn)** | 57 | 221/221 | Đủ 6/6 chỉ tiêu lõi |
| `GT_29` | `VCG_2022_annual_consolidated` | VCG | 2022 | Industrials | **TV5 (Long)** | **TV1 (Sơn)** | 78 | 216/268 | **Khó vừa:** tra tay thêm `revenue` (có 40 notes) |
| `GT_30` | `GMD_2022_annual_consolidated` | GMD | 2022 | Industrials | **TV5 (Long)** | **TV1 (Sơn)** | 57 | 120/248 | **Khó:** tra tay bảng CĐKT (`total_assets`, `liabilities`, `equity`) |

> **Nhóm 11 mẫu dự phòng (`reserve`):** `CRE_2020`, `CRE_2022`, `DGW_2022`, `GEG_2020`, `GMD_2020`, `GMD_2025`, `PAN_2022`, `PAN_2024`, `REE_2021`, `REE_2025`, `VCG_2025` (chỉ sử dụng thay thế nếu TV4 phát hiện báo cáo gốc trong 30 mẫu trên bị lỗi OCR nghiêm trọng không đọc được số).

---

## 3. Quy tắc gán nhãn cốt lõi (bắt buộc)

1. **Độ dài & Cấu trúc `gold_summary`:**
   - Tổng độ dài bắt buộc nằm trong khoảng **250 – 400 từ** (tính theo từ tiếng Việt tách bằng khoảng trắng).
   - Chia đúng **4 mục cố định**:
     - `business_results` (Doanh thu thuần, LN gộp/LNST, biên lợi nhuận, tăng/giảm YoY)
     - `financial_position_and_cash_flow` (Tổng tài sản, nợ phải trả/nợ vay, VCSH, lưu chuyển tiền thuần HĐKD — CFO)
     - `main_drivers` (Nguyên nhân biến động có dẫn chiếu từ công văn giải trình/thuyết minh; nếu không có giải trình, bắt buộc ghi nguyên văn: `"chưa có giải trình trong tài liệu nguồn"`)
     - `risks_and_watch_items` (Hàng tồn kho/phải thu tăng >20%, chi phí lãi vay tăng >20%, nợ vay/VCSH >1,0, hoặc CFO âm)
2. **Định dạng số liệu (`facts`):**
   - Lưu giá trị dưới dạng **chuỗi số chuẩn hóa (`Decimal`/string)**, tuyệt đối không dùng `float` (ví dụ: `"1250.5"`, `"-45.2"`).
   - Nếu số trong tóm tắt là kết quả tính toán (YoY, biên lợi nhuận), lưu cả fact nguồn và fact suy diễn kèm `formula`.
3. **Bằng chứng trích xuất (`gold_extractive_ids`):**
   - Chỉ chọn các `sentence_id` (`pN-sK`, bắt buộc ít nhất 1 câu) và `cell_id` (`pN-tK-rR-cC`) thực sự làm bằng chứng trực tiếp cho `gold_summary`.
4. **Quy tắc chống dùng nhãn chưa duyệt:**
   - Nếu có dùng bản nháp hỗ trợ, bắt buộc đối chiếu tay 100% từng số liệu, dấu âm/dương, đơn vị và kỳ với BCTC gốc trước khi đặt `annotation_status` và nộp.

---

## 4. Hướng dẫn nhận đề, kiểm tra và nộp bài

### Bước 1 — Giải nén gói đề Test (sau khi TV1 gửi file ZIP)
```powershell
python -S -m scripts.tv1.corpus_v2_artifact `
  --receive "data/incoming/tv1-v2-fe90287adcf47561-test-inputs.zip" `
  --sha256 "b1aa724b953e0f39f22c54b97d6ef2e9f8c781c0f81ccedc306c860c9ceb7fbe" `
  --output "data/received-v2/test-inputs"
```

### Bước 2 — Điền nhãn & tự kiểm lỗi trước khi nộp
- Thư mục mỗi báo cáo nằm tại: `data/received-v2/test-inputs/annotation_packets/test/<sample_key>/`
  - Dùng `reading_guide.md` + `fact_sheet.json` để tra cứu nhanh (nếu thiếu ô resolved thì đối chiếu trực tiếp `processed/test/<sample_key>.json` hoặc BCTC gốc).
  - Người làm chính điền `annotator_a.json`, người làm chéo điền `annotator_b.json`.
- Kiểm tra bắt buộc qua TV4 Verifier (phải đạt `valid: true` và `verifier_status: "VERIFIED"`):
```powershell
python -m scripts.annotation.validate_annotations `
  --root "data/received-v2/test-inputs" `
  --annotation "data/received-v2/test-inputs/annotation_packets/test/<sample_key>/annotator_a.json"
```

### Bước 3 — Nộp bài cho TV4 (Hoàng) phân xử & đóng băng
- Nộp đủ **12 file JSON** đã pass `validate_annotations.py` (6 file `annotator_a.json` + 6 file `annotator_b.json`, đặt tên rõ `<sample_key>_<TVx>_a.json` hoặc `<sample_key>_<TVx>_b.json`) vào thư mục nộp bài nội bộ cho TV4.
- TV4 đối chiếu mù đôi bằng `src/evaluation/adjudicator.py`, chốt bản chuẩn cuối cùng và chạy:
```powershell
python -m scripts.tv4.run_tv4_experiments `
  --freeze-test-dir "data/corpus-v2/gold_test_adjudicated" `
  --min-test-samples 30 `
  --output-dir "reports/tv4"
```
