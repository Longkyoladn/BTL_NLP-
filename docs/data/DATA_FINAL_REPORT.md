# Nghiệm thu TV1 V2 ngày 14/12/2026

`feat/tv1-corpus-v2-scale` dựa trên `origin/main` tại `97ecaf6dc60d2bcd62ed0c9559a9af80be3f667f` theo lần `git fetch origin` ngày 14/12/2026. Workspace V1 và corpus-24 được giữ riêng. Các đầu việc phía dưới thuộc phạm vi TV1.

| Hạng mục | Kết quả kiểm tra |
|---|---|
| Corpus đã xử lý | 360 chọn, 360 qua schema, 359 qua kiểm tra nội dung |
| Chuẩn bị dữ liệu | 351 báo cáo trong hai ZIP, train/validation/test 278/32/41 |
| Eligibility kỹ thuật | 350/351 có bằng chứng tại `period_end`, split 277/32/41. Trong 359 hồ sơ qua nội dung, 358 có bằng chứng |
| Tính chất bằng chứng | 119 mẫu trong ZIP có khoảng ngày in trên công bố. 231 mẫu dựa trên bảng thành phần và lịch hiệu lực được đối chiếu |
| Eligibility chính thức | 0 được phê duyệt. Policy chờ nhóm quyết định |
| Leakage và duplicate | Company overlap 0, exact 0, near 0 với ngưỡng 0,85 |
| Fact Sheet và Section Metadata | 359 sheets, 450.078 câu có metadata, 82.258 ô Decimal, 75.259 ô đủ kỳ và đơn vị |
| Test đề xuất | 30 mục tiêu trên 10 công ty, 11 dự phòng. Cả hai nhóm cùng test split |
| Annotation cá nhân | 6 draft AI trong khoảng 250–400 từ. 6/6 qua validator và numerical verifier. 110 claim số xác minh, 0 claim chưa giải quyết và 0 evidence ID lỗi |
| Chuẩn bị review | 6 reference packets riêng, 92 ô đối chiếu lại từ OCR gốc |
| Human annotation, review độc lập và frozen test | 0, 0, chưa đóng băng |

Hồ sơ `HSG_2020_annual_consolidated` thiếu bằng chứng HOSE bao phủ ngày 30/09/2020. Đã có bằng chứng tham khảo từ ETF ngày 03/09 nhưng thời điểm và loại danh sách khác. Hồ sơ lớp chuẩn bị vẫn có trong ZIP ban đầu. HDG 2023 bị loại do nguồn ghi kỳ 2022. Tám hồ sơ thiếu ô đủ cả kỳ và đơn vị vẫn nằm ngoài ZIP.

## Technical Decisions and Handoff Notes

| Vấn đề | Phương án và căn cứ | Trạng thái |
|---|---|---|
| Nguồn và revision | ViFinQA và TiniX OCR text ghim theo manifest. CC BY-NC 4.0 và phạm vi cục bộ đã được đối chiếu | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Doanh nghiệp | HOSE/VN100, nhóm phi tài chính dựa trên roster, thông tin doanh nghiệp và tiêu chí dự án | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Mốc membership | `period_end` thực tế của từng báo cáo hợp nhất. Tra đúng kỳ, dùng công bố cập nhật làm bằng chứng bổ sung và giữ trạng thái chờ khi hồ sơ không đủ | TEAM_POLICY_PROPOSAL · TEAM_APPROVAL_PENDING |
| Chọn báo cáo và chia split | Dùng 351 báo cáo qua kiểm tra nội dung và có fact đủ kỳ/đơn vị. Giữ company và leakage group theo seed 42. Tech view lọc `EVIDENCE_SUPPORTED` | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Test đề xuất | Xét evidence, đủ ba báo cáo chính, chất lượng và fact. Mỗi công ty ba báo cáo mục tiêu. Gói lưu trữ test giữ 41 đầu vào | TEAM_POLICY_PROPOSAL · TEAM_APPROVAL_PENDING |
| Section Mapping | `balance_sheet` → CĐKT, `income_statement` → KQKD, `cash_flow_statement` → LCTT, `material_notes` và `profit_change_explanation` → Thuyết minh, còn lại → Khác | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Structured Fact Sheet và Decimal | `fact_sheet.json` gồm `document_id`, `table_id`, `cell_id`, page, metric/row label, raw value, Decimal string, unit, period, report scope và evidence IDs. Scale một lần. Metadata thiếu căn cứ giữ null | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Traceability | Giữ ID cell/câu thuộc `DocumentRecordV1`, tham chiếu thuyết minh và source provenance. Đối chiếu có giữ vị trí HTML vật lý | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Dataset version | `tv1-v2-fe90287adcf47561`. Manifest build và snapshot nguồn giữ nguyên byte. Kết quả eligibility mới nằm ở `membership_finalization` trong báo cáo JSON, nên không cần build hoặc đóng gói lại | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Annotation | Sáu draft chính, sáu gói đối chiếu độc lập về dữ liệu nguồn. Kỳ, đơn vị, dấu và công thức được đối chiếu riêng. 98/98 fact trực tiếp khớp PDF, gồm 5 fact kiểm trên ảnh trang. Status `AI_GENERATED`, `AI_CHECKED`, `AUTOMATED_VALIDATION_PASS`, human review `NOT_RUN` | TV1_TECHNICAL_DECISION · IMPLEMENTED |
| Artifact và tiêu thụ | ZIP preparation và test inputs riêng. `data/corpus-v2/private-tv1-finalization/` chỉ dùng riêng cho TV1. PowerShell và Python/Colab gọi CLI nhận kèm SHA-256. Loader TV2 đọc được cả hai ZIP | TV1_TECHNICAL_DECISION · IMPLEMENTED |

## Kiểm thử và tiếp nhận

Chạy lại ngày 14/12/2026 có **257 pass, 0 fail, 0 skip**, coverage `src.data` và `src.preprocess` **92.18%**. Ruff, format, mypy, dependency check và `git diff --check` đạt. Golden smoke trả `VERIFIED`. PyTorch báo thiếu NumPy tùy chọn. `GitHub Actions: NOT_RUN`.

| Artifact cục bộ | Báo cáo | SHA-256 |
|---|---:|---|
| `data/releases/tv1-v2-fe90287adcf47561-preparation.zip` | 310 | `773fad746a44a1c7812338b47ab4bbe90ff96e2d76629ef919344517a15356ba` |
| `data/releases/tv1-v2-fe90287adcf47561-test-inputs.zip` | 41 | `b1aa724b953e0f39f22c54b97d6ef2e9f8c781c0f81ccedc306c860c9ceb7fbe` |

Nhận lại qua CLI vào thư mục sạch. Loader TV2 đọc 351 record và tạo batch không nhãn cho train và validation. Rà lại toàn bộ tham chiếu Fact Sheet trong ZIP và slot trống. `Preprocessing rerun required: NO`. Hướng dẫn ở [README.md](README.md). Kết quả hồ sơ từng báo cáo ở `reports/corpus_v2_readiness.json`.

## GitHub

Danh sách phát hành TV1 gồm 20 file. Dữ liệu, PDF, ZIP và draft riêng nằm dưới `data/`. Review và merge theo quy trình của dự án. TV2 có thể dùng checkout nhánh TV1 để thử tiếp nhận trước khi PR được merge.

```powershell
Set-Location -LiteralPath 'A:/VNU - UET/code/personal projects/nlp/BTL_NLP-/data/worktrees/corpus-v2'
git status --short --branch

$tv1Files = @(
    '.gitignore'
    'configs/data/corpus_v2_manifest.json'
    'configs/data/sources.json'
    'configs/data/vn100_v2_evidence.json'
    'docs/tv1/DATA_CARD.md'
    'docs/tv1/DATA_QUALITY_REPORT.md'
    'docs/tv1/DATA_SOURCES.md'
    'docs/tv1/FINAL_REPORT.md'
    'docs/tv1/README.md'
    'reports/corpus_v2_readiness.json'
    'scripts/annotation/build_corpus_24.py'
    'scripts/tv1/corpus_v2_artifact.py'
    'src/data/corpus_v2.py'
    'src/data/deduplication.py'
    'src/preprocess/financial_tables.py'
    'src/preprocess/number_normalizer.py'
    'src/preprocess/processor.py'
    'src/preprocess/table_extractor.py'
    'src/preprocess/text_reader.py'
    'tests/tv1/test_corpus_v2.py'
)
git add -- $tv1Files
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
git commit -m 'feat(tv1): finalize corpus v2 data engineering and handoff'
git push -u origin feat/tv1-corpus-v2-scale
```

## Nội dung PR đề xuất

**Finalize TV1 Corpus V2 preparation and eligibility review**

Mở rộng tiền xử lý lên 351 báo cáo đóng gói chia theo công ty, bổ sung Section Metadata và Structured Fact Sheets tương thích DocumentRecordV1. Chốt view `period_end` với 350 báo cáo có bằng chứng và đề xuất 30 test cùng 11 dự phòng. Thêm số liệu xác minh tổng hợp của 6 draft AI và 6 gói đối chiếu riêng. Xác minh lại hai ZIP cục bộ, 257 test và các bước CI tương đương. Corpus chính thức, nhãn human-reviewed, quyền phân phối artifact và merge cần quyết định của nhóm. Phần thay đổi Git chỉ gồm code, config, tài liệu TV1 và báo cáo tổng hợp.

## Trạng thái nghiệm thu

Phần kỹ thuật cá nhân và AI-assisted hoàn tất trong phạm vi version hiện tại. Tập có bằng chứng đạt ngưỡng quy mô. Còn một hồ sơ thiếu căn cứ ngày chốt và thủ tục nhóm để xác nhận policy membership, phân công nhãn, review độc lập, freeze test, quyền nhận dataset và merge. Các quyết định này giữ trạng thái chờ.

## Tin nhắn cho nhóm khi cần

> Mình đã chốt bản chuẩn bị TV1 `tv1-v2-fe90287adcf47561` gồm 351 báo cáo, split 278/32/41. Đối chiếu VN100 ở `period_end` cho 350 báo cáo có căn cứ, split kỹ thuật 277/32/41. Mỗi câu có `section`, Fact Sheet JSON giữ Decimal string và ID ô/bảng/trang. Hai ZIP đã có SHA-256 và lệnh nhận bằng `python -S -m scripts.tv1.corpus_v2_artifact` trong README TV1. Gói test được giữ riêng. Có 30 mẫu test đề xuất và 11 dự phòng, 6 draft AI đã qua verifier và 6 gói tham khảo riêng. Policy membership, nhãn người duyệt, đóng băng test và quyền chia sẻ hiện chờ nhóm xác nhận. Người nhận bản đã xử lý có thể nạp dữ liệu trực tiếp sau khi xác minh checksum.
