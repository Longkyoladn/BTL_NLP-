# TV2 — Baseline extractor

Chạy từ thư mục gốc của repository với Python 3.12. Baseline dùng thư viện chuẩn
Python và chạy trên CPU.

```bash
python -B -m unittest discover -s tests/extractor -v
# Nếu môi trường dev đã cài pytest:
python -B -m pytest -q -p no:cacheprovider tests/extractor

python -B -m src.models.extractor baseline tests/extractor/fixtures/document_record_v1.json \
  --method lead-k --top-k 2 --token-budget 25

python -B -m src.models.extractor baseline tests/extractor/fixtures/document_record_v1.json \
  --method textrank --top-k 2 --token-budget 25
```

CLI nhận một file JSON `DocumentRecordV1` và in một JSON bundle ra stdout.
Cấu hình mặc định ở `configs/extractor/baseline.json`. Dùng `--config` để đưa
cấu hình khác. Có thể ghi kết quả ra file bằng chuyển hướng stdout.

| Mã thoát | Kết quả |
|---|---|
| `0` | Có câu được chọn. |
| `2` | Lỗi tham số, cấu hình hoặc record đầu vào. Chi tiết trên stderr. |
| `3` | JSON có `status: "NO_EVIDENCE"`. Không có câu phù hợp ngưỡng, giới hạn hoặc ngân sách. |

## Cách chọn câu

- Lead-k gán điểm `1 / thứ hạng` cho câu có văn bản theo thứ tự nguồn.
- TextRank dùng tần suất từ nhân với IDF làm mượt
  `1 + log((1 + số câu) / (1 + số câu chứa từ))`, bỏ câu trắng. Tích vô hướng
  giữa các vector đã chuẩn hóa L2 là cosine. Mỗi câu giữ tối đa số láng giềng
  cấu hình, rồi chuẩn hóa tổng trọng số các cạnh đi ra về 1.
- TextRank dùng hệ số damping 0,85 và chia đều điểm của nút không có cạnh đi
  ra. Dừng khi tổng thay đổi tuyệt đối giữa hai vòng không quá `1e-8`, hoặc
  khi đạt 150 vòng. Nếu cả đồ thị không có cạnh, CLI dùng Lead-k và ghi phương
  pháp thực tế trong `method`.
- Bộ chọn thử câu theo điểm giảm dần, ưu tiên câu xuất hiện trước khi đồng
  điểm. Câu quá dài bị bỏ qua để thử câu tiếp theo. Các câu được chọn giữ nguyên
  văn bản và được sắp lại theo `source_order`.
- `tokens_used` hiện là số cụm phân cách bằng khoảng trắng trong văn bản câu.
  `select_sentences(..., count_tokens=...)` nhận bộ đếm thay thế. Giá trị mặc
  định của `top_k`, `token_budget` và `min_salience` là cấu hình chạy thử.

## Contract tạm thời

Bundle có `schema_version: "1"` và `contract_status: "proposal_tv2"`. Mỗi câu
giữ ID, trang, văn bản, thứ tự và metadata nguồn sẵn có, gồm `page_provenance`
khi trang TV1 cung cấp. Một fact được chép
nguyên trạng khi mọi `evidence_ids` của nó là ID câu đã chọn. Fact chỉ trỏ tới ô
bảng vẫn nằm trong record gốc. Cùng trang không tạo liên kết câu–ô.

- **TV3** chốt tokenizer, cách render marker/prefix và ngân sách cho toàn bộ
  đầu vào BARTpho, gồm cả facts.
- **TV4** chốt cách chuyển fact candidate và bằng chứng từ ô bảng sang bundle.
- **TV5** chốt schema chung, giá trị trạng thái và fixture tích hợp.

Fixture trong `tests/extractor/fixtures/` được chép nguyên byte từ
`tests/tv1/fixtures/document_record_v1.json` tại commit TV1
`df90609b1c25c48daec34e9b90378477e1455aff`. Đây là dữ liệu tổng hợp có trạng
thái `unlabeled`. Các quan hệ fact thêm trong bộ test chỉ tồn tại trong bộ nhớ
để thử hành vi của code.
