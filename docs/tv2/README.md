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

## Giai đoạn 2 — Tokenizer, dataset và BiLSTM-Attention

Môi trường đã kiểm tra dùng Python 3.12.14 và PyTorch 2.9.1+cpu
(BSD-3-Clause), không tải pretrained weights. Wheel CPU Linux x86-64 đã
tải có dung lượng 184,4 MB. Cài PyTorch và pytest trong môi trường dev
để chạy cả hai bộ test.

```bash
python -m pip install 'torch==2.9.1+cpu' 'pytest>=8,<10' \
  --extra-index-url https://download.pytorch.org/whl/cpu
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider tests/extractor
```

- `tokenizer.py` chuẩn hóa NFC, giữ dấu tiếng Việt và các cụm như
  `1.234,56`, `(2,5)`, `−12,5%`. Vocabulary fit theo manifest
  `document_id → train/validation/test`, với PAD=0 và UNK=1. Lưu/đọc JSON
  giữ nguyên thứ tự ID. Cùng một vocab train được dùng lại cho validation/test.
- `dataset.py` lấy `DocumentRecordV1` từ JSON hoặc record đã đọc và giữ
  nguyên các trường nguồn của câu. Nhãn đi qua mapping riêng
  `(document_id, sentence_id) → SentenceLabel(value, status)`. Chế độ thường
  chỉ kích hoạt nhãn `reviewed`. Fixture TV1 dùng `synthetic=True` và chỉ
  nhận nhãn `synthetic` cho loss. Nhãn thiếu hoặc `pending` có
  `label_mask=False`. Chỉ lấy loss trên phần tử được mask chọn, kể cả
  nhãn âm đã khai báo rõ `value=0`.
- Cửa sổ mặc định 128 câu, chồng lấn 32 câu, tối đa 128 token đầu vào mỗi
  câu. Giới hạn này chỉ cắt ID token của model và giữ nguyên text nguồn.
  `collate_windows` tạo `token_mask`, `sentence_mask` và `label_mask`.
  Câu lặp giữa hai cửa sổ giữ nguyên ID. Giai đoạn inference sẽ chốt quy tắc
  hợp nhất điểm theo ID trước khi dùng `selection.py` và `evidence.py`.
- `model.py` khởi tạo embedding 128 chiều và BiLSTM một tầng, 64 hidden
  mỗi hướng, từ đầu. Masked mean pooling lấy trung bình token hợp lệ.
  Packed sequence giữ BiLSTM khỏi đọc padding. Additive attention tính
  trọng số trên câu hợp lệ và tổng hợp một context cho mỗi cửa sổ. Ghép
  context với hidden từng câu, áp dụng dropout 0,2 rồi chiếu xuống một
  logit/câu. Gọi `torch.manual_seed(42)` trước khi tạo model để tái lập
  khởi tạo. Dùng logits cho `BCEWithLogitsLoss`. Khi xếp hạng mới dùng
  sigmoid để chuyển logits thành salience score. Attention weight là
  trọng số tạo context.

Ví dụ forward trên fixture tổng hợp TV1. Dùng cửa sổ 4 câu, overlap 1 để
thấy batch gồm một cửa sổ 4 câu và một cửa sổ 2 câu. Đánh dấu fixture là
train chỉ để xây vocab trong ví dụ này. Fixture không có nhãn đã duyệt.

| Tầng | Shape |
|---|---|
| ID token và token mask | `[2, 4, 16]` |
| Embedding token | `[2, 4, 16, 128]` |
| Masked mean pooling | `[2, 4, 128]`, qua pack còn `[6, 128]` |
| BiLSTM | `[6, 128]` khi pack, `[2, 4, 128]` sau unpack |
| Attention weight và context | `[2, 4]` và `[2, 1, 128]` |
| Ghép hidden với context, rồi phân loại | `[2, 4, 256]` → logits `[2, 4]` |

Vocab ví dụ có 45 token kể cả PAD/UNK. Model có **121.985 tham số**
(`116.225 + 128 × vocab_size`). Các vị trí padding trả logits và
attention bằng 0. Cửa sổ toàn câu rỗng cũng cho kết quả 0 hữu hạn.
