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

## Greedy Oracle cho Silver Train v2

Chạy từ thư mục gốc với bộ phụ thuộc tokenizer trong `.[tv3]`. Ví dụ dưới đây
dùng record TV1 và bản tham chiếu tổng hợp để thử cơ chế sinh nhãn.

```powershell
python -m src.models.extractor oracle tests/tv1/fixtures/document_record_v1.json tests/extractor/fixtures/oracle_annotation.synthetic.json
```

CLI đọc `document_id`, bốn mục của `gold_summary` và các `facts` đã điền từ
annotation. Tokenizer mặc định là `vinai/bartpho-syllable`. Nếu đã có bản
tokenizer cục bộ được cấp quyền, truyền `--tokenizer <đường-dẫn>`. Mặc định
ngân sách là 1.024 token cho văn bản các câu nối bằng ký tự xuống dòng,
gồm cả token đặc biệt. Khi đóng gói đầu vào BARTpho, TV3 còn tính prefix,
metadata và các dòng fact.

Mỗi bước chọn câu làm tăng nhiều nhất tổng có trọng số bằng nhau của
ROUGE-L F1 và tỷ lệ fact được phủ. ROUGE-L dùng từ đã chuyển sang chữ thường
và tách theo khoảng trắng như metric của TV4. Khi hòa điểm, ưu tiên câu
đứng trước trong nguồn. Một fact được tính khi đã chọn đủ câu dẫn chứng
và có câu trên từng trang chứa ô được dẫn. Kết quả giữ ID câu theo thứ tự
nguồn trong `gold_extractive_ids`, kèm ánh xạ từ fact đến ID bằng chứng
trong `covered_fact_evidence`. Nếu không có câu vừa ngân sách giúp tăng điểm,
CLI xuất `NO_EVIDENCE` khi tập chọn còn rỗng (mã thoát 3).

Trên fixture này, kết quả kỳ vọng là câu `p1-s2` và fact trỏ tới
`p1-t1-r1-c1`. Chỉ dùng nhãn Oracle cho Silver Train sau bước kiểm tra
chất lượng của nhóm.

## So sánh M3a và M3b trên fixture

### Huấn luyện hai cấu hình trên manifest TV2

Từ gốc bản bàn giao, dùng môi trường có các dependency của `.[tv2,tv3]`,
tokenizer `vinai/bartpho-syllable` và GPU hỗ trợ CUDA BF16. Gói mã nguồn
đi kèm hai file `src/models/generator/config.py` và `inputs.py` lấy nguyên
từ commit TV3 `5fb6807` để dựng đúng đầu vào BARTpho.

```powershell
$manifest = "data/tv2_extractor_manifest.json"
python -m src.models.extractor train --manifest $manifest --config configs/extractor/train_m3a.json --output artifacts/official-m3a
python -m src.models.extractor train --manifest $manifest --config configs/extractor/train_m3b.json --output artifacts/official-m3b
```

Đặt biến manifest theo vị trí bộ train/validation đã duyệt. Hai cấu hình
dùng seed 42, tối đa 5 câu, ngân sách 1.024 token và 10 epoch. Chọn checkpoint
theo Recall trên validation trước khi đóng gói đầu vào TV3, dùng validation
BCE khi hòa. M3b bật đặc trưng cấu trúc.

### Xuất bundle hàng loạt cho TV3 và TV4

Sau khi đã có hai checkpoint M3a/M3b, chạy từ thư mục gốc dự án. Ví dụ dùng
manifest tổng hợp gồm một báo cáo train và hai báo cáo validation.

```powershell
python -m src.models.extractor export-bundles tests/extractor/fixtures/artifact_manifest.synthetic.json --m3a artifacts/budget-smoke-m3a/best.ckpt --m3b artifacts/budget-smoke-m3b/best.ckpt --top-k 2 --output artifacts/tv2-export-demo

# Xuất bundle chính thức V2 (canonical Decimal fact sheet + M3b section bonus + lọc 30 mẫu Gold Test đóng băng):
python -m src.models.extractor export-bundles data/tv1-expanded-official/official_manifest.json `
  --m3a artifacts/n05-m3a-topk15/best.ckpt `
  --m3b artifacts/n05-m3b-sqrtpw-topk15/best.ckpt `
  --top-k 15 --token-budget 1024 `
  --fact-policy canonical_fact_sheet --m3b-section-bonus 0.1 `
  --output artifacts/tv2-official-bundles-v2
```

Khi xuất riêng gói `test-inputs` của TV1, truyền thêm `--frozen-test-manifest reports/tv4/frozen_test_v2_manifest.json` để lọc cứng đúng 30 `document_id` Gold Test đã đóng băng (kiểm tra khớp `company_id` và ghi kèm `frozen_test_manifest_sha256` vào `export_summary.json`).

Khi nhận gói của TV1, thay đường dẫn fixture bằng
`data/received-v2/preparation/artifact_manifest.json` và chọn thư mục đầu ra mới.
Exporter đọc từng `documents[].record_path` tương đối với manifest, kiểm tra
SHA-256, ID báo cáo và split. Mỗi split có bốn file JSONL, mỗi dòng là một
`EvidenceBundleV1`. Trường `requested_method` ghi phương pháp yêu cầu,
còn `method` ghi phương pháp đã dùng (TextRank có thể chuyển sang Lead-k).
`input_audit` ghi số token, ID câu và ID ô còn lại sau khi TV3 dựng đầu vào.
TV3 đọc các dòng có `input_audit.input_status == "OK"` bằng `render_evidence`;
TV4 dùng mọi dòng để thống kê, kể cả `NO_EVIDENCE` và `INPUT_DOES_NOT_FIT`.

`export_summary.json` ghi phiên bản và trạng thái nguồn, số báo cáo theo
split, số bundle theo trạng thái, checksum của manifest, checkpoint và từng
file JSONL. Thư mục kết quả chỉ xuất hiện khi hoàn thành mọi báo cáo.
Các bundle từ gói preparation phục vụ kiểm tra kỹ thuật; khi train TV3 cần
ghép với nhãn đã duyệt theo `document_id`.

### Đối chiếu ngân sách đầu vào với TV3

Chạy từ gốc repo, dùng tokenizer VinAI đã cấp quyền và hai checkpoint tương ứng.
Hai lệnh train dưới đây tạo checkpoint synthetic cho lần chạy thử đầu tiên.

```powershell
python -m src.models.extractor train --synthetic --config configs/extractor/smoke_cpu.json --tokenizer --output artifacts/budget-smoke-m3a
python -m src.models.extractor train --synthetic --config configs/extractor/smoke_cpu_m3b.json --tokenizer --output artifacts/budget-smoke-m3b
python -m src.models.extractor compare-budget tests/tv1/fixtures/document_record_v1.json --m3a artifacts/budget-smoke-m3a/best.ckpt --m3b artifacts/budget-smoke-m3b/best.ckpt --top-k 2 --output artifacts/tv2-budget.csv
```

Thay đường dẫn record để chạy trên báo cáo khác. CSV ghi token của các câu
TV2 đã chọn và token của toàn bộ đầu vào sau khi TV3 thêm hướng dẫn, metadata
và fact. Các cột `input_*` ghi ID thực sự được giữ; `omitted_*` ghi các ID bị bỏ.
Bộ dựng đầu vào và config lấy từ commit TV3 `5fb6807`.
Lệnh so sánh mặc định dùng ngân sách 1.024 token, tối đa 5 câu.
Với CLI baseline, thêm `--tokenizer` để bật bộ đếm VinAI. Infer và evaluate
tự đọc bộ đếm và ngân sách từ checkpoint đã train với tùy chọn này.
Recall trong validation đo trên câu TV2 chọn, trước bước đóng gói của TV3.

Config `smoke_cpu.json` chạy M3a. Config `smoke_cpu_m3b.json` dùng cùng seed
và siêu tham số, với `use_structural_features` bật. M3b nối 18 giá trị vào
embedding của mỗi câu trước BiLSTM. Vector gồm vị trí `source_order / số câu
trong tài liệu`, 5 cờ nhóm mục của TV1, mật độ chữ số, 3 cờ (đơn vị tiền
hoặc thang tiền, %, số trong ngoặc) và 8 cờ từ khóa tài chính. Mật độ dùng
số chữ số chia cho độ dài văn bản sau chuẩn hóa khoảng trắng. Các cửa sổ
chồng lấn dùng cùng vị trí và nội dung đầy đủ của câu gốc.

```powershell
python -m src.models.extractor train --synthetic --config configs/extractor/smoke_cpu.json --output artifacts/m3a-smoke
python -m src.models.extractor train --synthetic --config configs/extractor/smoke_cpu_m3b.json --output artifacts/m3b-smoke
python -m src.models.extractor infer tests/tv1/fixtures/document_record_v1.json --checkpoint artifacts/m3a-smoke/best.ckpt
python -m src.models.extractor infer tests/tv1/fixtures/document_record_v1.json --checkpoint artifacts/m3b-smoke/best.ckpt
```

Inference đọc chế độ từ checkpoint. Checkpoint cũ thiếu
`use_structural_features` được nạp theo M3a. Khi resume, dùng đúng chế độ
của lượt train trước. Các lệnh trên kiểm tra đường chạy bằng nhãn synthetic.

## Phát triển TV2 trên Windows và CUDA

Môi trường đã kiểm thử dùng Windows 11 24H2, RTX 4050 Laptop 6 GiB, driver NVIDIA
`621.47`, Python `3.12.16` và PyTorch `2.9.1+cu128`. CLI
`python -m src.models.extractor` xuất JSON UTF-8 cả khi stdout đi qua pipe
hoặc được chuyển hướng. Tiến trình đọc stdout cần giải mã theo UTF-8.

[Cấu hình laptop](../../configs/extractor/train_local_cuda.json) dùng BF16,
batch size 4 và accumulation 2. Lượt synthetic đã xác minh train, clipping,
resume và inference trên CUDA. Ở batch đầy, BF16 và FP32 đều cập nhật Adam,
còn FP16 với GradScaler mặc định bị overflow. Xem
[số đo, phạm vi và kết quả resume](PROGRESS.md#xác-minh-tv2-trên-windows-và-rtx-4050).

Chạy từ gốc repo trong PowerShell. Chọn một thư mục output mới ngoài Git.
`--epochs 1` giới hạn lượt smoke ở một epoch. Dùng `precision: "off"`
trong bản sao cấu hình nếu cần đối chiếu FP32 hoặc GPU đích chưa chạy được BF16.

```powershell
$python = './.venv/Scripts/python.exe'
$run = Join-Path ([IO.Path]::GetTempPath()) ('tv2-cuda-' + [guid]::NewGuid())
& $python -B -m src.models.extractor train --synthetic --config configs/extractor/train_local_cuda.json --epochs 1 --output $run
& $python -B -m src.models.extractor evaluate --synthetic --checkpoint (Join-Path $run 'best.ckpt') --device cuda --top-k 2 --token-budget 9
```

### Kiểm thử và coverage trên Windows

Bộ công cụ đã dùng gồm pytest `9.2.0`, pytest-cov `7.1.0`, coverage
`7.18.0`, Ruff `0.17.6` và mypy `2.4.1`. Coverage cần đo cả các
subprocess chạy CLI. Các lệnh bên dưới dùng cấu hình coverage cục bộ trong
`.venv` và quy tắc Ruff chỉ định trên dòng lệnh.

```powershell
$python = './.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
@('[run]', 'patch = subprocess') | Set-Content -Encoding ASCII .venv/coverage-tv2.ini
& $python -B -m pytest -q -p no:cacheprovider --cov=src.models.extractor --cov-config=.venv/coverage-tv2.ini --cov-report=term-missing tests/extractor
& $python -B -m pytest -q -p no:cacheprovider tests/extractor/test_baseline.py -k stdout_is_utf8
& $python -B -m ruff --isolated check --no-cache --select E4,E7,E9,F src/models/extractor tests/extractor
& $python -B -m ruff --isolated format --check --no-cache --line-length 100 src/models/extractor tests/extractor
& $python -B -m mypy src/models/extractor
& $python -B -m pip check
```

Lint pass với `E4,E7,E9,F` và format check pass ở 100 ký tự. Ruff `0.17.6`
với bộ luật mặc định báo 10 chẩn đoán. Với độ dài mặc định 88 ký tự,
format check báo 17 file cần định dạng lại. Thiết lập chung chờ TV5 thống nhất.

### Giữ checksum fixture trên Windows

Test SHA-256 đọc byte thô của fixture. Khi checkout với `core.autocrlf=true`
và fixture thiếu thuộc tính `eol`, Git có thể đổi LF thành CRLF. JSON vẫn
đọc được nhưng hash đổi. Dùng `git ls-files --eol -- <fixture>` để thấy
`i/lf` ở index và `w/crlf` ở working tree. Checkout đã xử lý sẽ hiện
`i/lf w/lf` và `git check-attr text eol -- <fixture>` cho `eol: lf`.

Quy tắc `.gitattributes` đề xuất cho TV5 duyệt chỉ áp dụng cho fixture này.

```gitattributes
tests/extractor/fixtures/document_record_v1.json text eol=lf
```

Trong lúc chờ, có thể dùng `.git/info/attributes` riêng của clone. Đoạn
sau in hash LF và CRLF để tái hiện khác biệt, rồi khôi phục byte của fixture
từ HEAD khi bản đang có chỉ khác kiểu xuống dòng. Giữ nguyên thay đổi đang
stage bằng cách kiểm tra index trước khi chạy.

```powershell
$python = './.venv/Scripts/python.exe'
$fixture = 'tests/extractor/fixtures/document_record_v1.json'
git diff --cached --exit-code HEAD -- $fixture
if ($LASTEXITCODE -ne 0) { throw 'Review the staged fixture before continuing.' }
$attributes = git rev-parse --git-path info/attributes
$rule = "$fixture text eol=lf"
if ($rule -notin (Get-Content -LiteralPath $attributes -ErrorAction SilentlyContinue)) {
    Add-Content -Encoding ASCII -LiteralPath $attributes -Value @('', $rule)
}
@'
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import sys

fixture = Path(sys.argv[1])
lf = check_output(["git", "show", f"HEAD:{fixture.as_posix()}"])
crlf = lf.replace(b"\n", b"\r\n")
print("LF  ", sha256(lf).hexdigest())
print("CRLF", sha256(crlf).hexdigest())
current = fixture.read_bytes()
if current != lf:
    if current != crlf:
        raise SystemExit("Review fixture changes before writing.")
    fixture.write_bytes(lf)
'@ | & $python -B - $fixture
if ($LASTEXITCODE -ne 0) { throw 'Fixture bytes need review.' }
git check-attr text eol -- $fixture
git ls-files --eol -- $fixture
Get-FileHash -Algorithm SHA256 -LiteralPath $fixture
```

SHA-256 mong đợi là
`cf32c65d0227d737fc9025416daac8f70b59b410e823f8f3f62c46f00cf33640`.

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

## Giai đoạn 3 — Training loop và checkpoint

Chạy từ thư mục gốc sau khi cài PyTorch theo hướng dẫn Giai đoạn 2.
Baseline CLI vẫn dùng thư viện chuẩn Python. Smoke train sinh record và
nhãn synthetic trong bộ nhớ, độc lập với fixture TV1 chưa gán nhãn.

```bash
# Train 2 epoch, tổng 12 batch train trên CPU
run_dir=$(mktemp -d /tmp/tv2-smoke.XXXXXX)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m src.models.extractor train \
  --synthetic --config configs/extractor/smoke_cpu.json --output "$run_dir"

# Tiếp tục từ cuối epoch 2 và chạy tới hết epoch 3
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m src.models.extractor train \
  --synthetic --config configs/extractor/smoke_cpu.json --output "$run_dir" \
  --resume --epochs 3
```

### Cách tính loss

- Tính cửa sổ phụ trách trước khi shuffle. Bỏ câu rỗng khi đo khoảng cách
  tới hai mép. Ưu tiên cửa sổ có khoảng cách tối thiểu lớn nhất, hòa thì
  lấy `start` nhỏ hơn. `owning_windows` dùng được cả khi không có nhãn,
  để bước inference sau này hợp nhất điểm theo cùng quy tắc.
- Loss dùng `BCEWithLogitsLoss` trên câu có token, có nhãn hợp lệ và
  thuộc cửa sổ phụ trách. Adam nhận gradient trung bình theo **số câu
  có nhãn** trong nhóm accumulation. Batch thiếu nhãn bỏ qua. Cả split
  train thiếu nhãn dừng với lỗi. Nếu train có đúng một lớp, dùng
  `pos_weight=1`. Khi có cả hai lớp, dùng số nhãn âm chia cho số nhãn
  dương, đếm mỗi ID đúng một lần.
- Dùng Adam, LR 0,001, batch size 4, 10 epoch, seed 42 và clip gradient
  norm 1,0 theo mặc định. Cấu hình smoke dùng hai epoch và model nhỏ.
  Validation chạy eval mode và dùng cùng trọng số BCE với train. Mỗi
  epoch in JSON gồm loss, số batch, số bước, số câu tính loss và gradient
  norm lớn nhất trước clipping.

### Checkpoint và giới hạn

`last.ckpt` lưu sau mỗi epoch đã hoàn tất. `best.ckpt` lưu khi validation
BCE giảm, đây là tiêu chí tạm thời. Mỗi file có SHA-256 kiểm tra trước
khi đọc. Dùng `load_checkpoint` để đọc định dạng TV2. File lưu model,
Adam, epoch, global step, config, vocabulary, fingerprint dữ liệu và
RNG Python/PyTorch, kèm CUDA RNG và scaler state khi dùng.

Resume dùng một thư mục riêng cho mỗi lượt train, với một tiến trình
ghi checkpoint. `--resume` đọc `last.ckpt`. Nếu file này hỏng hoặc mất, dùng
`--resume best` để chủ động quay về `best.ckpt` đã qua kiểm tra.
Cả hai cách bắt đầu từ epoch tiếp theo của checkpoint đã chọn. Có thể
tăng tổng số epoch. Các option khác, vocab, dữ liệu, loại thiết bị và phiên bản
PyTorch phải khớp. Đặt thư mục output ngoài repo hoặc trên kho lưu trữ
bền vững được nhóm duyệt. Checkpoint được ghi ở cuối epoch nên khi bị
ngắt giữa epoch sẽ chạy lại epoch đó.

Trong eval mode, với classifier tuyến tính và một context dùng chung,
phần đóng góp trực tiếp của context là cùng một độ dịch logit cho mọi
câu trong một cửa sổ. BiLSTM vẫn tạo hidden state riêng cho từng câu.
Cơ chế này có thể làm đổi điểm tuyệt đối hoặc điểm giữa các cửa sổ,
còn thứ hạng nội bộ do hidden state quyết định.

### Colab và dữ liệu chính thức

`configs/extractor/train_colab.json` dùng CUDA FP16, scaler và
accumulation 4. Có thể chọn `bf16` nếu GPU hỗ trợ, hoặc `off` cho
FP32. Cần kiểm tra CUDA/AMP trên GPU Colab trước lượt chạy chính thức.
Kết quả [smoke và resume trên CUDA laptop](PROGRESS.md#xác-minh-tv2-trên-windows-và-rtx-4050)
dùng cấu hình riêng.

Adapter `--manifest` là định dạng tạm của TV2. Mỗi
`documents[]` gồm `path` tới JSON TV1 và `split` là `train` hoặc
`validation`. Mỗi `labels[]` gồm `document_id`, `sentence_id`, `value`
(0/1) và `status: "reviewed"`. Đường dẫn tương đối tính từ file
manifest. Adapter yêu cầu record đủ điều kiện corpus chính và ít nhất
một câu có nhãn đã review và có token trong **mỗi tài liệu**. Các câu
khác chưa gán nhãn vẫn giữ mask tắt. Adapter chặn record test, tài liệu
synthetic, và trùng giữa train/validation theo công ty, công ty mẹ, ID
liên quan, checksum, nhóm revision/leakage hoặc chuỗi câu trùng sau
chuẩn hóa đơn giản. Kiểm tra gần trùng và cách ly test trên corpus
chính thức vẫn cần manifest và báo cáo kiểm tra split từ nhóm dữ liệu.

Khi TV1/TV4/TV5 bàn giao corpus, split và nhãn đã duyệt, chạy với
`--manifest /đường/dẫn/manifest.json` thay cho `--synthetic`, cấu hình
Colab và một thư mục output bền vững. Evaluation chính thức và quy tắc
đánh giá cuối vẫn thuộc giai đoạn sau.

## Giai đoạn 4 — Inference và evaluation

Chạy từ gốc repo với PyTorch đã cài. Ví dụ `run_dir` ở Giai đoạn 3
chứa checkpoint smoke.

```bash
python -B -m src.models.extractor infer \
  tests/extractor/fixtures/document_record_v1.json \
  --checkpoint "$run_dir/best.ckpt" --device cpu --top-k 2 --token-budget 9

python -B -m src.models.extractor evaluate --synthetic \
  --checkpoint "$run_dir/best.ckpt" --device cpu --top-k 2 --token-budget 9 \
  --output "$run_dir/metrics.json" --csv "$run_dir/metrics.csv"
```

`infer` nạp checksum, phiên bản, vocabulary, cấu hình cửa sổ và trọng số
từ checkpoint. CPU đọc được checkpoint huấn luyện trên CUDA vì inference
chỉ cần trọng số và vocabulary. Dùng `--device cuda` khi có GPU.
Checkpoint lỗi dừng rõ ràng. Model chạy eval/inference mode, dùng
`owning_windows` và sigmoid trên một logit/câu. Bundle giữ văn bản, ID,
trang, thứ tự và provenance sẵn có. Kết quả không có câu hợp lệ trả
`NO_EVIDENCE` cùng mã thoát 3 như baseline.

`evaluate` chạy Lead-k, TF-IDF/TextRank và BiLSTM trên cùng tài liệu
validation, cùng câu không rỗng, top-k và ngân sách. Bộ đếm tạm là số cụm
phân cách bằng khoảng trắng. Không đặt ngưỡng salience cho phép so sánh này.
TextRank có thể dùng fallback Lead-k nếu không có cạnh và báo phương pháp
thực tế ở từng tài liệu. Thời gian báo cáo gồm chấm điểm, chọn câu và tạo
bundle, bỏ qua khởi tạo/checkpoint load.

- TP là câu dương đã review và được chọn. FP là câu âm đã review và được
  chọn. FN là câu dương đã review bị bỏ sót. Câu được chọn nhưng chưa có
  nhãn được đếm và liệt kê riêng. Precision chỉ phản ánh tập câu được
  chọn có nhãn đã biết. Nhãn trên câu rỗng được báo là ngoài phạm vi.
- Báo cáo ghi `selected_reviewed` và `selected_reviewed_rate` theo
  tài liệu và theo phương pháp. Tỷ lệ bằng số câu chọn có nhãn chia cho
  tổng số câu chọn (`null` nếu chưa chọn câu nào). Precision là metric
  **có điều kiện trên phần đã có nhãn**, đặc biệt khi tỷ lệ này dưới 1.
- Micro cộng TP/FP/FN trên các tài liệu rồi tính metric. Macro lấy trung
  bình các tài liệu có metric xác định, kèm số tài liệu tham gia. Recall
  trong báo cáo cũng là Recall@token-budget vì selection đã áp ngân sách
  và top-k. Với mẫu số bằng 0, JSON trả `null`.
- Fact coverage chỉ dùng mục `gold_facts[]` trong manifest đánh giá,
  có `document_id`, `fact_id`, `evidence_ids`, `status: "reviewed"`
  và `evidence_status: "reviewed"`. Một fact được bao phủ khi mọi
  ID bằng chứng đã duyệt có trong các câu được chọn. Ô bảng chưa thể
  được chọn độc lập và việc cùng trang không tạo liên kết câu–ô.
  Candidate TV1 và fact chưa duyệt nằm ngoài mẫu số. Không có gold
  phù hợp thì coverage là `null`.
- Evaluation chính thức nhận `--manifest` theo adapter TV2, chỉ đọc
  tài liệu validation. Dòng train bị bỏ qua, dòng test bị từ chối.
  Trạng thái chưa review bị loại khỏi metric. JSON có tổng hợp và từng
  tài liệu. CSV có một dòng cho mỗi cặp phương pháp–tài liệu.

### Chọn checkpoint và chuẩn bị Colab

Cấu hình mặc định vẫn chọn theo validation BCE. Để chọn theo Recall,
thêm vào bản cấu hình train dùng cho lượt chạy mới:

```json
{
  "selection_metric": "recall_at_token_budget",
  "selection_top_k": 5,
  "selection_token_budget": 120
}
```

Tiêu chí là micro Recall@token-budget trên validation. Khi hòa, chọn
validation BCE thấp hơn, sau đó giữ epoch sớm hơn nếu vẫn hòa. Nếu
validation thiếu câu dương hợp lệ, Recall không xác định và chế độ này
chỉ lưu `last.ckpt`. Dùng cùng top-k và budget trong lệnh evaluate để
tái lập metric. Mọi lựa chọn checkpoint, hyperparameter và ngưỡng cần
dùng validation. Cấu hình lựa chọn là một phần kiểm tra khi resume.

Khi có bàn giao đã duyệt, sao chép `train_colab.json` ra kho dùng chung,
chốt các giá trị lựa chọn ở trên và dùng `train --manifest` theo hướng
dẫn Giai đoạn 3. Chạy tiếp `evaluate --manifest --checkpoint <best.ckpt>`
với top-k/budget tương ứng. PyTorch 2.9.1+cpu đã được kiểm tra trên Codex
Cloud. CUDA inference và AMP train cần smoke riêng trên GPU Colab.

| Phụ thuộc | Cần chốt |
|---|---|
| TV1 | Corpus đủ điều kiện, manifest split theo công ty, ID/trang/provenance ổn định và báo cáo chống leakage. |
| TV3 | Tokenizer BARTpho, cách chiếm chỗ của prefix/marker/facts, ngân sách đã render và khả năng đọc bundle. |
| TV4 | Nhãn câu đã review, quy tắc cho câu chưa gán nhãn, fact gold cùng liên kết câu/ô đã duyệt và test đóng băng. |
| TV5 | Duyệt adapter và schema bundle, quy ước split/checkpoint, kho artifact và test tích hợp. |

## Cấu trúc module và bàn giao TV2

| Module | Trách nhiệm |
|---|---|
| `records.py`, `tokenizer.py`, `dataset.py` | Kiểm record, vocab học trên train, cửa sổ chồng lấn, mask và quy tắc cửa sổ phụ trách. |
| `baselines.py`, `selection.py`, `evidence.py` | Lead-k/TextRank, chọn theo top-k/ngân sách và xuất bundle kèm provenance. |
| `model.py`, `train.py`, `training_data.py`, `checkpoint.py` | BiLSTM-Attention, masked BCE, adapter dữ liệu TV2 và checkpoint có checksum. |
| `infer.py`, `evaluate.py`, `__main__.py` | Chấm một logit mỗi câu, so sánh validation và cung cấp các lệnh CLI. |
| `configs/extractor/`, `tests/extractor/` | Config baseline, smoke CPU, CUDA laptop, Colab GPU và các test synthetic/fixture. |

### Trình tự trên Colab sau khi có bàn giao

1. Mở notebook GPU, checkout commit TV2 đã chốt, chạy các lệnh từ gốc repo.
   Dùng bản PyTorch CUDA tương thích runtime Colab và kiểm tra
   `torch.cuda.is_available()`. Dùng kho artifact được duyệt và giữ
   checkpoint bên ngoài checkout.
2. Chuẩn bị manifest chỉ gồm train/validation cùng nhãn đã review.
   Giữ split test do TV4 đóng băng ở ngoài lượt chọn model. Chốt
   `selection_metric`, top-k và token budget trên validation trước khi
   chạy config chính thức.
3. Chạy theo các lệnh dưới đây sau khi thay biến đường dẫn. Thêm
   `--resume` vào lệnh train nếu đã có `last.ckpt` hợp lệ. Có thể
   dùng `--resume best` để khôi phục từ checkpoint tốt nhất.

```bash
python -m src.models.extractor train --manifest "$manifest" \
  --config "$colab_config" --output "$runs"

python -m src.models.extractor infer "$document" --checkpoint "$runs/best.ckpt" \
  --device cuda --top-k "$top_k" --token-budget "$token_budget"

python -m src.models.extractor evaluate --manifest "$manifest" \
  --checkpoint "$runs/best.ckpt" --device cuda --top-k "$top_k" \
  --token-budget "$token_budget" --output "$runs/validation.json" \
  --csv "$runs/validation.csv"
```

### Checklist còn lại

- [ ] **TV1/TV4:** Bàn giao corpus đủ điều kiện, metadata/provenance ổn định,
  manifest theo công ty và báo cáo kiểm tra trùng/lệch split.
- [ ] **TV4:** Bàn giao nhãn câu đã review, fact gold có liên kết câu hoặc ô
  đã review, và split test đã đóng băng.
- [ ] **TV3/TV5:** Duyệt schema bundle và cách mang evidence ô bảng. Kiểm thử
  tokenizer BARTpho và ngân sách với đầu vào render đầy đủ, gồm marker,
  prefix và facts.
- [ ] **TV5/TV2:** Chốt adapter, phiên bản dependency, vị trí artifact và
  test tích hợp. Chạy smoke CUDA/AMP, kiểm tra resume và tải checkpoint
  ở môi trường đích.
- [ ] **TV2:** Chạy train chính thức trên corpus đã duyệt. Chọn checkpoint
  trên validation, ghi nhận cấu hình và giao checkpoint cùng báo cáo.
  Chạy đánh giá test theo lịch và quy trình đóng băng của nhóm.
