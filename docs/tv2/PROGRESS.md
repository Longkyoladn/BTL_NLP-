# Tiến độ TV2

## Giai đoạn 0 và 1

- Nhánh `feat/extractor-tv2` được tạo từ `main` tại `9b38288`.
- Đã có bộ đọc record, Lead-k, TF-IDF/TextRank, bộ chọn theo ngân sách và CLI
  xuất EvidenceBundle bản nháp.
- Đã kiểm thử trên Codex Cloud với Python 3.12.14. `unittest` chạy 23 test,
  tất cả pass. Coverage dòng của module extractor là 93% (172/184). Ruff
  lint, Ruff format check và mypy đều pass.

| Chạy CLI trên fixture TV1 | Câu đã chọn theo thứ tự nguồn | Token tạm tính | Mã thoát |
|---|---|---:|---:|
| Lead-k, k=2, budget=25 | `p1-s1`, `p1-s2` | 17 | 0 |
| TextRank, k=2, budget=25 | `p1-s1`, `p2-s1` | 24 | 0 |
| Lead-k, budget=1 | `NO_EVIDENCE` | 0 | 3 |

Fixture là dữ liệu tổng hợp chưa gán nhãn. Kết quả trên xác minh cách chạy,
thứ tự và ngân sách của CLI. Chất lượng trích xuất cần được đo trên dữ liệu
đã duyệt.

## Review trước Giai đoạn 2

- Đã sửa điều kiện hội tụ TextRank, loại câu trắng trước khi tính điểm,
  xác thực span thiếu marker tọa độ và giữ dấu nguồn gốc trang.
- `pytest` pass 28 test và 16 subtest. Coverage dòng đạt 94% (176/187).
  Ruff lint, Ruff format check và mypy đều pass.
- Benchmark CPU đo xếp hạng và chọn câu trên nội dung tổng hợp sinh trong
  bộ nhớ. Mỗi cấu hình chạy ba lần trong tiến trình riêng, báo trung vị
  thời gian và RSS đỉnh của TextRank, tính cả Python.

| Câu | Từ vựng giữa các câu | Lead-k | TextRank | RSS đỉnh TextRank |
|---:|---|---:|---:|---:|
| 1.000 | 4 nhóm chủ đề | 0,8 ms | 0,73 s | 16,38 MiB |
| 1.500 | 4 nhóm chủ đề | 0,8 ms | 1,68 s | 18,75 MiB |
| 1.500 | Hầu hết từ xuất hiện trong mọi câu | 8,2 ms | 5,89 s | 25,12 MiB |

TextRank giữ đồ thị thưa trong bộ nhớ. Thời gian tính cạnh vẫn tăng
khi nhiều câu chia sẻ cùng từ. Số đo dùng dữ liệu tổng hợp và chỉ bao
gồm xếp hạng, chọn câu.

## Cần phối hợp

- TV3/TV4/TV5 chốt ngân sách BARTpho, cách mang fact từ ô bảng và schema chung.
- Corpus đủ điều kiện và nhãn đã duyệt là đầu vào cho giai đoạn huấn luyện
  và đánh giá chính thức.

## Giai đoạn 2

- Đã thêm tokenizer, vocabulary train-only, dataset cửa sổ, collate/mask
  và BiLSTM-Attention. Baseline cũ giữ nguyên.
- Trên Python 3.12.14 và PyTorch 2.9.1+cpu, pytest pass **37 test và 16 subtest**.
  Coverage dòng toàn module extractor đạt **96% (356/372)**. Ruff lint
  và Ruff format pass. mypy pass cho 9 file nguồn. PyTorch báo NumPy chưa
  được cài. Forward/backward trên tensor CPU chạy thành công.
- Forward riêng trên fixture TV1 đo được 45 token trong vocab và
  121.985 tham số. Batch có shape đầu vào `[2, 4, 16]`, logits và
  attention cùng shape `[2, 4]`. Kiểm tra backward dùng nhãn quy ước
  trên ví dụ synthetic riêng, không dùng fixture TV1 làm gold.
- Còn chờ corpus đủ điều kiện, split và nhãn đã duyệt từ TV1/TV4/TV5.
  Training loop cần xử lý câu lặp giữa các cửa sổ khi tính loss, và
  inference cần quy tắc hợp nhất điểm. Contract bundle và ngân sách
  BARTpho vẫn theo các mục phối hợp ở trên.

## Review trước Giai đoạn 3

- Tokenizer giữ dấu tiếng Việt và các cụm số có dấu âm, phần trăm, ngoặc
  kế toán hoặc khoảng trắng nhóm nghìn. Đã sửa hai ca `2024 125` bị gộp
  và `1-2` bị hiểu thành hai số với số thứ hai âm. Cụm như `12 345`
  vẫn được giữ chung theo quy ước nhóm nghìn. Tokenizer giữ biểu diễn
  văn bản và không xác minh giá trị số hay bố cục bảng.
- Vocab tiếp tục fit theo split train và dùng lại nguyên ID cho
  validation/test. Đã thêm kiểm tra từ chối record trùng `document_id`
  để tránh trộn nội dung của cùng ID vào vocab. Collate báo lỗi nếu số
  câu, mảng token và mảng nhãn không khớp.
- Các test mới kiểm tra cửa sổ 128 câu, overlap 32 ở đúng biên và tới
  1.501 câu synthetic, giữ metadata và bao phủ mọi câu. Kiểm tra
  pooling bằng trung bình embedding các token hợp lệ. Trong một bước
  SGD kiểm thử trên nhãn synthetic, gradient hữu hạn và tham số thay
  đổi ở embedding, BiLSTM, hai lớp attention và classification head.
  Hàng PAD giữ nguyên. Test cũng xác nhận padding và câu rỗng giữa
  cửa sổ không làm đổi logits hoặc attention của câu hợp lệ.
- PyTorch 2.9.1+cpu. Pytest pass **45 test và 16 subtest**, coverage
  extractor **96% (362/378)**. Ruff lint/format, mypy và `pip check`
  pass. PyTorch có một cảnh báo tùy chọn về NumPy khi import.
  Pipeline tensor CPU không cần NumPy nên chưa thêm dependency.

### Quy tắc đề xuất cho cửa sổ chồng lấn

- **Loss:** trước khi shuffle, chọn một cửa sổ phụ trách mỗi
  `(document_id, sentence_id)` có nhãn và token hợp lệ. Với vị trí
  `i` trong cửa sổ dài `n` câu thật, so sánh
  `min(i, n - 1 - i)` và chọn giá trị lớn nhất. Nếu hòa, chọn cửa sổ
  có `start` sớm hơn. Chỉ tính BCE trên nhãn thuộc cửa sổ phụ trách
  và đã qua `label_mask`; các lần xuất hiện còn lại vẫn cung cấp
  ngữ cảnh. Bỏ qua bước loss khi batch không có nhãn hợp lệ.
- **Inference:** dùng cùng quy tắc chọn cửa sổ và giữ một logit mỗi
  ID câu. Chuyển logit đó thành salience bằng sigmoid, rồi chuyển câu
  và điểm cho `selection.py` và `evidence.py`. Attention weight
  vẫn chỉ mô tả ngữ cảnh cục bộ của từng cửa sổ.

Hai quy tắc trên là hướng triển khai cho giai đoạn sau.

## Giai đoạn 3

- Đã thêm chọn cửa sổ phụ trách trước shuffle, Adam, masked BCE,
  accumulation, clip gradient, validation và checkpoint có SHA-256.
  Khoảng cách đến mép chỉ đếm câu có token. Adapter manifest reviewed
  là định dạng tạm ở TV2.
- Smoke CLI trên Codex Cloud, Python 3.12.14, PyTorch 2.9.1+cpu,
  seed 42, một thread. Nhãn synthetic có 24 câu dương và 12 câu âm
  duy nhất ở train, nên `pos_weight=0.5`. Mỗi epoch tính loss trên
  đúng 36 câu train và 12 câu validation.

| Epoch | Batch train | Bỏ qua | Bước Adam | Train BCE | Validation BCE | Gradient norm đỉnh trước clip |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 0 | 6 | 0,464331 | 0,461520 | 0,110236 |
| 2 | 6 | 1 | 5 | 0,460679 | 0,456076 | 0,099491 |

- Validation BCE trước huấn luyện là **0,467811**. Checkpoint tốt nhất là
  epoch 2. Sau resume từ cuối epoch 1, trạng thái model, Adam và RNG
  khớp chính xác với lượt chạy liên tục. Sai lệch logits lớn nhất trong
  eval mode là **0,0**. Checkpoint bị sửa một byte bị từ chối.
- Overfit riêng trên một batch có 3 nhãn synthetic. Với model nhỏ,
  LR 0,03, không dropout, BCE không trọng số giảm từ **0,689741**
  xuống **0,002124** sau 30 bước Adam. Dấu logit khớp **3/3** nhãn.
  Gradient norm đỉnh trước clip là **0,273616**, hữu hạn.
- Pytest pass **54 test và 16 subtest**, coverage **94% (653/698)**.
  Ruff lint/format, mypy (12 file nguồn) và `pip check` pass.
  Baseline CLI vẫn chạy trong Python không cài PyTorch. PyTorch CPU
  có một cảnh báo import về NumPy tùy chọn.
- Colab còn cần corpus đủ điều kiện, split/nhãn đã review, kho lưu
  checkpoint bền vững và một lần chạy xác minh CUDA/AMP. Các kết quả
  trên dùng dữ liệu synthetic để kiểm tra cơ chế huấn luyện.

## Review trước Giai đoạn 4

- Reviewed manifest yêu cầu mỗi tài liệu đủ điều kiện có ít nhất một
  câu có token và nhãn đã review. Các câu chưa gán nhãn vẫn được mask
  khỏi loss. Chặn record synthetic và split test. Kiểm tra overlap
  train/validation qua ID, công ty/công ty mẹ, tài liệu liên quan,
  checksum, nhóm revision/leakage và chuỗi câu trùng sau chuẩn hóa.
  Dò gần trùng và kiểm tra test holdout trên corpus thật còn cần báo cáo
  split được nhóm duyệt.
- `--resume best` cho phép quay về best checkpoint. Đã thử làm hỏng
  `last.ckpt`, chạy lại từ best ở cuối epoch 1 và so với lượt liên tục.
  Model, optimizer và RNG khớp chính xác ở cuối epoch 2. Resume từ
  last vẫn báo checksum sai. Thay vocab, config hoặc fingerprint dữ
  liệu đều bị từ chối.
- Kiểm tra BCE bằng tính tay, mỗi câu hợp lệ tính loss một lần và đếm
  `pos_weight` từ train. Test thêm validation eval/no-grad và trung
  bình theo câu, accumulation nhóm cuối, unscale/clip bằng GradScaler
  CPU, batch không nhãn và xử lý gradient tràn. CUDA, autocast
  FP16/BF16 và RNG/scaler trên GPU chưa kiểm thử.
- Smoke CPU chạy lại 12 batch, bỏ 1 batch thiếu nhãn, 11 bước Adam.
  Train BCE qua hai epoch 0,464331 → 0,460679 và validation BCE
  0,461520 → 0,456076. Overfit riêng lặp lại 0,689741 → 0,002124
  sau 30 bước, đúng 3/3 nhãn synthetic.
- PyTorch 2.9.1+cpu. Pytest pass **70 test và 16 subtest**, coverage
  **95% (676/714)**. Ruff lint, Ruff format, mypy và `pip check` pass.
  Cảnh báo NumPy tùy chọn vẫn xuất hiện khi import PyTorch. Baseline
  CLI còn chạy bằng Python không cài torch. Kiến trúc model giữ nguyên.

## Giai đoạn 4

- Inference CPU nạp checkpoint có SHA-256, kiểm tra version và trọng số
  BiLSTM-Attention, dùng vocabulary đã lưu. Checkpoint Giai đoạn 3
  được đọc lại thành công. Eval/inference mode và `owning_windows`
  tạo đúng một logit mỗi câu hợp lệ. Test xác nhận trọng số giữ nguyên,
  thay batch size không làm đổi logits ngoài sai số số học, và đầu ra
  giữ metadata nguồn.
- Evaluation so ba phương pháp trên cùng tài liệu, top-k và ngân sách.
  Tách câu đã có nhãn và câu chưa biết nhãn. Metric mẫu số 0 là
  `null`. Fact coverage cần fact gold và liên kết evidence đã review.
  JSON có số đo theo tài liệu, micro/macro và thống kê token, thời gian,
  `NO_EVIDENCE`. CSV có một dòng theo tài liệu và phương pháp.
- Pipeline CPU synthetic train hai epoch rồi infer/evaluate. Validation
  gồm 4 tài liệu, 8 câu dương, 4 câu âm và 4 câu chưa gán nhãn trong
  phạm vi câu không rỗng. Cùng top-k 2, budget 9 token theo khoảng trắng,
  không đặt ngưỡng salience. Micro và macro bằng nhau trong lượt này.

| Phương pháp | Precision | Recall@9 | F1 | Câu chọn chưa có nhãn | Tổng token |
|---|---:|---:|---:|---:|---:|
| Lead-k | 0,50 | 0,50 | 0,50 | 0 | 36 |
| TF-IDF/TextRank | 1,00 | 1,00 | 1,00 | 0 | 32 |
| BiLSTM-Attention | 1,00 | 0,50 | 0,667 | 4 | 28 |

- Cả ba phương pháp có `NO_EVIDENCE` rate 0/4 và fact coverage
  `null`. BiLSTM có precision 1,00 trên những câu được chọn **có
  nhãn**. Bốn câu được chọn chưa biết nhãn nằm ngoài phép tính này.
  Kết quả synthetic chỉ dùng để kiểm chứng pipeline.
- Cấu hình chọn best trong lượt smoke dùng micro Recall@9, ưu tiên
  validation BCE thấp hơn khi hòa rồi epoch sớm hơn. Hai epoch cùng
  Recall@9 = 0,50. Epoch 2 được chọn do BCE 0,456076 thấp hơn 0,461520.
- Pytest pass **79 test và 16 subtest**, coverage **94% (923/981)**.
  Ruff lint/format, mypy (14 file nguồn) và `pip check` pass.
  Baseline CLI đã chạy trong Python không cài PyTorch. Kết quả train,
  infer và evaluate đã xác minh trên PyTorch 2.9.1+cpu. CUDA inference
  và AMP train chưa chạy trên GPU. Chưa đánh giá corpus test chính thức.

## Review bàn giao phần cốt lõi

- Audit inference xác nhận nạp vocab đã lưu, kiểm tra SHA-256 và chạy
  eval/inference mode. Chỉ chấm mỗi câu ở cửa sổ phụ trách, bỏ padding
  và câu rỗng. Đã thêm kiểm tra shape logits và regression cho điểm
  không hữu hạn. Batch size khác nhau cho kết quả ổn định trong sai số
  số học. Trọng số, thứ tự và provenance được giữ.
- Checkpoint có version sai kiểu hoặc payload không đọc được trả lỗi
  rõ ràng. CLI chặn output trùng checkpoint, đầu vào trực tiếp hoặc
  output còn lại. Không fallback khi checkpoint hỏng.
- Evaluation ghi thêm số và tỷ lệ câu được chọn đã có nhãn ở từng
  tài liệu và tổng hợp. Precision là metric có điều kiện trên phần
  đã có nhãn. Test tính tay xác nhận precision/recall/F1, micro/macro,
  `null` khi mẫu số 0, fact có evidence đã review, `NO_EVIDENCE`
  và TextRank ghi phương pháp thực tế khi fallback.
- Smoke CPU resume từ epoch 1 hoàn thành epoch 2 với 11 bước Adam,
  validation BCE 0,456076, Recall@9 = 0,50. Test xác nhận resume giữ
  metric tốt nhất và giữ epoch sớm hơn khi hòa cả Recall và BCE.
  Checkpoint Giai đoạn 3 thật từ smoke cũ được load/infer, rồi resume
  bằng chế độ BCE tới epoch 3 ở một thư mục tạm riêng.
- Evaluation lại dùng top-k 2 và budget 9 trên 4 tài liệu synthetic.
  Lead-k và TextRank chọn 8/8 câu có nhãn. BiLSTM chọn 4/8 câu có
  nhãn (50%), nên precision có điều kiện 1,00 không mô tả bốn câu
  chưa có nhãn. Chỉ số synthetic dùng để kiểm tra pipeline.
- PyTorch 2.9.1+cpu, **85 test và 16 subtest pass**, coverage
  **95% (944/998)**. Ruff lint/format, mypy (14 file nguồn) và
  `pip check` pass. Baseline CLI chạy trong Python thiếu PyTorch.
  CUDA inference và AMP trên GPU vẫn chờ xác minh.
- README có sơ đồ module, lệnh train/infer/evaluate cho Colab và
  checklist bàn giao còn lại. Test chính thức chờ corpus và split
  được nhóm duyệt.
