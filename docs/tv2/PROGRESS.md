# Tiến độ TV2

## N08-CLOSE — Bàn giao tích hợp

- N06, N07, N08 và N08-FIX đã hoàn thành về mặt kỹ thuật. Kết quả xác minh N08-FIX được nghiệm thu tại `b0d301b`. Review tích hợp của TV3, TV4 và TV5 vẫn đang chờ.
- E4 (`S0`) là cấu hình chính thức. S1 và S3a là ứng viên downstream để TV3 đánh giá khi có checkpoint.
- S4 đạt Micro-F1 30,9963% trong N08 lịch sử và 31,2423% khi replay. Trên cùng cache C2, mã N08 gốc và N08-FIX khớp evidence IDs, token và metric ở cả 32 tài liệu. Chênh lệch với lịch sử nằm ở một tài liệu và phù hợp với việc đổi một câu gần đồng hạng. Dữ liệu lịch sử hiện có chưa đủ để xác định nguyên nhân đảo hạng.
- Bundle cũ thiếu `source_fingerprint` vẫn dùng được cho renderer TV3. Khi đưa vào M4, tái xuất từ bản ghi nguồn đáng tin cậy bằng `extract_ranked` và cache E3 đã có với `top_k=15`, ngân sách 1.024 token, `section_bonus=0.10` và `canonical_fact_sheet`. Ghi ra tệp mới để pipeline kiểm tra fingerprint, provenance và facts.
- N09 đang chờ checkpoint BARTpho M3 fine-tuned của TV3. Xem [kết quả xác minh và ví dụ tái xuất](N08_OPTIMIZATION.md#14-xác-minh-n08-fix--replay-s4-và-tái-sử-dụng-bundle).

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

## Xác minh TV2 trên Windows và RTX 4050

Smoke GPU ngày 08-12-2026 dùng Acer Nitro ANV15-52, Intel Core 5 210H,
RAM 16 GiB, Windows 11 Home Single Language 24H2 build `26100.9711`,
RTX 4050 Laptop 6 GiB và driver NVIDIA `621.47`. Môi trường dùng Python
`3.12.16`, PyTorch `2.9.1+cu128`, pytest `9.2.0`, pytest-cov `7.1.0`,
coverage `7.18.0`, Ruff `0.17.6` và mypy `2.4.1`.

### Train và resume trên dữ liệu synthetic

Ba lượt cùng dùng CLI, seed 42, embedding 128, hidden size 64 mỗi hướng,
window/overlap/max tokens 128/32/128, batch size 4 và accumulation 2.
Mỗi lượt có 4 epoch, 12 batch train và 8 cập nhật Adam.

| Precision | Train BCE epoch 1 → 4 | Validation BCE epoch 1 → 4 | Gradient norm đỉnh trước clip |
|---|---:|---:|---:|
| FP32 | 0,459879 → 0,405759 | 0,442664 → 0,387393 | 0,220252 |
| FP16 | 0,459878 → 0,405757 | 0,442662 → 0,387399 | 0,220274 |
| BF16 | 0,459862 → 0,405749 | 0,442718 → 0,387401 | 0,220239 |

- Cả 14 tensor tham số thay đổi sau epoch 1. Kiểm tra riêng xác nhận
  `owning_windows` tính mỗi câu có nhãn trong vùng overlap đúng một lần,
  bỏ qua batch thiếu nhãn và cập nhật nhóm accumulation cuối. Với ngưỡng
  chẩn đoán `0,01`, norm giảm từ `0,422–0,453` xuống khoảng `0,010`.
  Trace FP16 ghi nhận `unscale → clip → Adam`. Ngưỡng của lượt train là `1,0`.
- `last.ckpt` và `best.ckpt` qua kiểm tra SHA-256. Nạp lại epoch 1 trên CUDA
  khôi phục trọng số, Adam, RNG Python/PyTorch/CUDA và scaler FP16. Ở epoch 2,
  cả lượt liên tục lẫn lượt resume có `global_step=4`. Trạng thái khớp chính
  xác và sai lệch tuyệt đối của logits, train BCE, validation BCE đều bằng 0
  trong đối chiếu này.
- CPU và CUDA nạp cùng checkpoint, xuất EvidenceBundleV1 và chọn cùng câu.
  Sai lệch tuyệt đối lớn nhất là `5,55e-5` logit và `1,37e-5` salience.
  Ca overlap trả 129 logits cho 129 câu hợp lệ duy nhất. Trên 4 tài liệu
  validation synthetic, CPU và CUDA cho cùng micro-F1 của Lead-k (0,50),
  TextRank (1,00) và BiLSTM-Attention (1,00).

### Thời gian và VRAM

Thời gian train được đồng bộ CUDA ở hai đầu và đo riêng với khởi tạo,
validation và checkpoint. ms/bước là thời gian train chia cho số lượt Adam
ở epoch 2–4. VRAM là đỉnh allocated/reserved của PyTorch, tính bằng MiB.
Phép thử batch đầy `4 × 128 × 128` gồm một batch warm-up và ba batch đo.

| Precision | Train 4 epoch (s) | ms/bước, epoch 2–4 | VRAM lượt CLI | Batch đầy (s) | VRAM batch đầy | Adam/overflow ở batch đầy |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1,624 | 31,54 | 36,0 / 40 | 0,147 | 84,4 / 90 | 2 / 0 |
| FP16 | 0,999 | 31,82 | 35,7 / 40 | 0,124 | 83,5 / 90 | 0 / 2 |
| BF16 | 1,076 | 29,90 | 35,7 / 40 | 0,132 | 84,4 / 90 | 2 / 0 |

FP16 mặc định cũng overflow ở warm-up và kết thúc với scale `8192`.
Đối chứng đổi initial scale thành `1024` chỉ trong script chẩn đoán cho
đủ 2 bước Adam và 0 overflow. Chọn BF16, batch 4 và accumulation 2 vì
chế độ này hoàn thành cập nhật ở cả hai kích thước và đã qua resume.
FP32 là mốc đối chiếu và phương án dự phòng. Mẫu đo ít nên các số thời gian
và VRAM chỉ mô tả workload synthetic đã chạy.

### Kiểm tra sau sửa encoding và việc còn lại

- Regression cp1252 tái hiện lỗi trước khi sửa và pass sau khi stdout của CLI
  dùng UTF-8. Đã kiểm tra pipe, chuyển hướng file và JSON trên fixture
  synthetic với `PYTHONUTF8=0`. Toàn bộ extractor đạt **86 test, 16 subtest
  và coverage 95% (948/1002)**. Ruff lint `E4,E7,E9,F`, format check ở 100
  ký tự, mypy và `pip check` pass. Ruff mặc định còn 10 chẩn đoán. PyTorch
  có một cảnh báo NumPy tùy chọn.
- [Cấu hình laptop và lệnh chạy lại](README.md#phát-triển-tv2-trên-windows-và-cuda)
  đã chạy CUDA BF16 một epoch với 3 batch train, 2 bước Adam và 0 overflow.
  Train/validation BCE lần lượt là `0,459862` và `0,442718`.
- Đề xuất chuẩn hóa một trình chạy smoke TV2 dùng `--synthetic`, nhận
  đường dẫn repo và thư mục output mới. Kiểm tra SHA-256, resume và so sánh
  logits nên có thể chạy độc lập. Phần móc vào training loop để đo timing,
  VRAM hoặc ép overflow nên để ở chế độ chẩn đoán riêng. Các script thử
  nghiệm hiện lưu cùng artifact cục bộ, ngoài Git.
- Trước khi train chính thức, cần corpus và nhãn đã review, báo cáo chống
  leakage, và phép đo throughput, VRAM, gradient trên batch có phân bố độ
  dài thực tế. Khi đó mới đo chất lượng trên validation và đánh giá test
  theo quy trình đóng băng của nhóm. Các kết quả hiện tại chỉ xác minh
  hoạt động của pipeline trên dữ liệu synthetic.

## M3a và M3b trên fixture TV1

- Đã chạy CLI train một epoch với nhãn synthetic, resume sang epoch 2 và
  nạp `best.ckpt` để suy luận trên `tests/tv1/fixtures/document_record_v1.json`.
  Cả M3a và M3b đều hoàn thành trên CPU với seed 42. M3b cũng hoàn thành
  trên CUDA BF16 dùng cấu hình laptop có bật `use_structural_features`.
- Nạp lại một checkpoint M3a tạo trước khi thêm cờ cấu hình. Trên cùng
  fixture và CPU, cả 5 logits trùng chính xác với giá trị đo trước khi sửa.
- So sánh chất lượng trích xuất trên báo cáo thật còn cần Verified Silver Train
  và validation đã review. Lệnh tái lập smoke CPU có trong [README](README.md#so-sánh-m3a-và-m3b-trên-fixture).

## Kiểm toán N02 & Thực nghiệm N05 trên gói TV1 mở rộng (`205 train / 32 validation`)

Kiểm chứng ngày `24-12-2026` trên gói `tv1-v2-fe90287adcf47561-expanded`
(`SHA-256 ZIP: 69b3e9b2b967999ce560d6413e5d3d583e667c751d84b829d00d39e0671ba665`,
`245/245` member checksum pass, `0` công ty trùng giữa `54` train / `7` validation / `10` test).
Chạy `load_training_data(..., window_size=128, overlap=32, max_tokens=128)` với PyTorch
`2.9.1+cu128` tái lập chính xác `tv2_fingerprint = dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd`
(`299.941` nhãn reviewed, `2.818` dương train / `436` dương val, `vocab = 178.446`, `2.699 / 461` cửa sổ).

### Cheapest Killing Test & Ablation có kiểm soát (`E1 → E4`) trên RTX 4050 BF16

- **Overfit sanity check (2 báo cáo thật `AAA_2020 + AAA_2021`, 30 bước Adam, `bf16`):**
  `M3a` giảm loss `1,368 → 0,054` (`16/16` TP), `M3b` giảm `1,357 → 0,040` (`16/16` TP,
  `struct_grad_norm = 0,0583`, đỉnh VRAM `91,9 / 124,0 MiB`, `0` overflow).
- **Đối chứng trên 32 báo cáo Validation (`top_k = 15`, `budget = 1.024` token `vinai/bartpho-syllable`, `seed = 42`, `10` epoch):**

| Cấu hình | Micro P | Micro R@1024 | Micro F1 | Macro F1 | Đủ 4 mục | Trúng trang BCTC chính | TB token |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1: Lead-k` | 1,46% | 1,61% | 1,53% | 1,36% | 0/32 (0,0%) | 0/32 (0%) | 366,7 |
| `M2: TextRank` | 3,79% | 3,21% | 3,48% | 3,46% | 11/32 (34,4%) | 28/32 (87,5%) | 814,0 |
| `E1: M3a` (BiLSTM thuần, `pw=89,98`, ep10) | 29,15% | 29,82% | 29,48% | 30,32% | 17/32 (53,1%) | 32/32 (100%) | 665,9 |
| `E2: M3b` (+18 Structural, `pw=89,98`, ep10) | 32,55% | 31,65% | 32,09% | 32,80% | 14/32 (43,8%) | 32/32 (100%) | 789,1 |
| `E3: M3b + pos_weight_mode="sqrt"` (`pw=9,49`, ep9) | 34,08% | 34,86% | 34,47% | 34,55% | 21/32 (65,6%) | 32/32 (100%) | 721,9 |
| **`E3 + E4: M3b + sqrt pw + section_bonus=0,10`** | **34,07%** | **35,55%** | **34,79%** | **35,01%** | **27/32 (84,4%)** | **32/32 (100%)** | **702,6** |

- **Kết quả âm đã loại bỏ (báo cáo trung thực):** Phạt trùng lặp từ vựng Jaccard (`δ = 0,15`) làm tụt Micro F1 của `M3b` từ `32,09%` xuống `28,95%` (`-3,14%`) do các câu BCTC hợp lệ chia sẻ tự nhiên thuật ngữ tài chính; do đó đã loại bỏ `δ`, chỉ tích hợp `pos_weight_mode="sqrt"` và `selection_section_bonus=0,10` (bất biến trên `γ ∈ {0,05; 0,10; 0,20}`).
- **Checkpoint cục bộ (ngoài Git tại `artifacts/`):**
  - `M3a` (`E1`, ep10): `artifacts/n05-m3a-topk15/best.ckpt` (`SHA-256: 1a7c2f00f06f72fe03b8a32b025d81cfe2eadb344e98eb4a31e5f56a035a1297`)
  - `M3b` (`E2`, ep10): `artifacts/n05-m3b-topk15/best.ckpt` (`SHA-256: c6100a5557dba424c0a37553a2f501e1f1359e644beccff6860165b412c8c8a7`)
  - `M3b + sqrt pw` (`E3`, ep9 — khuyến nghị bàn giao): `artifacts/n05-m3b-sqrtpw-topk15/best.ckpt` (`SHA-256: 879f0303801381567059bbbbbceeacffb32c4ebbdc68a986407186c95be41e21`)

## Xuất chính thức 3 Split (`205 train / 32 validation / 30 frozen Gold Test`) & Kiểm toán Probe 1

Sau khi nhóm đóng băng manifest 30 mẫu Gold Test V2 (`reports/tv4/frozen_test_v2_manifest.json`, SHA-256 file: `20bde8bd5a05ae919032d7aa5401214dea4e05b9df44dfc0c4c5c0ac8296ac31`, `10` doanh nghiệp độc lập hoàn toàn với `54` train và `7` validation), toàn bộ `EvidenceBundleV1` của 4 phương pháp (`lead-k`, `textrank`, `M3a`, `M3b`) được xuất cố định ở `top_k = 15`, `token_budget = 1.024` token `vinai/bartpho-syllable`, `fact_policy = "canonical_fact_sheet"` và `m3b_section_bonus = 0,10` (không tinh chỉnh lại bất kỳ tham số nào trên tập Test).

- **Sửa lỗi âm thầm (silent bug) trước khi bàn giao:** Khử trùng lặp `canonical_source_facts()` theo đúng loại bảng chuẩn (`income_statement` / `balance_sheet` / `cash_flow_statement`, loại bỏ dòng dự phòng & LNST chưa phân phối, bắt buộc YoY tính trên cùng một hàng bảng và sắp ưu tiên `revenue / profit / YoY / Margin` lên đầu), đồng thời xử lý hậu tố `"YYYY-FY"`. Mỗi báo cáo giữ gọn trung bình **`29,9` fact `Decimal` cốt lõi** (gồm **`5,6` chỉ số YoY `%`** và **`3,7` chỉ số Margin `%`**), đưa **`Probe 1 Gold Fact Recall@1024` trên 32 bài Validation đạt `44,07%`** và giữ `100%` doanh thu/lợi nhuận gộp + YoY lọt vào khung `1.024` token của `render_evidence()`. (Trên Validation, `TextRank` có `1/32` mẫu bị `INPUT_DOES_NOT_FIT` do chọn 1 câu dài chạm đúng trần `1.024` token; `Lead-k`, `M3a`, `M3b` đều đạt `32/32 OK`).
- **Kiểm toán không rò rỉ nhãn (zero-leakage diagnostics) trên 30 báo cáo Gold Test đóng băng (`10` công ty chưa từng thấy):**

| Cấu hình trên 30 Gold Test | `NO_EVIDENCE` | Render `OK <= 1024` | Trúng trang bảng BCTC chính | Đủ 4 mục BCTC (`KQKD+CĐKT+LCTT+TM`) | Probe 1 Section Cov (từ khóa TV4) | TB câu chọn | TB token BARTpho hoàn chỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1: Lead-k` | 0/30 | 30/30 (100%) | 0/30 (0,0%) | 0/30 (0,0%) | 0/30 (0,0%) | 15,0 | 1.008,4 |
| `M2: TextRank` | 0/30 | 30/30 (100%) | 25/30 (83,3%) | 4/30 (13,3%) | 0/30 (0,0%) | 12,5 | 996,0 |
| `M3a` (BiLSTM thuần) | 0/30 | 30/30 (100%) | 30/30 (100,0%) | 14/30 (46,7%) | 4/30 (13,3%) | 13,2 | 1.001,4 |
| **`M3b` (+18 Structural + `sqrt pw` + `bonus=0,10`)** | **0/30** | **30/30 (100%)** | **30/30 (100,0%)** | **21/30 (70,0%)** | **2/30 (6,7%)** | **13,6** | **1.000,4** |

- **Gói bàn giao cục bộ đã kiểm SHA-256 (`artifacts/tv2-handoff-v2-complete/`):**
  - `bundles/test/lead-k.jsonl` (`30` dòng): `60746cb88fe1bcf1fb9290776903faee50ba9c0b8428e921b578676c60a93267`
  - `bundles/test/textrank.jsonl` (`30` dòng): `2ee838447888266ee70e2daffedff6df7121d73d9bf123c078d5000bde8f892c`
  - `bundles/test/M3a.jsonl` (`30` dòng): `6494616922d842b75e4252b392b2d89987b9d4510f0bd4ebe298f1146b79bfbb`
  - `bundles/test/M3b.jsonl` (`30` dòng): `e1e4c88f8d670064e0648a1c7c4a09bf2490191e605709bb0e676dc6cf323d15`
