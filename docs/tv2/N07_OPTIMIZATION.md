# Báo cáo Tối ưu hóa Mô hình Thực nghiệm N07 & Đề xuất Thiết kế N08 — TV2 (BiLSTM-Attention Extractor)

- **Phụ trách:** Nguyễn Xuân Bảo (`TV2 — BiLSTM-Attention Evidence Extractor`)
- **Commit cơ sở (`main`):** `e9f89d8eb02c84ba9db79a740074861844eefff1`
- **Nhánh làm việc:** `feat/tv2-n06-n07-optimization` (tiếp nối sau commit N06-E `7d8256e`)
- **Báo cáo kiểm chứng nền tảng đi kèm:** [N06_VERIFICATION.md](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/docs/tv2/N06_VERIFICATION.md)
- **Phần cứng thực nghiệm:** NVIDIA GeForce RTX 4050 Laptop GPU (`6.140,5 MiB` VRAM, `BF16`), Python `3.12.16`, PyTorch `2.9.1+cu128`, Transformers `4.57.6`.
- **Nguyên tắc chống rò rỉ:** Mọi thử nghiệm N07-A/B/C/D/E **chỉ đánh giá trên 32 tài liệu Validation** (`7` công ty). Tập **Frozen Gold Test (`30` tài liệu, `10` công ty)** tuyệt đối không được mở hay dùng để chọn siêu tham số.

---

## 1. Thiết kế Khoa học & Bất biến Thực nghiệm

Toàn bộ các lượt chạy trong N07 tuân thủ nghiêm ngặt quy tắc **thay đổi mỗi lần đúng một biến số** so với cấu hình huấn luyện thực tế đã xác minh từ checkpoint `E3` (`artifacts/n05-m3b-sqrtpw-topk15/best.ckpt`):

- **Bất biến cố định:**
  - Dataset: `tv1-v2-fe90287adcf47561-expanded` (`fingerprint = dd9645662b96f9c0eb99c0e70df79d1a61840059ac140628e45ba0b889691efd`, `205` Train / `32` Validation, `vocab_size = 178.446`, `2.699 / 461` cửa sổ `W=128, O=32, max_tokens=128`).
  - Seed vòng screening: `42`; số epoch: `10`; `batch_size = 4`, `accumulation_steps = 2` (effective batch `8`), `gradient_clip = 1,0`, `precision = "bf16"`.
  - Đặc trưng cấu trúc tài chính: `use_structural_features = true` (`18` chiều + `embedding_dim = 128` → `146` chiều đầu vào BiLSTM).
  - Trọng số lớp dương: `pos_weight_mode = "sqrt"` (`pos_weight = sqrt(253.570 / 2.818) = 9,485898`).
  - Quy tắc chọn `best.ckpt` trong lúc train: `selection_metric = "recall_at_token_budget"` với `selection_top_k = 15`, `selection_token_budget = 1024`, `selection_tokenizer = "vinai/bartpho-syllable"`, `selection_section_bonus = 0,0` (khớp chính xác quy tắc đã chọn epoch 9 của `E3`), sau đó chấm đầy đủ ở `section_bonus ∈ {0,00; 0,10; 0,20}` cùng compact renderer TV3 đã sửa lỗi tràn ngân sách.

---

## 2. N07-A — Tối ưu Chiến lược Chọn Câu Không Cần Huấn luyện Lại (Cached `E3` Logits)

- **Giả thuyết đăng ký trước (`H-N07A`):** Do `render_evidence()` chèn khối `header + [Số liệu tài chính]` trước khi điền câu văn theo `source_order`, việc giảm `top_k` xuống `10` có thể cải thiện Precision sau render bằng cách loại câu đuôi điểm thấp, hoặc tăng `top_k` lên `20` có thể cung cấp thêm câu ngắn lọt vào phần ngân sách còn lại; trong khi `section_bonus` điều chỉnh độ phủ 4 mục BCTC.
- **Tiết kiệm tài nguyên:** Logits của `E3` trên 32 tài liệu Validation được tính 1 lần duy nhất trên CUDA (`9,483s`) và cache tại `artifacts/n07-optimization/e3_val32_logits_cache.json`; toàn bộ 12 điểm lưới chạy xong chỉ trong ~`24s` mà không lặp lại forward pass. Chi tiết lưu tại [n07a_inference_grid.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n07-optimization/n07a_inference_grid.json).

| `top_k` | `section_bonus` | Pre-render P / R / Micro F1 | Post-render P / R / Micro F1 | Post Macro F1 | Mandatory Fact R (Post) | TV1 4-Sec Cov (Pre / Post) | TV4 4-Role Cov (Pre / Post) | TB / Max Token Render | Câu / Fact Bị Lược | Latency Chọn+Render (`ms/doc`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `0,00` | `38,02 / 27,29 / 31,78%` | `38,49 / 25,69 / 30,81%` | `30,85%` | `80,80%` | `50,00 / 46,88%` | `6,25 / 6,25%` | `865,7 / 1.022` | `22 / 0` | `36,6` |
| `10` | `0,05` | `38,10 / 27,52 / 31,96%` | `38,78 / 26,15 / 31,23%` | `31,46%` | `80,80%` | `75,00 / 65,62%` | `6,25 / 6,25%` | `867,0 / 1.017` | `21 / 0` | `38,1` |
| `10` | `0,10` | `37,78 / 27,29 / 31,69%` | `38,44 / 25,92 / 30,96%` | `31,26%` | `80,80%` | `81,25 / 71,88%` | `6,25 / 6,25%` | `867,8 / 1.017` | `21 / 0` | `39,2` |
| `10` | `0,20` | `38,10 / 27,52 / 31,96%` | `38,78 / 26,15 / 31,23%` | `31,47%` | `80,80%` | `87,50 / 78,12%` | `6,25 / 6,25%` | `868,1 / 1.017` | `21 / 0` | `38,0` |
| `15` | `0,00` (`E3`) | `34,08 / 34,86 / 34,47%` | `33,88 / 28,67 / 31,06%` | `31,08%` | `80,80%` | `65,62 / 46,88%` | `15,62 / 9,38%` | `948,0 / 1.023` | `77 / 0` | `45,6` |
| `15` | `0,05` | `34,14 / 35,55 / 34,83%` | `34,40 / 29,59 / 31,81%` | `32,22%` | `80,80%` | `81,25 / 56,25%` | `15,62 / 9,38%` | `957,3 / 1.023` | `79 / 0` | `64,2` |
| **`15`** | **`0,10` (`E4`)** | **`34,07 / 35,55 / 34,79%`** | **`34,31 / 29,59 / 31,77%`** | **`32,19%`** | **`80,80%`** | **`84,38 / 59,38%`** | **`15,62 / 9,38%`** | **`957,7 / 1.023`** | **`79 / 0`** | **`71,4`** |
| `15` | `0,20` | `34,29 / 35,78 / 35,02%` | `34,57 / 29,82 / 32,02%` | `32,37%` | `80,80%` | `87,50 / 62,50%` | `15,62 / 9,38%` | `957,5 / 1.023` | `79 / 0` | `67,7` |
| `20` | `0,00` | `29,23 / 38,07 / 33,07%` | `28,84 / 28,44 / 28,64%` | `28,70%` | `80,80%` | `75,00 / 59,38%` | `18,75 / 6,25%` | `975,5 / 1.024` | `138 / 0` | `60,8` |
| `20` | `0,05` | `29,26 / 38,99 / 33,43%` | `29,79 / 29,59 / 29,69%` | `30,06%` | `80,80%` | `84,38 / 62,50%` | `18,75 / 6,25%` | `985,6 / 1.024` | `148 / 0` | `90,9` |
| `20` | `0,10` | `29,21 / 38,99 / 33,40%` | `29,72 / 29,59 / 29,66%` | `30,03%` | `80,80%` | `87,50 / 65,62%` | `18,75 / 6,25%` | `986,0 / 1.024` | `148 / 0` | `94,7` |
| `20` | `0,20` | `29,21 / 38,99 / 33,40%` | `29,72 / 29,59 / 29,66%` | `30,03%` | `80,80%` | `87,50 / 65,62%` | `18,75 / 6,25%` | `986,0 / 1.024` | `148 / 0` | `98,4` |

**Kết luận N07-A:**
- `top_k = 15` là điểm cân bằng tối ưu: `top_k = 10` làm tụt Recall (`-3,90` pp sau render) và giảm TV4 4-role coverage từ `9,38%` xuống `6,25%`; ngược lại, **`top_k = 20` làm tụt mạnh Post-render Micro F1 từ `31,77%` xuống `29,66%` (`-2,11` pp)** với `148` câu bị cắt bỏ. Lý do cơ học là khi lấy thêm 5 câu hạng `16–20`, những câu này nếu nằm ở các trang đầu sẽ chen lên trước theo `source_order` trong `render_evidence()` và đẩy các câu dương thực sự ở trang sau (`LCTT`, `Thuyết minh`) ra khỏi khung `1.024` token.
- `section_bonus = 0,20` tại `top_k = 15` nhích nhẹ lên `32,02%` (`+0,25` pp so với `E4`), nhưng chưa vượt ngưỡng `+1,00` pp để thay đổi cấu hình chuẩn `bonus = 0,10` đã phát hành.

---

## 3. N07-B & N07-C — Hyperparameter Screening & Thử nghiệm Có Điều kiện (`Focal-BCE`)

### 3.1. Kiểm thử khói GPU BF16 trước khi huấn luyện full (`Smoke Gate`)
Chạy thử 1 epoch trên biến thể nặng nhất (`hidden_size = 128`, `artifacts/n07-optimization/smoke-hidden128-1ep/`):
- `train_loss = 0,247666`, `validation_loss = 0,203114`, `max_grad_norm = 1,1640`, `overflow_steps = 0`.
- Đỉnh VRAM: **`534,14 MiB` allocated / `574,00 MiB` reserved** (< `9,4%` dung lượng `6.140,5 MiB` của RTX 4050).
- Thời gian 1 epoch (gồm cả chấm `BartphoCounter` validation và ghi 2 tệp checkpoint ~`282 MB`): `110,2s`.

### 3.2. Bảng Tổng hợp Siêu tham số, Tài nguyên & Hiệu năng (`T0` → `C2`, 32 Validation Docs)

Mỗi run huấn luyện mới từ đầu đủ **10 epoch** tuần tự trên RTX 4050 (`0` overflow ở tất cả các epoch). Ở nhánh N07-C, trước khi chạy GPU đã bổ sung hỗ trợ `focal_gamma: float = 0.0` (tương thích ngược 100% với `CHECKPOINT_VERSION = 1`) và vượt qua đầy đủ unit test kiểm chứng độ ổn định số học ở `logit = ±500`, masking, `owning_windows` và resume (`tests/extractor/test_training.py`).

| Mã Run | Thay đổi duy nhất vs `T0` (`E3`) | Best Ep / Step | Best Val Loss | Pre-render F1 (`b=0,00 / b=0,10`) | Post-render P / R / Micro F1 (`b=0,10`) | Δ Post F1 vs `E4` | Mandatory Fact R (Post) | TV1 / TV4 4-Sec Cov (Post, `b=0,10`) | Thời gian Train (`10 ep`) | Đỉnh VRAM Train (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T0` (`E3` / `E4`)** | Baseline (`lr=1e-3, h=64, drop=0,2, BCE+sqrt`) | `9 / 3.042` | `0,242586` | `34,47% / 34,79%` | **`34,31 / 29,59 / 31,77%`** | `0,00 pp` | `80,80%` | `59,38% / 9,38%` | *(N05 ref)* | `~530,7` |
| **`T1` (`t1-lr5e4`)** | `learning_rate = 0,0005` | `7 / 2.366` | `0,196791` | `33,26% / 33,19%` | `31,90 / 30,82 / 31,35%`* | `-0,42 pp` | `80,80%` | `71,88% / 12,50%` | `1.263,4s` (`21,1m`) | `530,72` |
| **`T2` (`t2-hidden128`)** | `hidden_size = 128` (`23,28M` params) | `5 / 1.690` | `0,194801` | `34,56% / 34,04%` | `32,26 / 29,82 / 30,99%` | `-0,78 pp` | `80,80%` | `75,00% / 9,38%` | `1.119,1s` (`18,7m`) | `534,14` |
| **`T3` (`t3-dropout03`)** | `dropout = 0,3` | `6 / 2.028` | `0,201796` | `32,81% / 32,74%` | `31,17 / 28,21 / 29,59%`* | `-2,18 pp` | `80,80%` | `78,12% / 6,25%` | `1.178,6s` (`19,6m`) | `530,72` |
| **`C1` (`c1-focal-gamma1`)** | `focal_gamma = 1,0` (`+ sqrt pw`) | `9 / 3.042` | `0,128778` | **`34,83%`** / `34,38%` | `33,16 / 29,36 / 31,17%` (`31,66%` @ `b=0`) | `-0,60 pp` (`+0,60` vs `E3`) | `80,80%` | `62,50% / 12,50%` | `543,5s` (`9,1m`) | `530,72` |
| **`C2` (`c2-focal-gamma2`)** | `focal_gamma = 2,0` (`+ sqrt pw`) | `6 / 2.028` | `0,058790` | **`35,17% / 35,49%`** | **`33,76 / 30,50 / 32,05%`** | **`+0,28 pp`** | `80,80%` | **`71,88% / 9,38%`** | `1.006,2s` (`16,8m`) | `530,72` |

*\*Ghi chú:* Mọi lượt chạy trên đều đạt `overflow_count = 0` (`max_rendered_tokens <= 1.024`) và `total_omitted_facts = 0`. Vì `T1` (`lr = 0,0005`) giảm `-0,42` pp post-render F1 và `-1,60` pp pre-render F1 so với `E4`, nhánh thử tiếp `lr = 0,0003` được dừng đúng theo quy tắc quyết định N07-C.

### 3.3. Danh mục SHA-256 Checkpoints N07 (`artifacts/n07-optimization/`)

| Run | Đường dẫn `best.ckpt` | Epoch | SHA-256 (`best.ckpt`) |
|---|---|---:|---|
| `Smoke` | `artifacts/n07-optimization/smoke-hidden128-1ep/best.ckpt` | `1` | `173de438f2621de4fd03350be9e7c4637924fa6bd1964b7924cd5b9b0b35064c` |
| `T1` | `artifacts/n07-optimization/t1-lr5e4/best.ckpt` | `7` | `0338aec6d071e63c282b6539830d077d33993a6a0e92f89cfea45e7ef57307fb` |
| `T2` | `artifacts/n07-optimization/t2-hidden128/best.ckpt` | `5` | `92d3062154879ec3496c63c3764db8395e0326521ca8a03d1528df8e9cccc712` |
| `T3` | `artifacts/n07-optimization/t3-dropout03/best.ckpt` | `6` | `4406f44b98236268ddb4ccdeaa8b5448fb746a9003f6ceb7866ed8e89de99ef7` |
| `C1` | `artifacts/n07-optimization/c1-focal-gamma1/best.ckpt` | `9` | `4a3baf2d20245a64e5c2b9042ee112e61b89ba0a1c267219517c720e4b6ba028` |
| `C2` | `artifacts/n07-optimization/c2-focal-gamma2/best.ckpt` | `6` | `86b93c86c6df4f36c5085f3878e9b58cb74d54c3950deaa792eb17d757895915` |

---

## 4. Phân tích Cơ chế Tăng / Giảm Hiệu năng & Phân rã Lỗi Theo Mục BCTC (`N07-C`)

Từ chẩn đoán phân bố điểm `salience` trên toàn bộ `43.553` câu Validation (`436` câu dương / `43.117` câu âm, lưu tại [e4_error_and_imbalance_diagnostics.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n07-optimization/e4_error_and_imbalance_diagnostics.json)):

| Mục BCTC (TV1) | `E4` Pre-render TP / FP / FN (F1) | `E4` Post-render TP / FP / FN (F1) | Số TP bị rớt khi Render (`E4`) | `C2` (`Focal γ=2`) Post-render TP / FP / FN (F1) | Nhận xét cơ chế |
|---|---:|---:|---:|---:|---|
| **`CĐKT`** | `54 / 55 / 40` (`53,20%`) | `54 / 54 / 40` (`53,47%`) | `0` | `56 / 57 / 38` (**`54,11%`**) | Luôn nằm ở trang đầu BCTC (tr. 5–8), không bị cắt khi render |
| **`KQKD`** | `31 / 34 / 24` (`51,67%`) | `29 / 30 / 26` (`50,88%`) | `2` | `32 / 42 / 23` (`49,61%`) | Độ phủ cao, ngay sau bảng `CĐKT` |
| **`LCTT`** | `41 / 50 / 40` (**`47,67%`**) | `24 / 36 / 57` (**`34,04%`**) | **`17` (`-41,5%` TP!)** | `23 / 45 / 58` (`30,87%`) | Nằm sau `CĐKT` & `KQKD` nên chịu thiệt hại nặng nhất khi cắt theo `source_order` |
| **`Thuyết minh`** | `9 / 61 / 64` (`12,59%`) | `7 / 41 / 66` (`11,57%`) | `2` | `8 / 44 / 65` (**`12,80%`**) | Dài hàng trăm câu, nhiễu từ vựng kế toán rất lớn (`hard negatives`) |
| **`Khác`** | `20 / 100 / 113` (`15,81%`) | `15 / 86 / 118` (`12,82%`) | `5` | `14 / 73 / 119` (`12,73%`) | Tiêu đề/chuyển mục hoặc trang OCR thiếu nhãn mục |

**Ba nguyên nhân cơ học giải thích toàn bộ bức tranh thực nghiệm N07:**
1. **Vì sao `T1, T2, T3` không vượt được `E4`:** `99,4%` tham số mô hình (`22,84M / 22,97M`) nằm ở bảng `nn.Embedding(178.446, 128)` học từ đầu trên `2.818` nhãn dương. Khi gấp đôi `hidden_size = 128` (`T2`), phần BiLSTM học thuộc nhanh chuỗi câu train sau epoch 5 (`train_loss` lao xuống `0,0487` ở epoch 10 trong khi `val_loss` phình lên `0,2734`). Ngược lại, giảm `lr = 0,0005` (`T1`) hoặc tăng `dropout = 0,3` (`T3`) làm suy giảm biên phân tách của các token hiếm hữu ích ở bảng chính (`KQKD/CĐKT`).
2. **Vì sao `Focal-BCE` (`C1, C2`) cải thiện rõ Pre-render F1 (`+0,70` pp) và độ phủ `Thuyết minh` (`+12,50` pp):** Ở `E4`, `96,84%` câu âm dễ đã có `salience` trung vị `0,0003`, nhưng vẫn tồn tại **`1.361` câu âm khó có `salience > 0,5` (`565` câu `> 0,8`)**. Nhân tử điều biến `(1 - p_t)^2` của `C2` triệt tiêu hoàn toàn gradient từ `96,84%` câu âm dễ để dồn cập nhật vào nhóm `1.361` câu âm khó và các câu dương bị bỏ sót, giúp Pre-render Micro F1 đạt đỉnh **`35,49%`** và nâng tỷ lệ báo cáo giữ được câu `Thuyết minh` sau render từ `65,62%` lên **`78,12%`**.
3. **Vì sao trần cải thiện Post-render F1 bị nén lại còn `+0,28` pp (`31,77% → 32,05%`):** Đo đạc thực tế bằng `BartphoTokenizer` cho thấy khối `header + [Số liệu tài chính]` đã chiếm trung bình **`432,81` / `1.024` token** (chỉ còn trung bình **`591,19` token** cho toàn bộ câu văn `[Ngữ cảnh nguồn]`). Khi bộ chọn câu của TV2 vẫn chọn theo ngân sách `1.024` token rồi giao cho `render_evidence()` điền xuôi theo `source_order`, **~`16,8%` số câu dương đúng đã chọn bị cắt rơi ở cuối báo cáo** (riêng bảng `LCTT` mất `17/41` câu dương). Chừng nào tầng chọn câu chưa trừ trước `432,81` token của bảng fact, mọi cải tiến trọng số BiLSTM đều bị thất thoát ~`60%` thành quả ở bước render.

---

## 5. N07-D — Đánh giá Mức độ Hữu ích Thực tế cho Tầng Sinh BARTpho (TV3)

Hiện tại trong workspace **chưa có checkpoint BARTpho fine-tuned của TV3** (chỉ có `configs/generator/baseline.json` và mã nguồn `src/models/generator/`). Tuân thủ nguyên tắc trung thực khoa học (**tuyệt đối không giả lập kết quả ROUGE/BERTScore của BARTpho**), TV2 đo trực tiếp 5 trục chất lượng đầu vào hậu render trên 32 tài liệu Validation (chi tiết tại [n07d_downstream_readiness.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n07-optimization/n07d_downstream_readiness.json)):

| Hệ thống | Render `OK` | (1) Post-render Micro F1 / Giữ TP | (2) Bảo chứng Claim Chuẩn qua TV4 Verifier (`833` claims) | (3) Phủ `Thuyết minh` / Từ khóa `Nguyên nhân` / `Rủi ro` (Post) | (4) Mật độ `TP / 1.000` Token Render | (5) Đủ Đơn vị + Kỳ trong Fact (`Chặn lỗi Loại C`) |
|---|---:|---:|---:|---:|---:|---:|
| `M1 Lead-k` | `32/32` | `1,56%` (`7` TP, giữ `100%`) | `673/833` (`80,79%`) | `3,12% / 3,12% / 0,00%` | `0,256` | `100,00%` |
| `M2 TextRank` | `31/32` | `3,59%` (`14` TP, giữ `100%`) | `650/833` (`78,03%`) | `71,88% / 0,00% / 0,00%` | `0,647` | `100,00%` |
| `E1 M3a` (BiLSTM thuần) | `32/32` | `26,46%` (`111` TP, giữ `85,4%`) | `673/833` (`80,79%`) | `65,62% / 25,00% / 93,75%` | `3,777` | `100,00%` |
| **`E4 M3b` (`bonus=0,10` — Chính)** | **`32/32`** | **`31,77%` (`129` TP, giữ `83,2%`)** | **`673/833` (`80,79%`)** | **`65,62% / 18,75% / 71,88%`** | **`4,209`** | **`100,00%`** |
| `E4 M3b` (`bonus=0,20`) | `32/32` | `32,02%` (`130` TP, giữ `83,3%`) | `673/833` (`80,79%`) | `68,75% / 18,75% / 71,88%` | `4,243` | `100,00%` |
| `C2 Focal γ=2` (`bonus=0,10`) | `32/32` | `32,05%` (`133` TP, giữ `83,7%`) | `673/833` (`80,79%`) | `78,12% / 25,00% / 81,25%` | **`4,360`** | `100,00%` |

- **Sẵn sàng bàn giao cho TV3/TV4/TV5:** Toàn bộ gói `EvidenceBundleV1` (`205` Train / `32` Validation / `30` Frozen Gold Test) tại `artifacts/tv2-handoff-v2-complete/` được giữ nguyên vẹn `100%` SHA-256, `0` ca tràn `1.024` token sau bản vá renderer `N06-E.2`, bảo chứng sẵn `80,79%` claim số của bản tóm tắt chuẩn ngay từ bảng fact `Decimal` chuẩn hóa (`100%` kèm đơn vị & kỳ để triệt tiêu lỗi Loại C).

---

## 6. N07-E — Quyết định Lựa chọn Mô hình & Kiểm định Thống kê Theo Cặp

Đối chiếu ứng viên tốt nhất của N07 là **`C2` (`Focal-BCE γ = 2,0 + sqrt pos_weight`, epoch 6, `bonus = 0,10`)** với baseline **`E4`** trên 5 tiêu chí N07-E ([n07e_selection_summary.json](file:///c:/Users/admin/OneDrive/Documents/GitHub/BTL_NLP-/artifacts/n07-optimization/n07e_selection_summary.json)):

1. **Post-render Micro F1 tăng `>= +1,00` điểm %:** **KHÔNG ĐẠT** (`32,05%` vs `31,77%` → **`+0,28` pp**). Kiểm định theo cặp trên 32 tài liệu Validation cho kết quả **`13` Thắng / `6` Hòa / `13` Thua**, độ lệch trung bình theo tài liệu `mean ΔF1 = +0,549` pp (`std = 8,378` pp), khoảng tin cậy **95% Bootstrap CI (`2.000` mẫu, `seed=42`) = `[-2,484 ; +3,298]` pp** (bao phủ rộng điểm `0`).
2. **Mandatory Fact Recall không giảm `> 1,00` pp:** **ĐẠT** (`80,80%` vs `80,80%`, `Δ = 0,00` pp).
3. **Section Coverage không suy giảm:** **ĐẠT** (TV1 4-section post-render tăng `59,38% → 71,88%`; TV4 4-role giữ nguyên `9,38%`).
4. **Không có overflow token (`<= 1.024`):** **ĐẠT** (`0/32` overflow).
5. **Tài nguyên phù hợp GPU 6GB:** **ĐẠT** (`530,72 MiB` VRAM khi train, `339,5 MiB` khi suy luận).

> [!IMPORTANT]
> **Quyết định chính thức (`RETAIN_E4_AS_PRIMARY_MODEL`):** Do không có biến thể siêu tham số hay hàm mất mát nào vượt ngưỡng `+1,00` pp Post-render Micro F1 một cách có ý nghĩa thống kê, nhóm **giữ `E4` (`artifacts/n05-m3b-sqrtpw-topk15/best.ckpt`, `SHA-256: 879f0303801381567059bbbbbceeacffb32c4ebbdc68a986407186c95be41e21` + `top_k = 15, section_bonus = 0,10, fact_policy = "canonical_fact_sheet"`) làm mô hình chính thức** cho pipeline `M3b` và `M4`. Theo đúng quy trình tiết kiệm tài nguyên của N07-E, không chạy mở rộng thêm `seed 7` và `21` trên ứng viên `+0,28` pp chưa đạt ngưỡng. Checkpoint `C2` (`SHA-256: 86b93c86...`) được lưu giữ nguyên vẹn làm đối chứng thứ cấp khi triển khai bộ chọn câu nhận biết ngân sách ở N08.

---

## 7. Các Hạng mục Còn Chờ Phối hợp Liên Thành viên

1. **Đánh giá downstream thực tế với BARTpho (`TV3`):** Chờ TV3 hoàn tất fine-tune `vinai/bartpho-syllable` trên các gói `bundles/{train,validation,test}/{lead-k,textrank,M3b}.jsonl` để đo `ROUGE-1/2/L`, `BERTScore`, `Number Precision`, `Unsupported Claim Rate` và `Format Compliance` cho `M0 → M5`.
2. **Chạy trọn luồng `M4` và Probes `P2–P4` trên 30 Frozen Gold Test (`TV4 & TV5`):** Sau khi có checkpoint BARTpho của TV3, sử dụng `src/pipeline` (đã đồng bộ cấu hình `M3b/M4` tại commit `7d8256e`) để xuất kết quả kiểm chứng cuối cùng một lần duy nhất trên tập Gold Test đã khóa SHA-256.

---

## 8. Đề xuất Thiết kế N08 — Token-Budget-Aware Evidence Selection & Phối hợp BiLSTM–BARTpho

Từ phát hiện định lượng cốt lõi của N07 (*khối fact `Decimal` chiếm trung bình `432,81` token khiến `render_evidence()` cắt mất `16,8%` câu dương — riêng mục `LCTT` mất `17/41` câu — và độ phủ từ khóa giải trình `main_drivers` mới đạt `18,75%`*), N08 nên giữ cố định trọng số `E3` (và đối chứng `C2`) để nâng cấp duy nhất **thuật toán chọn câu nhận biết ngân sách thực của Renderer** theo 3 nguyên tắc tối giản:

1. **Trừ trước ngân sách thực của Header & Bảng Fact (`Exact Residual Sentence Budget`):**
   - Trước khi chọn câu, tính chính xác số token `B_fixed` của `[header, "[Số liệu tài chính]", *kept_fact_lines, "[Ngữ cảnh nguồn]"]` bằng `BartphoCounter` (trung bình `~433` token, bảo toàn 100% `Mandatory Core Facts`).
   - Ngân sách thực dành cho câu văn là `B_sent = 1024 - B_fixed` (`~591` token) thay vì `1.024` token giả định như hiện tại → **triệt tiêu 100% hiện tượng câu được chọn nhưng bị cắt rơi theo `source_order` ở cuối báo cáo (`LCTT` và `Thuyết minh`)**, đảm bảo `Pre-render F1 == Post-render F1`.
2. **Hàm điểm hiệu suất cận biên trên chi phí token (`Cost-Aware & 4-Role Marginal Gain`):**
   - Với mỗi câu ứng viên $s_i$ có xác suất BiLSTM $p_i = \sigma(\text{logit}_i)$ và chi phí token dòng render thực $\Delta t_i = \text{tok}(\text{"[id|tr.p] text"})$:
     $$u(s_i \mid S) = \frac{p_i + \gamma_{\text{sec}} \cdot \mathbb{I}[\text{mục TV1 mới}] + \gamma_{\text{role}} \cdot \mathbb{I}[\text{vai trò Giải trình / Rủi ro mới}]}{(\Delta t_i)^{\alpha}}, \quad \alpha \in \{0; 0{,}25; 0{,}50\}$$
   - Loại bỏ hoặc phạt mạnh các câu chứa thẻ bảng thô `<table` đã có mặt đầy đủ trong `canonical_source_facts` để nhường ngân sách `~591` token cho câu văn thuyết minh nguyên nhân (`main_drivers`), rủi ro (`risks_and_watch_items`) và dòng tiền (`LCTT`).
   - Sau khi chọn xong tập câu $S^*$ nằm gọn trong `B_sent`, sắp xếp lại $S^*$ theo đúng `source_order` để giữ nguyên tính mạch lạc và provenance cho BARTpho.
3. **Kế hoạch kiểm chứng N08 (Zero-Training, Zero-Leakage):**
   - Tận dụng trực tiếp `e3_val32_logits_cache.json` và cache độ dài token từng câu để khảo sát có kiểm soát `(a)` Residual-budget baseline ($\alpha=0, \gamma_{\text{role}}=0$), `(b)` Cost-aware ($\alpha \in \{0{,}25; 0{,}50\}$), `(c)` Role-aware ($\gamma_{\text{role}} \in \{0{,}05; 0{,}10\}$), và `(d)` Tổ hợp trên đúng 32 tài liệu Validation trước khi đóng băng cho N09.
