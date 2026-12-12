# Phiếu bàn giao công việc — TV3 (BARTpho Generator)

- **Phụ trách:** Nam (`Nam1115`)
- **Phạm vi mã nguồn:** `src/models/generator/`, `configs/generator/`, `docs/tv3/`
- **Nhánh làm việc:** Hoàn tất merge nhánh hiện tại `origin/tv3` vào `main`, sau đó mở nhánh mới `feat/tv3-finetune-loop`
- **Mục tiêu đợt v2:** Hoàn thiện training loop fine-tune `vinai/bartpho-syllable` chịu ngắt phiên trên Google Colab Pro, sau đó chạy trọn 5 lượt fine-tune đối chứng (**M0, M1, M2, M3, M5**) và cung cấp đầu ra cho TV4 chạy 4 Diagnostic Probes.

---

## 1. Bối cảnh bàn giao
Nhánh `origin/tv3` (commit `5fb6807`) đã hoàn thiện tốt phần nền tảng: đọc JSONL export, đóng gói input/target trong khung 1.024 token, inference pretrained/local checkpoint, nối cơ bản vào `src/pipeline` và 20 unit tests. Tuy nhiên nhánh này **chưa được merge vào `main`** và **chưa có training loop fine-tune**. Đây là hạng mục ưu tiên cao nhất để mở khóa giai đoạn chạy thực nghiệm.

## 2. Đầu vào nhận từ đồng nghiệp
- **Từ TV5 (Ngày 1):** Hỗ trợ review & merge `origin/tv3` vào `main`.
- **Từ TV2 & TV4 (Ngày 3–4):** Bộ dữ liệu train/val/test v2 (200–300 Silver Train, 30 Val, ≥30 Gold Test) kèm các bản `EvidenceBundleV1` ứng với `M0` (Truncate), `M1` (Lead-k), `M2` (TextRank), `M3` (BiLSTM) và `M5` (Oracle).

## 3. Hạng mục cần thực hiện

### Hạng mục 1 — Merge `origin/tv3` vào `main` *(Ngày 1)*
- Rebase/merge `origin/main` mới nhất vào `origin/tv3` (nếu có conflict ở `README.md` hoặc `ci.yml`), kiểm tra CI xanh toàn bộ (259 tests) và mở PR để TV5 merge.

### Hạng mục 2 — Xây dựng Training Loop fine-tune `BARTpho` *(Ngày 1–3)*
Bổ sung `src/models/generator/train.py` (kèm lệnh CLI `python -m src.models.generator train ...` và config `configs/generator/train_colab.json`):
- **Bắt buộc cho Colab Pro:**
  - `bf16` / `fp16` mixed precision (`--precision`).
  - `gradient_accumulation_steps` + `gradient_checkpointing` để không bị OOM với input 1.024 token và output 512 token.
  - Lưu checkpoint `last` & `best` (theo `val_loss` hoặc `ROUGE-L` validation), hỗ trợ `--resume` khi Colab ngắt phiên, ghi kèm `seed`, `config`, `commit` và `SHA-256`.
- **Cố định decoding khi đánh giá:** `do_sample=False`, `num_beams=4`, `no_repeat_ngram_size=3`, giữ nhất quán 4 marker mục `[business_results]`, `[financial_position_and_cash_flow]`, `[main_drivers]`, `[risks_and_watch_items]`.
- **Unit test & Smoke train:** Thêm test smoke train trên mô hình mBART mini offline (1–2 bước tối ưu, loss hữu hạn, save/load checkpoint cho cùng greedy output — **không tải trọng số lớn trong CI**).

### Hạng mục 3 — Chạy 5 lượt Fine-tune đối chứng (`M0, M1, M2, M3, M5`) *(Ngày 5–6)*
Trên Colab Pro (ước lượng ~1–1.5 giờ trên L4/A100 hoặc ~2.5–3.5 giờ trên T4), chạy đúng 5 cấu hình với **cùng seed `42` và cùng siêu tham số**:
1. **M0:** Input là 1.024 token đầu của tài liệu (`Truncate-only`).
2. **M1:** Input từ `Lead-k` bundle của TV2.
3. **M2:** Input từ `TextRank` bundle của TV2.
4. **M3:** Input từ `BiLSTM-Attention (+ Structural)` bundle của TV2.
5. **M5:** Input từ `Oracle / Gold Evidence` (Upper bound).
- Xuất `SummaryDraftV1` trên tập Gold Test cho cả 5 cấu hình, kèm thời gian suy luận trung bình (`latency_sec`) và lưu checkpoint tốt nhất của **M3** lên kho chung cho TV5 chạy **M4 (Verifier + 1-Retry)**.
- Hỗ trợ TV4 chạy suy luận cho **Probe 3 (Noise Injection)** và **Probe 4 (Perturbation Check)** bằng checkpoint M3/M5.

### Hạng mục 4 — Tham gia gán nhãn Gold Test *(Ngày 2–4)*
- Gán nhãn chính **6 báo cáo** + kiểm tra chéo **6 báo cáo** thuộc tập Gold Test theo phân công của TV4.

## 4. Đầu ra bàn giao & Tiêu chí nghiệm thu (Definition of Done)
- [ ] `origin/tv3` đã merge vào `main`; PR training loop (`train.py` + `train_colab.json` + smoke test offline) pass CI xanh.
- [ ] File `docs/tv3/MODEL_CARD.md` ghi rõ siêu tham số, phần cứng, đường cong loss train/val và giới hạn của mô hình.
- [ ] Đủ 5 tập output `SummaryDraftV1` (M0, M1, M2, M3, M5) trên Gold Test + checkpoint M3 (kèm SHA-256) bàn giao cho TV4 và TV5.

## 5. Điểm lưu ý kỹ thuật
- **Không tự pad chữ nhân tạo** để qua cổng 250–400 từ ở mô hình thật: nếu model sinh thiếu/thừa độ dài, phải ghi nhận trung thực vào chỉ số `format_compliance_rate` trong bảng đánh giá.
- Khi hỗ trợ retry ở `M4`, đảm bảo `BartphoGenerator(bundle, verifier_feedback)` đưa rõ các claim bị TV4 từ chối vào prompt feedback mà không vượt trần 1.024 token.
