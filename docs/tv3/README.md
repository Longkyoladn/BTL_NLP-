# TV3 · BARTpho cho báo cáo tài chính

[Báo cáo thực nghiệm](FINETUNE_EXPERIMENT_REPORT.md) · [Kết quả CSV](validation_submission.csv) · [Thông số và biểu đồ loss](MODEL_CARD.md) · [Mã kiểm tra trọng số](checkpoint_manifest.json)

M3 là cấu hình chính để tích hợp M4. Các số liệu dưới đây thuộc 32 báo cáo validation. Chưa có điểm Gold Test trong đợt bàn giao này.

| Mô hình | Đầu vào | ROUGE-L | Vượt kiểm chứng |
|---|---|---:|---:|
| M0 | Phần đầu báo cáo | 37,44% | 0/32 |
| M1 | Lead-k | 64,71% | 26/32 |
| M2 | TextRank | 62,60% | 23/32 |
| M3 | BiLSTM-Attention | 68,46% | 27/32 |
| M5 | Oracle | 91,70% | 27/32 |

## Huấn luyện và đánh giá

Cả năm mô hình đã chạy 5 epoch ban đầu và 2 epoch tinh chỉnh. M3 giữ checkpoint giai đoạn 2, bốn mô hình còn lại giữ checkpoint giai đoạn 1. Xem [biểu đồ 5 epoch](loss_phase_1.png), [biểu đồ 2 epoch](loss_phase_2.png), [ROUGE-L và VERIFIED trước và sau](validation_comparison.png) và [số liệu từng epoch](loss_by_epoch.csv).

Chạy python -m src.models.generator với lệnh con audit, train hoặc predict và manifest riêng của TV3. Cờ --pilot dùng cho train và validation đã được AI kiểm tra.

- [M0](../../configs/generator/train_kaggle.json) dùng văn bản trong ngân sách 1.024 token.
- [M1, M2 và M3](../../configs/generator/train_v3.json) dùng mã chỉ tiêu và kỳ báo cáo. [Bước tinh chỉnh M3](../../configs/generator/train_m3_v4.json) cần checkpoint M3/best_model. Bật hybrid_v4 khi dự đoán cho cả ba như trong notebook để khớp với báo cáo.
- [M5](../../configs/generator/train_m5_slots.json) sử dụng mã chỉ tiêu với bằng chứng Oracle.

## Bàn giao Gold Test

Tạo lại gói đầu vào từ chính phiên bản code chuẩn bị merge. Lệnh này chỉ đóng gói
trang nguồn và mã Python; không huấn luyện, không chạy suy luận, không đọc đáp án
Gold và không đưa trọng số vào ZIP:

```sh
python -m scripts.tv3.build_gold_input --docs-dir data/received-v2/test-inputs/processed/test --output artifacts/TV3_Gold30_Input.zip
```

Gói có `SOURCE_SHA256SUMS.json`, bao gồm cả `gold_inference.py` và `predict.py` trong
repo. Notebook kiểm tra checksum rồi dùng cùng hàm sinh với CLI; không còn phụ
thuộc vào một bản `gold_inference.py` riêng ngoài Git. Giữ SHA-256 ZIP được lệnh
trên in ra cùng biên nhận bàn giao. Gói cũ thiếu manifest nguồn cần được dựng lại.

Mở [notebook Kaggle](TV3_Gold30_Kaggle.ipynb) cùng gói riêng TV3_Gold30_Input.zip và một checkpoint M0.zip, M1.zip, M2.zip, M3.zip hoặc M5.zip. Notebook kiểm tra SHA-256 của mã và dữ liệu trong gói riêng. Mỗi phiên chọn một giá trị MODEL. Ngoài M0, gắn thêm 30 EvidenceBundleV1 theo đúng mã tài liệu đã đóng băng trong lead-k.jsonl (M1), textrank.jsonl (M2), M3b.jsonl (M3) hoặc oracle.jsonl (M5).

Với M5, chạy lệnh sau khi đã nhận đủ nhãn chính thức và gói test-inputs của TV1 trong data/incoming.

~~~sh
python -m scripts.tv3.export_oracle data/gold-test-30.zip
~~~

Công cụ kiểm tra nhãn theo manifest đóng băng rồi xuất artifacts/tv3-final/gold/oracle.jsonl. Giữ cả bản lỗi khi bàn giao cho TV4. Chuyển bằng chứng, bản nháp M3 và cấu hình sinh cho TV5 để tích hợp M4.

M3 xuất đủ một file trong `drafts/` cho mỗi tài liệu: bản hợp lệ chứa `draft`, bản
lỗi chứa `status`, `summary_draft=null`, `raw_text` và `format_error`. M4 dùng bản
lỗi làm lần sinh đầu tiên, có tối đa một retry và vẫn tính mẫu thất bại trong mẫu
số đánh giá. File thực sự bị thiếu hoặc bundle sai nguồn vẫn làm lượt chạy dừng.
Khi chuyển checkpoint sang máy khác, sửa `model_name_or_path` trong
`generation_tv3.json` thành thư mục checkpoint thực tế; thư mục kết quả không chứa
trọng số. Giữ nguyên các thiết lập slots, `hybrid_v4` và decoding đã chọn.

CLI `predict --split test` cũng hỗ trợ checkpoint dùng slots với manifest chính
thức đã đóng băng. Ngoại lệ này chỉ áp dụng khi dự đoán; `--pilot` tiếp tục cấm tập
test, và training không được dùng ngoại lệ này để vượt cổng duyệt nhãn.

Xem [trạng thái sửa lỗi và phụ thuộc TV2](MERGE_READINESS.md).

## Giao diện và giới hạn

- Đọc trực tiếp `tv3_generator_{train,validation}.jsonl` từ
  `scripts.annotation.export_model_datasets`, chọn `gold_evidence_bundle` hoặc
  `baseline_evidence_bundle`. Chỉ nhận nhãn đã review; lệnh prepare chặn split test.
- Nhận `EvidenceBundleV1` từ cả baseline và inference BiLSTM. Giữ ID tài liệu, ID câu,
  trang, thứ tự, fact, đơn vị, kỳ và ID ô bảng trong văn bản đầu vào.
- Dùng `vinai/bartpho-syllable`, không cần thêm bước tách từ cho bản syllable.
  Ngân sách tối đa 1024 token tính bằng tokenizer, bao gồm prefix, metadata, feedback
  và special tokens. Giữ nguyên từng câu/fact; các mục không vừa hoặc fact còn thiếu
  thông tin được ghi trong `omitted_sentence_ids` / `omitted_fact_ids`.
- Ưu tiên một câu nguồn, các fact đầy đủ rồi các câu còn lại theo thứ tự nguồn.
  Không suy ra đơn vị/kỳ còn thiếu và không scale lại số đã chuẩn hóa của TV1.
- Target gồm bốn marker `[business_results]`, `[financial_position_and_cash_flow]`,
  `[main_drivers]`, `[risks_and_watch_items]`. Decoder cũng nhận JSON bốn field.
  Kiểm tra contract 250–400 từ; không tự thêm văn bản cho đủ độ dài.
- Greedy decode mặc định, `do_sample=false`. Model được chạy ở eval/inference mode.
  Mọi config, input đã render và văn bản sinh được giữ để kiểm tra lại.
- Pipeline gọi verifier TV4 và giữ cơ chế retry một lần với feedback hiện có.
  Đầu ra không đúng format hoặc OOM trả lỗi, lưu diagnostic và không chuyển sang mock.

Checkpoint mặc định của [VinAI](https://huggingface.co/vinai/bartpho-syllable) là mô hình
pretrained. Nó chưa được fine-tune để làm đúng cấu trúc summary tài chính này, nên có
thể sinh văn bản bị validator từ chối. Prefix trong config là định dạng để dùng nhất
quán cho dữ liệu và inference; không bảo đảm mô hình pretrained làm theo chỉ dẫn.
Các bước gọi model dùng [API generate của Transformers 4.x](https://huggingface.co/docs/transformers/v4.46.3/main_classes/text_generation).

## Cài đặt

Từ thư mục gốc repo, trong môi trường Python riêng:

```powershell
python -m pip install -e ".[tv1,tv3,dev]"
python -m src.models.generator --help
```

Dependency TV3 đã có trong pyproject: PyTorch (BSD-3-Clause), Transformers và
SentencePiece (Apache-2.0). Không thêm dependency runtime mới. Lần chạy từ Hugging Face
cần mạng để lấy tokenizer/model; kiểm thử thông thường không tải trọng số BARTpho.

## Chuẩn bị dữ liệu đã được nhóm review

Hoàn thành quy trình trong [ANNOTATION_PLAYBOOK.md](../ANNOTATION_PLAYBOOK.md), rồi chạy:

```powershell
python -m src.models.generator prepare --input data/corpus-v2/exports/tv3_generator_train.jsonl --evidence gold --output artifacts/tv3/train_prepared.jsonl
python -m src.models.generator prepare --input data/corpus-v2/exports/tv3_generator_validation.jsonl --evidence baseline --output artifacts/tv3/validation_prepared.jsonl
```

Lệnh prepare chỉ tải tokenizer. Mỗi dòng đầu ra gồm `source_text`, `target_text`,
số token, split, ID và danh sách evidence được giữ/bỏ. Target vượt `max_new_tokens`
sẽ báo lỗi để người chạy điều chỉnh cấu hình, không cắt mất các mục cuối.
Đầu ra này là dữ liệu chuẩn bị cho bước fine-tune sau; lệnh không huấn luyện model.

## Inference và tích hợp

Tạo bundle từ TV2, hoặc dùng bundle từ checkpoint BiLSTM có sẵn. Ví dụ dưới đây
dùng fixture tổng hợp của nhóm và ghi JSON UTF-8 bằng Python:

```python
import json
from pathlib import Path
from src.models.extractor.evidence import build_evidence_bundle
from src.pipeline.runner import build_golden_demo_document

document = build_golden_demo_document()
bundle = build_evidence_bundle(
    document,
    [{**s, "salience_score": 1.0} for s in document["sentences"]],
    method="gold", tokens_used=50, include_page_table_facts=True,
)
path = Path("artifacts/tv3/evidence.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
```

```powershell
python -m src.models.generator infer --input artifacts/tv3/evidence.json --output artifacts/tv3/summary_draft.json
```

Để dùng checkpoint đã fine-tune, sao chép `configs/generator/baseline.json` ra thư mục artifacts và đổi
`model_name_or_path` thành thư mục có model cùng tokenizer; đặt `local_files_only=true`
để chạy offline, `device=cuda` nếu máy có CUDA. Có thể ghim revision Hugging Face bằng
field `revision` trong config.

```powershell
python -m src.pipeline --demo --generator bartpho --generator-config configs/generator/baseline.json --strict-verified --output-dir artifacts/tv3/pipeline
```

Pipeline hiện hỗ trợ cả `lead-k`, `textrank` và `--extractor bilstm --extractor-checkpoint <best.ckpt>`. Có thể dùng `BartphoGenerator(config)` như callable `(bundle, feedback) -> draft` để nhận trực tiếp output BiLSTM.

Lệnh infer xuất draft **chưa kiểm chứng**; dùng pipeline để có kết quả VERIFIED/REJECTED.
Nếu sinh lỗi, CLI trả exit code 1 và lưu `summary_draft.json.error.json`; pipeline lưu
`generation_error.json`. Kết quả số liệu bị verifier từ chối vẫn đi theo luồng retry/reject
cũ; `--strict-verified` trả exit code 2 khi cuối cùng REJECTED.

## Kiểm thử

```powershell
python -m pytest tests/generator tests/test_pipeline.py tests/test_contracts.py tests/test_annotation_pipeline.py
python -m src.pipeline --demo --strict-verified
```

Test dùng fixture synthetic hiện có của nhóm, kiểm tra cả exporter thật và verifier thật.
Test checkpoint mBART nhỏ tự tạo thực hiện load/generate offline, không đo chất lượng
tóm tắt. Test retry dùng đầu ra kiểm soát để kiểm tra luồng feedback. CI cài extra TV3
và chạy test nhưng không tải trọng số từ Hub hoặc huấn luyện đầy đủ.
