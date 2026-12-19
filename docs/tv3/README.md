# TV3 — BARTpho cơ bản

Phần này nối các đầu ra đã có của TV1/TV2/TV5 với verifier TV4. Phạm vi hiện tại gồm
đọc dữ liệu export, chuẩn bị input/target, inference pretrained hoặc checkpoint cục bộ,
và tích hợp vào pipeline. Chưa triển khai training loop, resume huấn luyện, ablation
hay đánh giá chất lượng trên corpus thật.

## Đối chiếu các nhánh

Đã `git fetch --all --prune` và đối chiếu toàn bộ 14 nhánh công việc trên `origin`
ngày 09-12-2026, trước khi triển khai trên `feat/generator-tv3-basic` từ `main@8d8f742`.
Các nhánh đã vào main được đọc qua phiên bản tích hợp hiện tại, gồm những sửa lỗi
sau merge; không lấy lại phiên bản schema cũ của từng nhánh.

| Nhánh trên origin | HEAD | Phần đã đối chiếu để nối TV3 |
|---|---|---|
| `congviectv1-son` | `df90609` | DocumentRecord, số Decimal, bảng, provenance và bàn giao dữ liệu |
| `demo/tv2-stage1` | `9330250` | Lead-k/TextRank và EvidenceBundleV1 |
| `feat/extractor-tv2` | `8011ad0` | BiLSTM train/infer, ngân sách chọn câu và CLI UTF-8 |
| `docs/annotation-guideline` | `2243a54` | Bốn mục, 250–400 từ, evidence và quy trình review nhãn |
| `docs/blind-human-eval` | `fe00353` | Đánh giá người, chưa thực hiện ở mốc cơ bản |
| `feat/verifier-core` | `e21f827` | SummaryDraftV1, chuẩn hóa số và verify_summary |
| `feat/verifier-30-cases` | `4a19629` | Các ca số, đơn vị, dấu và kỳ |
| `feat/evaluation-harness` | `ab8b9dc` | Hàm đánh giá generator, extractor và verifier dùng chung |
| `feat/test-adjudication` | `221ce42` | Nhãn reviewed/adjudicated/frozen và khóa test |
| `feat/ablation-error-analysis` | `fd6afa0` | Giao diện retry và báo cáo lỗi cho giai đoạn sau |
| `feat/human-eval-regression` | `1e519b4` | Tổng hợp chấm người và regression gate cho giai đoạn sau |
| `feat/verifier-demo` | `de641fb` | Luồng kiểm chứng và retry mẫu |
| `feat/tv5-long` | `99dc8fb` | Schema chung, pipeline, CI; verifier kiểm mọi số trong câu |
| `feat/long-annotation-pipeline-24` | `84a0693` | JSONL export gold/baseline của 24 báo cáo và validator nhãn |

13 nhánh cuối đã là tổ tiên của main. Nhánh TV1 riêng không là tổ tiên do lịch sử
commit khác nhau, nhưng phần code đã có trên main; chênh lệch trong source/test TV1
là sửa tiêu đề bảng và fixture tương ứng. Không cần merge lại nhánh đó.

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
python -m src.models.generator prepare --input data/corpus-24/exports/tv3_generator_train.jsonl --evidence gold --output artifacts/tv3/train_prepared.jsonl
python -m src.models.generator prepare --input data/corpus-24/exports/tv3_generator_validation.jsonl --evidence baseline --output artifacts/tv3/validation_prepared.jsonl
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

Pipeline hiện chọn Lead-k/TextRank như trước. Có thể dùng `BartphoGenerator(config)`
như callable `(bundle, feedback) -> draft` để nhận trực tiếp output BiLSTM.
Việc nối checkpoint BiLSTM vào CLI pipeline là phần tích hợp tiếp theo của TV5.

Lệnh infer xuất draft **chưa kiểm chứng**; dùng pipeline để có kết quả VERIFIED/REJECTED.
Nếu sinh lỗi, CLI trả exit code 1 và lưu `summary_draft.json.error.json`; pipeline lưu
`generation_error.json`. Kết quả số liệu bị verifier từ chối vẫn đi theo luồng retry/reject
cũ; `--strict-verified` trả exit code 2 khi cuối cùng REJECTED.

## Kiểm thử và bước sau

```powershell
python -m pytest tests/generator tests/test_pipeline.py tests/test_contracts.py tests/test_annotation_pipeline.py
python -m src.pipeline --demo --strict-verified
```

Test dùng fixture synthetic hiện có của nhóm, kiểm tra cả exporter thật và verifier thật.
Test checkpoint mBART nhỏ tự tạo thực hiện load/generate offline, không đo chất lượng
tóm tắt. Test retry dùng đầu ra kiểm soát để kiểm tra luồng feedback. CI cài extra TV3
và chạy test nhưng không tải trọng số từ Hub hoặc huấn luyện đầy đủ.

Còn lại cho mốc TV3 hoàn chỉnh: nhãn đã duyệt trên corpus thật; fine-tune/resume;
chọn checkpoint bằng validation; ROUGE/BERTScore và factuality qua TV4; ablation và
model card dựa trên kết quả thực. Chưa có kết luận chất lượng BARTpho trên 24 báo cáo.

### Kết quả xác minh ngày 09-12-2026

- Windows, Python 3.13.1, PyTorch 2.11.0+cpu, Transformers 4.57.6.
- Toàn repo: **259 test và 16 subtest pass**, không skip; gồm 20 test TV3 mới.
- Ruff lint toàn phạm vi CI, format schema/pipeline/generator, mypy 61 file nguồn
  và `pip check` pass. Demo pipeline mặc định trả `VERIFIED`.
- Tokenizer `BartphoTokenizer` thật dùng 509/1024 token cho golden sample, giữ đủ
  ba câu và hai fact. Chỉ tải tokenizer, không tải trọng số BARTpho.
- Checkpoint mBART nhỏ tự tạo đã load và generate thật offline. Đầu ra random sai
  format bị từ chối; đây là kiểm tra cơ chế, không phải kết quả chất lượng mô hình.
- Báo cáo pytest và tokenizer giữ cục bộ ở `artifacts/tv3-checks/`, ngoài Git.
