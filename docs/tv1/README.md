# TV1 V2

Branch `feat/tv1-corpus-v2-scale` dựa trên `origin/main` tại `97ecaf6dc60d2bcd62ed0c9559a9af80be3f667f`. Worktree tại `data/worktrees/corpus-v2` của repo gốc. Kết quả tv1-v2-fe90287adcf47561 ở `data/corpus-v2` của repo gốc. Xem [FINAL_REPORT.md](FINAL_REPORT.md) để biết trạng thái và danh sách file commit.

### Tái tạo với raw cache hiện có

Từ worktree V2, với Python 3.12 và dependencies theo CI:

```powershell
python -m scripts.annotation.build_corpus_v2 --manifest configs/data/corpus_v2_manifest.json --output-root ../../../data/corpus-v2 --skip-download
```

Lệnh dùng raw index đã kiểm checksum và xuất `corpus_v2_build_report.json` tại dataset root. Build có thể trả exit 1 khi có ứng viên bị loại. `processed/<split>` và `annotation_packets/<split>/<sample>` ở cùng root. Mỗi packet có `fact_sheet.json`, `reading_guide.md` và annotation slots. Chạy trên root trống với quyền tải phù hợp bằng cách bỏ `--skip-download`.

```powershell
python -m pytest -q tests/tv1/test_corpus_v2.py
```


## Quick Start dành cho TV2

Trước khi PR được merge, dùng một checkout riêng của nhánh bàn giao để giữ công việc trên nhánh TV2. Sau khi merge, dùng `git fetch origin` và tích hợp `origin/main` theo quy trình của nhánh TV2.

```powershell
git fetch origin
git worktree add --detach ../tv2-tv1-inputs origin/feat/tv1-corpus-v2-scale
Set-Location ../tv2-tv1-inputs
python -m pip install -e '.[tv2]'
```

Sau khi nhánh được chia sẻ qua Git, đứng tại thư mục repo và dùng Python 3.12. Chọn ZIP được phép tiếp nhận và đặt ở `data/incoming/` của checkout. Trong workspace TV1, hai ZIP nằm ở `data/releases/` của repo gốc. Gói train/validation có 310 báo cáo, gói test có 41 báo cáo và được tiếp nhận riêng. Quyền hiện hành chỉ bao phủ xử lý cục bộ. Cần xác nhận kênh và quyền phân phối trước khi chuyển dataset cho nhóm.

**PowerShell**

```powershell
python -S -m scripts.tv1.corpus_v2_artifact --receive 'data/incoming/tv1-v2-fe90287adcf47561-preparation.zip' --sha256 '773fad746a44a1c7812338b47ab4bbe90ff96e2d76629ef919344517a15356ba' --output 'data/received-v2/preparation'
```

Người phụ trách test dùng lệnh riêng sau khi nhận đúng ZIP.

```powershell
python -S -m scripts.tv1.corpus_v2_artifact --receive 'data/incoming/tv1-v2-fe90287adcf47561-test-inputs.zip' --sha256 'b1aa724b953e0f39f22c54b97d6ef2e9f8c781c0f81ccedc306c860c9ceb7fbe' --output 'data/received-v2/test-inputs'
```

**Google Colab**

Mở checkout nhánh bàn giao và cài `.[tv2]` bằng `%pip install -e '.[tv2]'` nếu thiếu dependency. Đặt Preparation ZIP đã nhận qua kho nội bộ được phê duyệt vào `data/incoming/`. Chạy cell từ checkout. Mỗi lần nhận cần đích mới.

```python
from pathlib import Path
import subprocess
import sys

repo = Path.cwd()
archive = repo / 'data/incoming/tv1-v2-fe90287adcf47561-preparation.zip'
destination = repo / 'data/received-v2/preparation'
subprocess.run([
    sys.executable, '-S', '-m', 'scripts.tv1.corpus_v2_artifact',
    '--receive', str(archive),
    '--sha256', '773fad746a44a1c7812338b47ab4bbe90ff96e2d76629ef919344517a15356ba',
    '--output', str(destination),
], cwd=repo, check=True)
```

### Kiểm tra consumer TV2

Chạy đoạn Python dưới đây từ thư mục repo sau khi nhận gói. Trên PowerShell, lưu đoạn này thành `data/check_tv2_inputs.py` rồi chạy `python -m data.check_tv2_inputs`. Trên Colab, chạy trực tiếp trong cell tiếp theo. Bộ lọc kỹ thuật giữ 277 train và 32 validation, loại `HSG_2020_annual_consolidated` do thiếu bằng chứng tại `period_end`.

```python
from collections import Counter
import json
from pathlib import Path

from src.models.extractor.dataset import ExtractorDataset, collate_windows
from src.models.extractor.records import load_document
from src.models.extractor.tokenizer import Vocabulary

repo = Path.cwd()
destination = repo / 'data/received-v2/preparation'
manifest = json.loads((destination / 'artifact_manifest.json').read_text(encoding='utf-8'))
readiness = json.loads((repo / 'reports/corpus_v2_readiness.json').read_text(encoding='utf-8'))
eligible_keys = {
    row['sample_key'] for row in readiness['membership_finalization']['reports']
    if row['evidence_status'] == 'EVIDENCE_SUPPORTED'
}
rows = manifest['documents']
assert set(manifest['splits']) == {'train', 'validation'}
assert Counter(row['split'] for row in rows) == {'train': 278, 'validation': 32}
eligible_rows = [row for row in rows if row['sample_key'] in eligible_keys]
assert Counter(row['split'] for row in eligible_rows) == {'train': 277, 'validation': 32}
assert all(row['sample_key'] != 'HSG_2020_annual_consolidated' for row in eligible_rows)

examples = {}
for row in eligible_rows:
    record = load_document(destination / row['record_path'])
    assert record['training_ready'] is False
    assert all(sentence.get('section') for sentence in record['sentences'])
    sheet_path = destination / row['packet_dir'] / 'fact_sheet.json'
    sheet = json.loads(sheet_path.read_text(encoding='utf-8'))
    assert sheet['document_id'] == record['document_id'] and sheet['counts']['resolved'] > 0
    cells = {cell['cell_id'] for table in record['tables'] for cell in table['cells']}
    assert all(set(fact['evidence_ids']) <= cells for fact in sheet['facts'])
    examples.setdefault(row['split'], record)

splits = {record['document_id']: split for split, record in examples.items()}
vocabulary = Vocabulary.from_training_records(examples.values(), splits)
for split, record in examples.items():
    dataset = ExtractorDataset([record], vocabulary, window_size=16, overlap=4, max_tokens=32)
    batch = collate_windows([dataset[0]])
    assert not batch.label_mask.any()
    print(split, tuple(batch.token_ids.shape))
```

CLI kiểm SHA-256 của ZIP và các file bên trong trước khi mở đích. Lệnh Python và luồng đọc record đã chạy lại trên Windows. Môi trường Google Colab chưa được chạy trực tiếp trong phiên này.

TV2 đọc `record_path` theo split từ `artifact_manifest.json`. TV3 lấy `fact_sheet.json` và `reading_guide.md` theo `packet_dir`. TV4 dùng gói test riêng và danh sách `proposed_test_cohort` trong báo cáo nghiệm thu. `membership_finalization.reports` ghi kết quả `period_end` trên từng mẫu. `HSG_2020_annual_consolidated` nằm ngoài tập có căn cứ kỹ thuật. Dữ liệu chuẩn bị giữ `training_ready=false`. Preprocessing không cần chạy lại khi tiếp nhận.

TV2 có thể bắt đầu thử baseline extraction, tokenization, batching không nhãn, Greedy Oracle trên fixture hoặc dữ liệu có nhãn phù hợp, và triển khai structural features cùng M3a/M3b. Supervised training chính thức cần Verified Silver và validation đã review. Xem [hướng dẫn TV2](../tv2/README.md).
