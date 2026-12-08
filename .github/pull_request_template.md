## Mục tiêu PR
<!-- Mô tả ngắn gọn mục tiêu, issue liên quan và hành vi trước/sau -->

## Module ảnh hưởng
- [ ] `schemas/` (Contract V1)
- [ ] `src/data/`, `src/preprocess/` (TV1)
- [ ] `src/models/extractor/` (TV2)
- [ ] `src/models/generator/` (TV3)
- [ ] `src/verifier/`, `src/evaluation/` (TV4)
- [ ] `src/pipeline/`, CI/Docs (TV5)

## Checklist Definition of Done (§7.2)
- [ ] Có test mới (unit / contract / regression) và chạy pass cục bộ (`pytest`)
- [ ] Không thay đổi contract ngầm; nếu sửa `schemas/`, đã cập nhật fixture consumer liên quan
- [ ] Không commit `__pycache__/`, `*.pyc`, raw PDF/dataset, checkpoint, secret hoặc file > 10 MB
- [ ] Nếu thêm dependency mới, đã nêu rõ license và lý do trong `pyproject.toml`
- [ ] Đã có owner chuyên môn review trước khi TV5 merge
