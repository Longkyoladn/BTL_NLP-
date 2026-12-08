# Quy chuẩn đóng góp (CONTRIBUTING)

Tài liệu tóm tắt quy trình Git, contract và kiểm thử dựa trên `docs/PHAN_CONG_CONG_VIEC.md` (§6–§7).

## 1. Quy tắc nhánh và PR
- Không push trực tiếp lên `main`; mọi thay đổi đi qua nhánh `feat/<module>-<mo-ta>`, `fix/...`, `docs/...` và Pull Request.
- Rebase/merge từ `origin/main` thường xuyên để tránh conflict.
- Không commit raw dataset, PDF, checkpoint (`*.ckpt`, `*.pt`), log, `.env`, hay file nhị phân `__pycache__/*.pyc`.

## 2. Hợp đồng V1 dùng chung (`schemas/`)
- Mọi module trao đổi qua `schemas/contracts.py` (`DocumentRecordV1Contract`, `EvidenceBundleV1Contract`, `SummaryDraftV1Contract`, `VerifiedSummaryV1Contract`, `FactItemV1`).
- Không sử dụng `float` cho giá trị tiền tệ/số liệu tài chính; bắt buộc dùng `Decimal` hoặc chuỗi số chuẩn hóa.
- Thay đổi phá vỡ tương thích phải đi qua PR riêng và được owner các module liên quan duyệt.

## 3. Kiểm thử trước khi mở PR
```bash
pytest
python -m src.pipeline --demo --strict-verified
```
