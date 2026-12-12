# BTL_NLP-

Đề tài: Tóm tắt báo cáo tài chính tiếng Việt bằng pipeline hai giai đoạn `BiLSTM-Attention` kết hợp `BARTpho`, tầng kiểm thử chẩn đoán trung gian và kiểm chứng tính trung thực số liệu (`Decimal`).

## Tài liệu dự án (v2)

- [Kế hoạch dự án & phân công 5 thành viên (v2)](docs/PHAN_CONG_CONG_VIEC.md)
- [Kế hoạch thực nghiệm M0–M5 & 4 Diagnostic Probes (v2)](docs/KE_HOACH_THUC_NGHIEM_V2.md)
- [Hồ sơ bàn giao công việc theo từng thành viên](docs/ban_giao/README.md)
- [Quy chuẩn đóng góp & PR](CONTRIBUTING.md)
- [Hướng dẫn gán nhãn (TV4)](docs/ANNOTATION_GUIDELINE.md)
- [Kịch bản dựng & kiểm định gói gán nhãn](docs/ANNOTATION_PLAYBOOK.md)
- [Hướng dẫn chấm mù đánh giá người (TV4)](docs/BLIND_HUMAN_EVAL_GUIDE.md)
- [Tài liệu TV1 — Dữ liệu & Tiền xử lý](docs/tv1/README.md)
- [Tài liệu TV2 — BiLSTM-Attention Extractor](docs/tv2/README.md)

## Chạy nhanh

```bash
# Chạy toàn bộ kiểm thử unit, contract và integration
pytest

# Chạy pipeline end-to-end trên golden sample
python -m src.pipeline --demo --strict-verified
```
