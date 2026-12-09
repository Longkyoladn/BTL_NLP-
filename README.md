# BTL_NLP-

Đề tài: Tóm tắt báo cáo tài chính tiếng Việt bằng pipeline hai giai đoạn `BiLSTM-Attention` kết hợp `BARTpho` và kiểm chứng tính trung thực số liệu.

## Tài liệu

- [Kế hoạch kiến trúc và phân công 5 thành viên](docs/PHAN_CONG_CONG_VIEC.md)
- [Quy chuẩn đóng góp & PR](CONTRIBUTING.md)
- [Hướng dẫn gán nhãn (TV4)](docs/ANNOTATION_GUIDELINE.md)
- [Hướng dẫn chấm mù đánh giá người (TV4)](docs/BLIND_HUMAN_EVAL_GUIDE.md)
- [Tài liệu TV1 — Dữ liệu & Tiền xử lý](docs/tv1/README.md)
- [Tài liệu TV2 — BiLSTM-Attention Extractor](docs/tv2/README.md)
- [Tài liệu TV3 — BARTpho cơ bản và tích hợp](docs/tv3/README.md)

## Chạy nhanh

```bash
# Chạy toàn bộ kiểm thử unit, contract và integration
pytest

# Chạy pipeline end-to-end trên golden sample
python -m src.pipeline --demo --strict-verified
```

Pipeline mặc định dùng generator mock để kiểm tra tích hợp trên CPU. TV3 đã có bộ đọc
dữ liệu export, chuẩn bị đầu vào theo tokenizer và adapter inference BARTpho; xem tài liệu
TV3 để chạy `--generator bartpho`. Checkpoint mặc định là bản pretrained, chưa fine-tune
trên báo cáo tài chính của nhóm.
