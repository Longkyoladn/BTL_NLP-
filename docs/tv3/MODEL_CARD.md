# TV3 · BARTpho tóm tắt báo cáo tài chính

Mô hình sinh tóm tắt tiếng Việt gồm bốn mục, dài 250–400 từ. Kết quả pilot phục vụ nghiên cứu. Cần đối chiếu với báo cáo gốc trước khi sử dụng số liệu.

## Cấu hình của năm lượt đã kiểm tra

| Hạng mục | Giá trị |
|---|---|
| Mô hình gốc | `vinai/bartpho-syllable` tại `36eee8b4d648dd99da56462edcda3c5c97f7f3de` |
| Dữ liệu | `tv1-v2-fe90287adcf47561-expanded` · 205 train, 32 validation · pilot do AI kiểm tra |
| Môi trường Kaggle | CUDA, BF16, PyTorch 2.11.0+cu130. Nhật ký chưa ghi tên GPU, VRAM hay thời gian train thực tế |
| Ngân sách token | 1.024 đầu vào, 640 đầu ra |
| Tối ưu | AdamW, seed 42, LR 2e-5, weight decay 0,01, warmup 5%, giảm tuyến tính |
| Batch | 1 mẫu, tích lũy gradient 8 bước, gradient checkpointing, clip norm 1,0 |
| Chọn checkpoint | Validation loss tính theo số token thấp nhất, patience 2. Cả năm đạt thấp nhất ở epoch 5, bước 130 |
| Sinh văn bản | Beam search 4. M0 dùng no_repeat_ngram_size 3 và repetition_penalty 1,0. M1, M2, M3 và M5 lần lượt dùng 0 và 1,03 cho hai tham số này. |
| Tệp cấu hình | [M0](../../configs/generator/train_kaggle.json), [M1/M2/M3 V3](../../configs/generator/train_v3.json) và [M5 Slots V2](../../configs/generator/train_m5_slots.json). Notebook chọn precision theo GPU |

![Đường cong train và validation](pilot_loss.png)

## Giới hạn và bàn giao

[Báo cáo validation](VALIDATION_PILOT.md) phân tích lỗi sai chỉ tiêu, số liệu và định dạng. Khác biệt về mã hóa nhãn và bằng chứng Oracle hạn chế việc so sánh loss M5 với V3. Chưa có kết quả Gold Test hoặc BERTScore trong các gói này.

[Tệp tổng hợp](validation_pilot.json) lưu fingerprint dữ liệu, SHA-256 gói kết quả và SHA-256 của best.pt theo biên nhận Kaggle. Gói kết quả không chứa trọng số nên chưa xác minh trực tiếp checkpoint. Nhật ký ghi commit là `unknown`. Giữ riêng best_model kèm tokenizer, cấu hình, checkpoint và checksum. Khi bàn giao cho TV4 và TV5, cần xác minh trọng số M3 và xuất SummaryDraftV1 cùng độ trễ trên Gold Test cho cả năm cấu hình.
