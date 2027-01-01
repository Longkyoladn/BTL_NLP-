# TV3 · Cấu hình BARTpho đã chọn

Mục tiêu là tóm tắt báo cáo tài chính tiếng Việt thành bốn mục, dài 250–400 từ. [Báo cáo validation](FINETUNE_EXPERIMENT_REPORT.md) mô tả chất lượng và giới hạn sử dụng.

| Thành phần | Thiết lập |
|---|---|
| Mô hình nền | vinai/bartpho-syllable tại 36eee8b4d648dd99da56462edcda3c5c97f7f3de |
| Dữ liệu đánh giá | N09, 205 mẫu train và 32 mẫu validation, chế độ pilot_ai_checked |
| Môi trường | Kaggle CUDA, BF16, PyTorch 2.11.0+cu130 theo nhật ký hiện có. Chưa xác định loại GPU |
| Huấn luyện | AdamW, seed 42, batch 1, tích lũy 8 bước, warmup 5%, giảm tuyến tính, weight decay 0,01, clip norm 1,0 |
| Sinh văn bản | Tối đa 1.024 token đầu vào, 640 token mới, 4 beams. M0 chặn lặp cụm 3 token. Các mô hình còn lại dùng repetition penalty 1,03 |
| Chọn epoch | Validation loss thấp nhất trong mỗi lượt chạy. Sau đó so sánh các lượt theo bảng thực nghiệm |

## Cấu hình bàn giao

Mỗi mô hình đã hoàn thành **5 epoch huấn luyện ban đầu và 2 epoch tinh chỉnh bổ sung**. Tổng số epoch chạy thử của một mô hình là 7. Checkpoint bàn giao của M3 kế thừa 5 epoch đầu và 2 epoch bổ sung. Với M0, M1, M2 và M5, trọng số bàn giao dừng ở epoch 5 của giai đoạn 1.

| Mô hình | Phương pháp | Giai đoạn chọn | Epoch trong giai đoạn | Validation loss | Hậu xử lý khi đo N09 |
|---|---|---:|---:|---:|---|
| M0 | Truncate | 1 | 5 | 0,8068 | Không dùng slots |
| M1 | Lead-k | 1 | 5 | 0,4581 | Mã chỉ tiêu và năm, hậu xử lý kết hợp |
| M2 | TextRank | 1 | 5 | 0,4553 | Mã chỉ tiêu và năm, hậu xử lý kết hợp |
| M3 | BiLSTM-Attention | 2 | 2 | 0,3109 | Mã chỉ tiêu và năm, hậu xử lý kết hợp |
| M5 | Oracle | 1 | 5 | 0,2709 | Mã chỉ tiêu, không dùng hậu xử lý kết hợp |

Tốc độ học ban đầu lần lượt là 2e-5 và 5e-6. Giai đoạn 2 của M1, M2, M3 và M5 nhân đôi trọng số lỗi trên các mã đặc biệt khi train. Validation loss không nhân trọng số. Xem [phân tích lựa chọn](FINETUNE_EXPERIMENT_REPORT.md) và [35 dòng số liệu theo epoch](loss_by_epoch.csv).

![Giai đoạn 1, năm epoch mỗi mô hình](loss_phase_1.png)

![So sánh train loss và validation loss bằng cột nhóm ở hai epoch tinh chỉnh](loss_phase_2.png)

Trong CSV, best_in_phase đánh dấu epoch có validation loss thấp nhất của từng lượt. selected_for_handoff đánh dấu đúng một checkpoint bàn giao cho mỗi mô hình. Cột source phân biệt nhật ký trực tiếp (archive), số liệu pilot đã tổng hợp (pilot_summary) và kết quả đọc lần trước (previous_result_review).

## Nhận diện trọng số

Đã kiểm tra 44 tệp có mã SHA-256 trong [năm gói bàn giao](checkpoint_manifest.json). Bảng tham số và biểu đồ mô tả năm mô hình bàn giao.

Đối chiếu SHA-256 của model.safetensors với biên nhận và kiểm tra cấu hình sinh khi nạp. Tệp best.pt có định dạng và mã kiểm tra khác.

| Bản chọn | SHA-256 của model.safetensors | Mức kiểm tra |
|---|---|---|
| M0 | 685e57a0472ed0700db9e145499312619441fe733bdd8f8046782da563faac95 | Khớp ZIP trọng số và nguồn trước tinh chỉnh |
| M1 | e540295d4fd1880d51a9878d29e83df2d3857320f6000d2e10b75a74cff0bc75 | Khớp mã trong notebook M1 |
| M2 | ab9600f923a248a02e2b79029bdde84f8880f1ea96684c019eda1a9c61b9b264 | Khớp nguồn trong decision.json |
| M3 | 1c48ee4e9cd1da6d85893a3b601ec132398c18beff3a6f860c076d72786631c6 | Khớp biên nhận nội bộ và cấu hình kết hợp. ZIP kết quả không chứa mã trọng số xuất ra |
| M5 | 06ae5c2e75c03af79802fa5f6e4b52de14c2c396983f240781b3b8cb9cf5ff2f | Khớp nguồn trước tinh chỉnh của M5 |

Giữ cấu hình hybrid_v4 khi đánh giá lại M1 và M2 với trọng số ban đầu. Thư mục best_model cũ có thể chứa cấu hình sinh khác. Với M5, chỉ dùng bằng chứng Oracle trong thí nghiệm đối chứng. Không dùng kết quả làm căn cứ tự động cho các quyết định tài chính.
