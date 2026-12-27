# Chạy thử BARTpho trên Kaggle với dữ liệu TV1 mở rộng

## Chuẩn bị

Dùng ba file trong `artifacts/tv3-kaggle/`. Mở một notebook mới, nhập `tv3_finetune_kaggle.ipynb`. Khi đã có quyền đưa dữ liệu lên Kaggle, tạo dataset riêng tư với `tv3_kaggle_source.zip` và `tv3_expanded_pilot.zip`, rồi gắn vào notebook. Có thể dùng cả hai ZIP hoặc hai thư mục đã giải nén. Không gắn đồng thời nhiều bản. Không đưa dữ liệu lên kho công khai.

Bật một GPU và Internet để lấy thư viện và trọng số. Notebook dùng PyTorch có sẵn, chọn BF16 khi GPU hỗ trợ và FP16 trong trường hợp còn lại. Nên dùng môi trường PyTorch từ 2.6 nếu checkpoint Hugging Face ở định dạng PyTorch. Giữ cùng precision khi so sánh.

## Chạy

1. Chạy các ô với `RUN_TRAIN=False`, `RUN_PREDICT=False` và `EXPERIMENTS=["M0"]`. Xem kết quả kiểm tra có `ready=true`, 205 mẫu train và 32 validation.
2. Đặt `RUN_TRAIN=True` ở ô tham số rồi chạy lại từ ô đó. Mỗi phiên nên chạy một cấu hình. Thử M0 trước, sau đó M5, M1, M2. M5 dùng bằng chứng Oracle và chỉ để so sánh giới hạn trên. M3 cần checkpoint hoặc đầu ra BiLSTM từ TV2.
3. Sau khi có `best_model`, bật `RUN_PREDICT=True`, tắt `RUN_TRAIN`, chạy lại ô tham số và các ô kiểm tra, vẽ biểu đồ, dự đoán. Giữ `PREDICT_SPLIT="validation"`. File dự đoán đã có sẽ không bị ghi đè.
4. Lưu phiên bản riêng tư để giữ `/kaggle/working/tv3_runs/<M>`. Lưu cả last.pt, best.pt, hai biên nhận SHA-256, best_model, result.json, history.json, loss.png, lr.png, JSONL và metrics. Tránh lưu công khai thư mục working, nhất là khi Kaggle chưa tự giải nén dữ liệu.
5. Để tiếp tục phiên khác, gắn output cũ do bạn tạo và trỏ PREVIOUS_RUNS đến thư mục tv3_runs ở ô resume. Chạy ô sao chép một lần trong phiên mới. Giữ nguyên code, mô hình, dữ liệu, số epoch, precision và siêu tham số. Notebook tự tiếp tục từ last.pt nếu có. Không dùng checkpoint không rõ nguồn gốc.

## Cách đọc kết quả

- Best theo validation loss có trọng số token. Tối đa 5 epoch, dừng sau 2 epoch không cải thiện. AdamW, LR 2e-5, warmup 5% số bước, giảm tuyến tính, batch 1 tích lũy 8, seed 42, input 1024 và target 640.
- Dự đoán Validation sau huấn luyện đo ROUGE-1/2/L, tỷ lệ đúng định dạng, thời gian sinh và verified_draft_rate. Tỷ lệ cuối tính số bản đúng định dạng vượt bộ kiểm tra TV4 chia cho toàn bộ mẫu. Đây là chỉ số cấp bản tóm tắt. Bản lỗi định dạng nhận ROUGE bằng 0.
- Chạy thử dùng cờ `--pilot` và không đọc Test. Để nghiệm thu, nhóm cần xác nhận dữ liệu, nhãn Validation và kiểm tra tay Silver (15–20% nếu dùng Silver). Với manifest chính thức chạy audit --train-only trước train. Dự đoán Test dùng manifest đủ ba split có frozen_test_manifest, không dùng --pilot. Không đổi cờ duyệt để thay thế kiểm tra tay.
- M1 và M2 dùng Fact Sheet tái tạo từ tài liệu nguồn. M2 xếp hạng các câu tối đa 600 ký tự sau khi bỏ bảng HTML khỏi đồ thị. Các ô bảng đi qua Fact Sheet. Giữ bộ đóng gói gọn đã tích hợp trong inputs.py. Không chạy mã Python đính kèm trong ZIP TV1.

## Tái tạo trên máy

Từ thư mục dự án, dùng Python trong môi trường TV3 với đường dẫn ZIP mở rộng của TV1 và thư mục đầu ra mới.

```powershell
python -m src.models.generator.prepare_expanded "$HOME/Downloads/tv1-v2-fe90287adcf47561-expanded-official-train-validation.zip" data/tv3-new
python -m src.models.generator audit --pilot --experiment M0 --manifest data/tv3-new/tv3_manifest.json --output artifacts/audit-m0.json
```

Bản đang dùng nằm trong `data/tv3-expanded-v2`. Thư mục `data/tv3-expanded` là bản trung gian có lỗi ngân sách TextRank, không sử dụng.
