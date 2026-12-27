# TV3 · Kết quả fine-tune BARTpho trên validation

**M3 có nhiều báo cáo qua Verifier nhất trong ba cấu hình V3.** M2 có ROUGE-L cao nhất nhưng cả 26 bản đúng định dạng đều bị Verifier từ chối. Nhóm nên giữ M3 làm mốc cho thử nghiệm sửa lỗi trước khi tích hợp M4.

| Cấu hình | ROUGE-1 | ROUGE-2 | ROUGE-L | Đúng định dạng | VERIFIED | Giây/mẫu |
|---|---:|---:|---:|---:|---:|---:|
| M0 · 1.024 token đầu | 0,00% | 0,00% | 0,00% | 0/32 | 0/32 | 10,23 |
| M1 · Lead-k V3 | 57,20% | 54,74% | 56,32% | 22/32 | 1/32 | 7,58 |
| M2 · TextRank V3 | 67,12% | 64,02% | 65,46% | 26/32 | 0/32 | 8,07 |
| M3 · BiLSTM M3b V3 | 52,78% | 50,71% | 51,96% | 21/32 | 10/32 | 8,40 |
| M5 · Oracle Slots V2 | 92,47% | 90,94% | 91,70% | 32/32 | 27/32 | 8,19 |

M0 là mốc cơ sở dùng văn bản cắt ngắn, không dùng mã chỉ tiêu. M0 có 0 bản đủ điều kiện chạy Verifier. M5 dùng bằng chứng Gold và phiên bản Slots V2 nên chỉ dùng làm tham chiếu. Điểm M5 lấy từ lần chạy gốc, trước thử nghiệm hậu xử lý V3.

![Phân bố kết quả kiểm tra V3](pilot_checks.png)

## Cách đọc kết quả

Cả năm gói đã kiểm tra đều có cùng 32 mã tài liệu validation. Khi chạy lại bộ phân tích định dạng, Verifier TV4 và ROUGE-L trên văn bản đã khôi phục, kết quả khớp với các gói Kaggle. Mẫu sai định dạng nhận ROUGE bằng 0 và không được đưa vào Verifier. VERIFIED phản ánh kiểm tra tự động các phát biểu số liệu, chưa bảo đảm đúng mọi nhận định định tính.

## Vì sao M0 có ROUGE bằng 0?

M0 đã sinh văn bản cho 32 báo cáo. Bộ đọc không nhận diện đủ bốn nhãn đúng thứ tự trong cả 32 bản, nên hệ thống tính điểm 0 cho toàn bộ mẫu. Loss validation giảm từ 0,9972 xuống 0,8068 sau 5 epoch.

Trong phép thử riêng, chỉ đổi `[risks andwatchitems]` và `[risksand watchitems]` thành `[risks_and_watch_items]` trên đầu ra đã lưu. Có 28 bản đúng định dạng, hai bản vẫn lỗi nhãn và hai bản sai độ dài. Verifier từ chối cả 28 bản đủ điều kiện. Bảng trên giữ nguyên kết quả gốc. Sửa nhãn chưa giải quyết được lỗi số liệu.

## Tác động của hậu xử lý V3

| Mô hình | Đúng định dạng trước → sau | VERIFIED trước → sau |
|---|---:|---:|
| M1 | 22 → 22 | 1 → 1 |
| M2 | 28 → 26 | 2 → 0 |
| M3 | 24 → 21 | 11 → 10 |

M2 có bốn bản sai cấu trúc. Hai bản GAS năm 2020 và 2024 qua Verifier trước hậu xử lý nhưng chỉ còn 248 từ sau khi lọc, dưới ngưỡng 250 từ. Trong 26 bản được kiểm tra, 22 bản có lỗi khoản phải thu (42 phát biểu), 9 bản có lỗi chi phí lãi vay và 9 bản có lỗi dòng tiền kinh doanh. Một báo cáo có thể mắc nhiều loại lỗi.

## Việc ưu tiên trước vòng huấn luyện tiếp theo

1. TV2 và TV3 đối chiếu cách tính tổng phải thu. Trong 23/32 báo cáo, giá trị kỳ hiện tại của trường `receivables` ở đầu vào trùng với phải thu ngắn hạn của bản tham chiếu và khác tổng phải thu. Kiểm tra lại các dòng nguồn trước khi sửa. Không đưa số liệu Gold vào đầu vào M1–M3.
2. TV3 kiểm tra sự tương ứng giữa chỉ tiêu, kỳ, đơn vị và mã số liệu. Nếu không có bằng chứng phù hợp, bỏ phát biểu thiếu căn cứ và sinh lại mục bị thiếu từ bằng chứng còn lại.
3. Đánh giá lại trên cùng 32 mẫu, ghi riêng số bản đúng định dạng và VERIFIED trước, sau hậu xử lý. Giữ Gold Test cho lần đánh giá cuối.

Xem [cấu hình và đường cong loss](MODEL_CARD.md) cùng [số liệu từng epoch và mã kiểm tra](validation_pilot.json).
