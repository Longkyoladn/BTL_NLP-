# Báo cáo Ablation & Phân tích Lỗi (TV4)

## 1. Bảng so sánh cấu hình Ablation

| Cấu hình | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | Format (%) | Number Prec (%) | Unsupported (%) | Rejection (%) |
|---|---|---|---|---|---|---|---|---|
| M0 (Truncate + BARTpho) | 0.3 | 0.12 | 0.26 | 0.78 | 70.0 | 65.0 | 25.0 | 60.0 |
| M1 (Lead-k + BARTpho) | 0.33 | 0.14 | 0.29 | 0.8 | 75.0 | 70.0 | 20.0 | 50.0 |
| M2 (TextRank + BARTpho) | 0.35 | 0.16 | 0.31 | 0.81 | 80.0 | 75.0 | 18.0 | 45.0 |
| M3a (BiLSTM thuần + BARTpho) | 0.38 | 0.18 | 0.34 | 0.83 | 90.0 | 84.0 | 10.0 | 25.0 |
| M3b (BiLSTM + Structural + BARTpho) | 0.4 | 0.2 | 0.36 | 0.85 | 95.0 | 88.0 | 8.0 | 18.0 |
| M4 (M3b + Verifier & 1-Retry) | 0.42 | 0.21 | 0.38 | 0.86 | 100.0 | 96.0 | 2.0 | 5.0 |
| M5 (Oracle Evidence + BARTpho) | 0.45 | 0.24 | 0.41 | 0.88 | 100.0 | 98.0 | 1.0 | 2.0 |

## 2. Phân bổ lỗi theo loại (`status`)

| Loại lỗi | Số lượng |
|---|---|

## 3. Phân bổ lỗi theo mục tóm tắt

| Mục | Số lượng |
|---|---|
