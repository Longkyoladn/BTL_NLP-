# Tiến độ TV2

## Giai đoạn 0 và 1

- Nhánh `feat/extractor-tv2` được tạo từ `main` tại `9b38288`.
- Đã có bộ đọc record, Lead-k, TF-IDF/TextRank, bộ chọn theo ngân sách và CLI
  xuất EvidenceBundle bản nháp.
- Đã kiểm thử trên Codex Cloud với Python 3.12.14. `unittest` chạy 23 test,
  tất cả pass. Coverage dòng của module extractor là 93% (172/184). Ruff
  lint, Ruff format check và mypy đều pass.

| Chạy CLI trên fixture TV1 | Câu đã chọn theo thứ tự nguồn | Token tạm tính | Mã thoát |
|---|---|---:|---:|
| Lead-k, k=2, budget=25 | `p1-s1`, `p1-s2` | 17 | 0 |
| TextRank, k=2, budget=25 | `p1-s1`, `p2-s1` | 24 | 0 |
| Lead-k, budget=1 | `NO_EVIDENCE` | 0 | 3 |

Fixture là dữ liệu tổng hợp chưa gán nhãn. Kết quả trên xác minh cách chạy,
thứ tự và ngân sách của CLI. Chất lượng trích xuất cần được đo trên dữ liệu
đã duyệt.

## Review trước Giai đoạn 2

- Đã sửa điều kiện hội tụ TextRank, loại câu trắng trước khi tính điểm,
  xác thực span thiếu marker tọa độ và giữ dấu nguồn gốc trang.
- `pytest` pass 28 test và 16 subtest. Coverage dòng đạt 94% (176/187).
  Ruff lint, Ruff format check và mypy đều pass.
- Benchmark CPU đo xếp hạng và chọn câu trên nội dung tổng hợp sinh trong
  bộ nhớ. Mỗi cấu hình chạy ba lần trong tiến trình riêng, báo trung vị
  thời gian và RSS đỉnh của TextRank, tính cả Python.

| Câu | Từ vựng giữa các câu | Lead-k | TextRank | RSS đỉnh TextRank |
|---:|---|---:|---:|---:|
| 1.000 | 4 nhóm chủ đề | 0,8 ms | 0,73 s | 16,38 MiB |
| 1.500 | 4 nhóm chủ đề | 0,8 ms | 1,68 s | 18,75 MiB |
| 1.500 | Hầu hết từ xuất hiện trong mọi câu | 8,2 ms | 5,89 s | 25,12 MiB |

TextRank giữ đồ thị thưa trong bộ nhớ. Thời gian tính cạnh vẫn tăng
khi nhiều câu chia sẻ cùng từ. Số đo dùng dữ liệu tổng hợp và chỉ bao
gồm xếp hạng, chọn câu.

## Cần phối hợp

- TV3/TV4/TV5 chốt ngân sách BARTpho, cách mang fact từ ô bảng và schema chung.
- Corpus đủ điều kiện và nhãn đã duyệt là đầu vào cho giai đoạn huấn luyện
  và đánh giá chính thức.
