# FinBrief · Tóm tắt báo cáo tài chính

Mỗi thành viên chạy web trên máy của mình. Bản cơ bản có sẵn 30 kết quả M3, bảng so sánh M0–M5, đối chiếu số liệu, trích câu từ PDF/JSON và tải báo cáo. Các chức năng này chạy trên CPU, không cần checkpoint hay tài khoản Kaggle.

## Tải nhánh web và chạy lần đầu

Cần Git và Python 3.11 trở lên. Mở PowerShell ở thư mục muốn đặt bản demo. Hai lệnh đầu tạo bản sao riêng tên `FinBrief` để giữ nguyên nhánh đang làm của mỗi thành viên. Nếu đã ở trong thư mục chứa `streamlit_app.py`, bỏ qua hai lệnh đầu.

```powershell
git clone --depth 1 --single-branch --branch finbrief-web https://github.com/Longkyoladn/BTL_NLP-.git FinBrief
Set-Location FinBrief
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Trên macOS hoặc Linux, dùng `cd FinBrief`, `python3 -m venv .venv` và thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.

Mở [http://127.0.0.1:8501](http://127.0.0.1:8501) trên chính máy vừa chạy lệnh. Giữ cửa sổ lệnh khi demo. Dùng Ctrl+C để dừng. Nếu cổng 8501 đã được dùng, thêm `--server.port 8502` vào lệnh cuối rồi mở địa chỉ mà Streamlit in ra.

Lần sau, nhấp đúp **Mo_FinBrief.cmd** trên Windows hoặc chạy lại lệnh cuối. Để cập nhật bản sao riêng, dừng ứng dụng rồi chạy `git pull --ff-only` trong thư mục `FinBrief`. Cài lại nhóm thư viện `web` nếu có thay đổi phụ thuộc.

## Demo trong hai phút

1. Chọn **Báo cáo mẫu**, **CRE** và **2021**. Kết quả M3 có sẵn với 25/25 số liệu khớp. Thời gian hiển thị là thời gian của lần chạy đã lưu.
2. Mở **Đối chiếu số liệu**, tìm “doanh thu”. Đối chiếu 5.597,58 tỷ đồng với giá trị gốc và vị trí ô trên trang 8. Tab **Bằng chứng** có các câu, bảng số liệu và mã ô nguồn.
3. Chọn **Rút gọn** để xem câu đầu của mỗi mục có dữ liệu. Trạng thái kiểm chứng luôn thuộc bản đầy đủ. Chọn **Tải báo cáo** để lưu HTML in được, văn bản hoặc JSON có bằng chứng. Mở HTML và nhấn Ctrl+P để lưu PDF.
4. Đổi sang **DHC 2022** để xem trường hợp bản sinh chỉ có 248 từ. Hệ thống không xuất bản tóm tắt bị từ chối.
5. Mở **So sánh mô hình** để xem M0–M5 trên toàn bộ Gold Test. M4 dùng M3 và cho phép thử lại một lần. M5 dùng bằng chứng chuẩn.

## Tóm tắt tài liệu khác

- Trong **Tải tệp lên**, chọn báo cáo năm dạng PDF có thể chọn chữ (tối đa 150 trang) hoặc JSON DocumentRecordV1 của TV1. Giới hạn mỗi tệp là 30 MB. Để thử JSON, tải **Tải JSON đầu vào** bên báo cáo mẫu.
- Với PDF, nhập đúng mã doanh nghiệp, năm và phạm vi. Dùng tài liệu năm tài chính kết thúc ngày 31/12. PDF quét ảnh cần OCR trước. Bảng thiếu đường kẻ, năm hoặc đơn vị có thể không trích được đầy đủ.
- **Trích câu nhanh** lấy câu gốc theo chủ đề, ưu tiên thông tin có số liệu và dùng TextRank hoặc Lead-K. Chế độ này không chạy BARTpho và chưa qua bộ kiểm chứng. Chỉ hiển thị các mục tìm được trong tài liệu.
- Muốn sinh bốn mục, chọn một cấu hình BARTpho khả dụng rồi nhấn **Tạo bản tóm tắt**. Nếu thiếu chỉ tiêu lõi, hãy dùng JSON đã chuẩn hóa hoặc trích câu nhanh. Không có chế độ giả lập.
- Dữ liệu tải lên được xử lý trong bộ nhớ của tiến trình Streamlit. Ứng dụng mặc định chỉ lắng nghe trên máy cục bộ. Nên dùng báo cáo công khai khi trình diễn.

## Tùy chọn chạy BARTpho với checkpoint của nhóm

Chỉ cài thêm khi muốn sinh lại bằng mô hình. Lấy checkpoint đã bàn giao từ TV3 và trọng số BiLSTM từ TV2 nếu cần dùng M3/M4 trên tệp mới. Chỉ cần giải nén mô hình định chạy.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web,tv2,tv3]"
```

Giải nén các bộ trọng số của nhóm theo cây thư mục. Giữ nguyên toàn bộ tệp tokenizer, cấu hình, SHA256SUMS.json và trọng số của mỗi best_model.

```text
checkpoints/
  tv3/
    M1/best_model/
    M2/best_model/
    M3/best_model/
  tv2/
    bilstm_best.ckpt
```

Có thể đặt biến môi trường `TV3_CHECKPOINT_DIR` trỏ đến thư mục cha của M1, M2, M3 và `TV2_CHECKPOINT` trỏ đến tệp BiLSTM tin cậy của TV2. Không tải trọng số từ người dùng qua web.

- M1 và M2 dùng Lead-K hoặc TextRank. M3 và M4 trên tệp mới cần thêm checkpoint BiLSTM.
- Với 30 mẫu sẵn có, có thể chạy lại BARTpho M3/M4 bằng bằng chứng BiLSTM đã lưu. Pipeline đối chiếu dấu vân tay của tài liệu trước khi dùng lại. Tệp người dùng tải lên đi theo luồng riêng.
- BARTpho dùng Hybrid V4, tự chọn GPU CUDA nếu có, nếu không sẽ dùng CPU. Thời gian chạy CPU có thể đến vài phút. Khi thiếu trọng số, ứng dụng ẩn cấu hình tương ứng.
- Kiểm thử bằng `python -m pytest tests/test_streamlit_demo.py` sau khi cài thêm nhóm thư viện `dev`.
