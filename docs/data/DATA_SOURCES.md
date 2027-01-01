# Nguồn dữ liệu TV1 V2

Đối chiếu card đúng revision ngày 13/12/2026. ViFinQA dẫn giấy phép **CC BY-NC 4.0** của TiniX cho phần nội dung báo cáo. TiniX công bố license trên card ghim. Chỉ thị TV1 V2 §7.1 cho phép thu thập và xử lý cục bộ phi thương mại. Dùng duy nhất file OCR `.txt` trong các prefix đã ghi trong `configs/data/sources.json`. Không thu thập QA, annotation hoặc PDF báo cáo ở đợt này.

| Nguồn | Revision | Số ứng viên |
|---|---|---:|
| [ViFinQA](https://huggingface.co/datasets/HuuDong03uet/ViFinQA/blob/706b744564a3ee50100f22180625e17cf3a25bad/README.md) | `706b744564a3ee50100f22180625e17cf3a25bad` | 223 |
| [TiniX](https://huggingface.co/datasets/tinixai/ocr_annual_financials/blob/efd2d198d0e0c9f467bbc7a4682cc27aeb4d290f/README.md) | `efd2d198d0e0c9f467bbc7a4682cc27aeb4d290f` | 137 |

Attribution: ViFinQA contributors (DSKT-NOWJ), TiniX AI, *TiniX Vietnam OCR Annual Financial Statements (2015–2025)*, 2026, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Manifest giữ URL, revision và tham chiếu disclosure. Raw index cục bộ giữ checksum và ngày tải, kể cả các file cache được tái sử dụng.

Inventory ViFinQA đếm 1973 file text. Chọn báo cáo hợp nhất năm theo mã công ty, năm đường dẫn và đối chiếu kỳ/scope trên trang nguồn khi build. TiniX chỉ bổ sung cặp công ty–năm còn thiếu từ danh mục tháng 7 của từng năm. Phân ngành là phân loại phục vụ tuyển mẫu, dựa trên nhận diện doanh nghiệp và tên trong công bố HOSE. Loại ngân hàng, chứng khoán, bảo hiểm và nhóm chưa đủ căn cứ. Giữ cùng split cho nhóm liên quan đã biết.

| Kỳ | Công bố HOSE qua mirror | SHA-256 | Khoảng hiệu lực ghi trên nguồn |
|---|---|---|---|
| 2022 | [VN100 2022](https://cmsv5.fiingroup.vn/medialib/Crawler/2022/2022-07/2022-07-18/40453_dex-thang-7.2022.pdf) | `d8eb093aa60d8ece18ddf7d6b857ccc115515fda3c7fa18bd3802db7fe8db3dc` | Chưa xác minh đủ |
| 2023 | [VN100 2023](https://static2.vietstock.vn/vietstock/2023/7/17/20230717_20230717_cbtt___danh_sach_thanh_phan_hose_index_thang_7_2023_1.pdf) | `fff8f2ee969df4b3c2b9dbde97426d9ddf6f89819b8edfb417c43af2b7912ba4` | 2023-08-07 đến 2024-02-02 |
| 2024 | [VN100 2024](https://static2.vietstock.vn/vietstock/2024/7/15/20240715_20240715_cbtt___danh_sach_thanh_phan_hose_index_thang_7_2024_1.pdf) | `527385e4ef8781c07aae755fb3563eaee4aad77eb0d2e5799a29f839eb968e84` | 2024-08-05 đến 2025-01-24 |
| 2025 | [VN100 2025](https://static2.vietstock.vn/vietstock/2025/7/16/20250716_cbtt_danh_muc_thanh_phan_hose_index_thang_7_2025.pdf) | `8573aaed26f2f087ac30567b1c943e4112a85f6c3efc6a57faa80b7b3f020eae` | Chưa xác minh đủ |
| 2020 | [VN100 2020](https://cmsv5.fiingroup.vn/medialib/Crawler/2020/2020-10/2020-10-19/41053_ex-thang-10-2020.pdf) | `cbc03f3f03d29354cb28e9000a950389f2c15740e86a48d097e48e51a4b5c80f` | Chưa xác minh đủ |
| 2021 | [VN100 2021](https://cmsv5.fiingroup.vn/medialib/Crawler/2021/2021-10/2021-10-18/60136_dex-thang-7.2021.pdf) | `e1865df963173ccee14e3216bf2bd95d7b0adb502b42dc704fc26bfca9fc808a` | Chưa xác minh đủ |



## Bằng chứng bổ sung ngày 14/12/2026

`period_end` là mốc TV1 áp dụng vì tài liệu dự án quy định HOSE/VN30/VN100 và doanh nghiệp phi tài chính nhưng chưa định mốc membership. Dùng ngày khóa sổ thực tế để tra danh sách ở đúng kỳ. Policy có trạng thái `TEAM_APPROVAL_PENDING`.

- Tái dùng bảng thành phần tháng 7/2023 và tháng 7/2024. Đối chiếu thêm hai bảng cập nhật tháng 10, đều có đủ 100 mã. [HOSE tháng 10/2023](https://cmsv5.fiingroup.vn/medialib/Crawler/2023/2023-10/2023-10-16/20231016_20231016-CBTT-Cap-nhat-thong-tin-BCS-HOSE-Index-thang-10.2023.pdf) · [HOSE tháng 10/2024](https://static2.vietstock.vn/vietstock/2024/10/21/20241021_vn100.pdf)
- Dùng công bố ngay trước ngày khóa sổ riêng của HSG 2021 và CTD 2024/2025. [HOSE tháng 7/2021](https://static2.vietstock.vn/vietstock/2021/7/19/20210719_20210719-CBTT%20-%20Danh%20sach%20thanh%20phan%20HOSE-Index_VNSI%20thang%207%202021.pdf) · [HOSE tháng 1/2024](https://static2.vietstock.vn/vietstock/2024/1/15/20240115_20240115_cbtt___danh_sach_thanh_phan_hose_index_thang_1_2024.pdf) · [HOSE tháng 4/2025](https://staticfile.hsx.vn/Uploads/News/88b97ff751554244b186d5c0323a49fe/20250416_20250416%20CBTT%20Cap%20nhat%20thong%20tin%20BCS%20HOSE-Index%20thang%2004.2025.pdf)
- Với các bảng thiếu ngày cuối, nối ngày áp dụng với kỳ kế tiếp theo lịch và quy tắc công bố. Lịch dựa trên tài liệu và thông báo hiệu lực đương thời, có nhãn nguồn riêng với khoảng ngày in trực tiếp trên công bố. Quy tắc cho phép thay đổi ngoại lệ. Công bố cập nhật gần mốc được ưu tiên khi có đủ bảng. [Quy tắc HOSE-Index 3.1](https://staticfile.hsx.vn/Uploads/LocalFiles/aa9fc7f802f54c8cb39e6a10347ef2e4/20221026_20221025%20Q%C4%90%20788%20ban%20h%C3%A0nh%20QTCS%20HOSE-Index%20ver%203.1.pdf) · [Ngày áp dụng tháng 7/2022](https://www.phs.vn/tin-tuc/hose-danh-muc-co-phieu-thanh-phan-cua-bo-chi-so-hose-index-thang-72022/5609262) · [Ngày áp dụng tháng 7/2025](https://www.phs.vn/tin-tuc/hose-danh-muc-co-phieu-thanh-phan-cua-bo-chi-so-hose-index-ky-thang-72025/6310304)
- HSG xuất hiện trong danh mục giao dịch ETF ngày 03/09/2020 và bảng HOSE tháng 10. Cần danh sách chỉ số có hiệu lực tại 30/09/2020 để khép hồ sơ này. [Công bố danh mục ETF ngày 03/09/2020](https://static2.vietstock.vn/vietstock/2020/9/3/20200903_FUEVN100%20200903%20Basket%20of%20component%20securities%2003%20Sep%202020.pdf#page=1)

Báo cáo nghiệm thu chứa kết quả từng sample, khoảng ngày dùng để đối chiếu, URL, SHA-256 của bảng và số trang/dòng. Registry cùng manifest ban đầu giữ nguyên checksum nguồn mà processed records đã ghim. Các PDF mới chỉ dùng đối chiếu cục bộ, gồm công bố chỉ số và trang BCTC gốc để kiểm tra fact trong sáu draft. Phạm vi tải OCR, quyền sử dụng và quyền phân phối dữ liệu vẫn theo nguồn đã ghi ở trên.
