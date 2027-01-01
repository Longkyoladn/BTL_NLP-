# Lời thuyết trình · Tóm tắt báo cáo tài chính tiếng Việt

34 phần. Đây là lời dẫn để cả nhóm tập trình bày, chưa phân công người nói. Nhấn N trong HTML để xem lời của phần hiện tại.

## 01. Bài tập lớn · Xử lý ngôn ngữ tự nhiên

Em xin chào Thầy và các bạn. Nhóm em trình bày đề tài Tóm tắt báo cáo tài chính tiếng Việt. Bài toán là làm sao rút một báo cáo dài thành nội dung ngắn mà vẫn giữ đúng các con số và có thể kiểm tra lại nguồn.

Giải pháp kết hợp BiLSTM-Attention để chọn bằng chứng, BARTpho để viết bản tóm tắt và Decimal để đối chiếu số liệu. Trước khi vào nội dung, nhóm xin giới thiệu các thành viên.

## 02. Nhóm thực hiện

Nhóm thực hiện gồm năm thành viên: Nguyễn Đức Long, Phạm Bá Nam, Nguyễn Sỹ Trường Sơn, Nguyễn Xuân Bảo và Nguyễn Huy Hoàng. Đây là bài tập lớn môn Xử lý ngôn ngữ tự nhiên, dưới sự hướng dẫn của giảng viên Trần Hồng Việt tại Viện Trí tuệ nhân tạo.

Các thành viên cùng trình bày về dữ liệu, thiết kế mô hình và kết quả thực nghiệm của hệ thống tóm tắt tài chính. Trước khi đi vào bài toán, nhóm xin giới thiệu mạch nội dung của báo cáo.

## 03. Lộ trình trình bày

Bài trình bày có sáu chương. Đầu tiên là bài toán và kiến trúc tổng thể. Tiếp theo là dữ liệu và chuẩn hóa số liệu. Chương ba giải thích ba thành phần mô hình. Chương bốn trình bày kết quả validation dùng để chọn checkpoint.

Chương năm là kiểm thử trên 30 báo cáo Gold từ các doanh nghiệp mới. Cuối cùng, nhóm nêu đánh giá con người, hạn chế và hướng phát triển. Các phần nối với nhau theo luồng từ dữ liệu đầu vào đến bản tóm tắt có kiểm chứng. Nhóm bắt đầu với khó khăn của báo cáo tài chính dài.

## 04. Bài toán

Khó khăn đầu tiên là báo cáo tài chính dài, còn BARTpho chỉ nhận tối đa 1.024 token. Thông tin cần thiết cũng không nằm cạnh nhau mà rải ở bảng kết quả kinh doanh, cân đối kế toán, lưu chuyển tiền và thuyết minh.

Đầu ra cần dài 250–400 từ và có đủ bốn mục như hình. Mỗi con số phải truy về nguồn. Nếu tài liệu không giải thích nguyên nhân biến động, hệ thống cần ghi rõ thay vì suy đoán. Trước khi nêu câu hỏi nghiên cứu, nhóm giới thiệu ý nghĩa các hệ thí nghiệm M0 đến M5.

## 05. Hiểu các hệ M0–M5

Trước khi đọc kiến trúc, cần thống nhất ý nghĩa các tên M0 đến M5. Đây là tên các hệ thí nghiệm. Phần sinh cùng dùng họ BARTpho, còn đầu vào và một số cấu hình xử lý khác nhau.

M0 cắt đầu văn bản. M1 lấy các câu đầu. M2 xếp hạng câu bằng đồ thị. M3 dùng BiLSTM-Attention học từ nhãn để chọn câu. M4 mở rộng M3 bằng kiểm chứng và tối đa một lần sinh lại. M5 dùng bằng chứng Gold để ước lượng chất lượng khi đã có đầu vào tốt.

Với các ký hiệu này, chúng ta có thể đọc các cặp so sánh ở trang tiếp theo để hiểu mỗi thí nghiệm trả lời câu hỏi nghiên cứu nào. Kiến trúc chi tiết của từng hệ sẽ được trình bày trong chương Mô hình.

## 06. Câu hỏi nghiên cứu

Nhóm tập trung vào hai câu hỏi chính. Thứ nhất, BiLSTM có giữ được bằng chứng tốt hơn cách cắt đầu văn bản, Lead-k và TextRank trong cùng ngân sách token không? Thứ hai, khi có lỗi số, cơ chế kiểm chứng và một lần sinh lại giúp được đến đâu?

Các cặp mô hình bên hình được thiết kế để kiểm tra từng đóng góp. Oracle dùng bằng chứng chuẩn để đặt trần chất lượng. Nhánh đa tác tử M6 thuộc hướng mở rộng, chưa phải kết quả hiện tại. Tiếp theo là kiến trúc chung.

## 07. Kiến trúc tổng thể

Hệ thống đi qua bốn tầng. Đầu tiên chuẩn hóa báo cáo và bóc bảng số liệu. Tiếp theo, BiLSTM chọn các câu bằng chứng để BARTpho viết bản nháp. Cuối cùng, bộ kiểm chứng đối chiếu từng số với nguồn.

Nếu đạt, hệ thống trả bản đã kiểm chứng. M4 cho phép sinh lại tối đa một lần khi có lỗi. Nếu vẫn sai thì trả trạng thái từ chối kèm audit. Việc chia tầng giúp nhóm theo dõi lỗi xuất hiện ở đâu. Sau đây là dữ liệu đầu vào.

## 08. Nguồn dữ liệu

Nhóm chọn nguồn OCR từ ViFinQA và TiniX vì dữ liệu còn giữ số trang và bảng HTML. Những thông tin này cần thiết để truy từ một con số trong bản tóm tắt về đúng vị trí trên báo cáo. Nhóm chỉ dùng báo cáo gốc, không dùng phần hỏi đáp của ViFinQA.

Phạm vi hiện tại là doanh nghiệp phi tài chính thuộc VN100 trên HOSE. Ngân hàng, bảo hiểm và chứng khoán có biểu mẫu khác nên cần schema riêng. Với phạm vi đó, nhóm chia dữ liệu như phần tiếp theo.

## 09. Chống rò rỉ

Tổng dữ liệu có 267 báo cáo từ 71 doanh nghiệp. Hình chia thành 205 báo cáo train, 32 validation và 30 Gold Test. Điểm cần nhấn mạnh là mỗi công ty chỉ nằm trong một tập.

Nhóm còn gom các báo cáo liên quan theo công ty mẹ, dấu vân tay nội dung và mức trùng lặp bằng Union-Find. Gold Test được khóa bằng SHA-256. Cách này giúp hạn chế rò rỉ và kiểm tra trên công ty chưa gặp. Tiếp theo là bước chuẩn hóa số liệu.

## 10. Chuẩn hóa N09

Ở bước N09, nhóm xử lý các trường hợp dễ nhầm như tổng và khoản mục con, đơn vị tiền tệ và dòng tiền hoạt động kinh doanh. Các giá trị được đọc bằng Decimal để giữ chính xác dấu âm và phần thập phân.

Biểu đồ cho thấy tỷ lệ khớp cả giá trị lẫn đơn vị trên validation tăng từ 58,7% lên 98,2%, tương ứng 430 trên 438 số liệu. Đây là kết quả chuẩn hóa, chưa phải điểm của bản tóm tắt cuối. Sau đó nhóm tạo nhãn chọn câu và đặc trưng.

## 11. Nhãn và đặc trưng

Nhãn chọn câu được tạo theo Greedy Oracle, cân bằng độ giống với tóm tắt chuẩn và độ phủ số liệu. Dữ liệu rất lệch, gần 90 câu âm mới có một câu dương. Vì vậy, đoán tất cả đều âm vẫn cho Accuracy cao nhưng không giúp chọn bằng chứng.

Nhóm dùng Recall@1024 và F1, đồng thời điều chỉnh trọng số lớp. Hình bên cho thấy 18 đặc trưng được ghép vào vector câu 128 chiều. Bốn nhóm gồm vị trí, mục báo cáo, dấu hiệu số học và từ khóa. Tiếp theo, nhóm đi sâu vào kiến trúc từng hệ, bắt đầu với M0.

## 12. M0 · Truncate

M0 là cấu hình Truncate. Hệ lấy phần đầu văn bản theo ngân sách token và chuyển trực tiếp sang BARTpho. Khi tài liệu dài hơn giới hạn, phần phía sau không đến được mô hình sinh. M0 không xếp hạng hay tìm các câu quan trọng trên toàn báo cáo.

Vai trò của M0 là làm đối chứng để xem cắt đầu tài liệu có đủ không. Với báo cáo tài chính, giải trình và thuyết minh thường nằm sâu phía sau nên dễ bị bỏ qua. Trong cấu hình validation đã bàn giao, M0 không dùng slot.

M0 được chấm kiểm chứng nhưng không có vòng sinh lại M4. Tiếp theo, M1 thay việc cắt thô bằng cách chọn các câu đầu.

## 13. M1 · Lead-k

M1 dùng Lead-k để ưu tiên các câu xuất hiện sớm trong báo cáo. Trong mã nguồn, điểm câu giảm dần theo thứ tự xuất hiện. Bộ chọn sau đó áp dụng giới hạn số câu và ngân sách token, rồi gửi gói bằng chứng sang BARTpho.

Khác với M0 cắt theo token đầu văn bản, M1 chọn theo đơn vị câu và đóng gói bằng chứng. Hệ này đơn giản, không cần học một bộ trích xuất từ nhãn. Nhưng các phần quan trọng nằm cuối báo cáo vẫn dễ bị bỏ qua.

M1 giúp kiểm tra liệu học chọn câu bằng BiLSTM có tốt hơn quy tắc vị trí hay không. Tiếp theo là một cách xếp hạng nhìn trên toàn văn bản.

## 14. M2 · TextRank

M2 dùng TextRank. Mỗi câu được biểu diễn bằng TF-IDF. Độ tương đồng cosine tạo liên kết giữa các câu, sau đó thuật toán kiểu PageRank phân phối điểm quan trọng trên đồ thị. Những câu có điểm cao được chọn trong ngân sách đầu vào.

TextRank không cần nhãn chọn câu và có thể tìm câu ở nhiều vị trí, thay vì chỉ đầu báo cáo. Tuy nhiên một câu giống nhiều câu khác chưa chắc chứa chỉ tiêu tài chính quan trọng hoặc đủ thông tin về kỳ và đơn vị.

Vai trò của M2 là đối chứng không giám sát cho bộ trích xuất học có giám sát. Tiếp theo là M3, mô hình chính do nhóm thiết kế.

## 15. M3 · BiLSTM-Attention + BARTpho

M3 là hệ đề xuất chính của nhóm. Bộ trích xuất học có giám sát kết hợp BiLSTM-Attention và 18 đặc trưng cấu trúc tài chính. Sơ đồ thể hiện hai chiều đọc câu. Mỗi lần xử lý một cửa sổ 128 câu, chồng lấn 32 câu với cửa sổ kế tiếp. Mỗi câu chỉ tính loss một lần.

Attention tạo vector ngữ cảnh từ các trạng thái câu. Mô hình ghép trạng thái từng câu với ngữ cảnh rồi đưa qua bộ chấm điểm. Bước chọn cuối giữ tối đa 15 câu trong 1.024 token. Gói bằng chứng sau đó chuyển sang mô hình sinh.

## 16. Bộ sinh trong các hệ M0–M5

Các hệ dùng chung họ BARTpho nhưng có checkpoint và cấu hình đầu vào riêng. M4 tái sử dụng checkpoint của M3. Trong M1 đến M3, BARTpho nhận câu bằng chứng cùng các mã chỉ tiêu và năm. Mã này gọi là slot, ví dụ net_profit_now thay cho số lợi nhuận sau thuế. Encoder đọc đầu vào, decoder tạo từng token của bản tóm tắt.

Sau khi sinh, M1–M3 dùng Hybrid V4 khôi phục số từ bảng Decimal. M0 không dùng slot; M5 dùng slot chỉ tiêu nhưng không bật Hybrid V4 trong cấu hình bàn giao. Vì vậy điểm đầu cuối phản ánh cả pipeline. Tiếp theo là bước kiểm chứng độc lập.

## 17. Kiểm chứng số liệu

Kiểm chứng không chỉ so xem hai con số có bằng nhau hay không. Bộ kiểm tra còn đối chiếu đơn vị, chỉ tiêu tài chính, kỳ báo cáo và phạm vi hợp nhất hoặc riêng lẻ.

Ví dụ, 535,43 tỷ đồng phải tương ứng với giá trị đầy đủ trong bảng nguồn sau khi đổi đơn vị. Các phép tính giữ độ chính xác Decimal và chỉ làm tròn ở bước hiển thị. Sai kỳ dù đúng số cũng có thể khiến bản nháp bị từ chối. Các hệ đều được chấm kiểm chứng; tiếp theo là M4, cấu hình bổ sung phản hồi và một lần sinh lại.

## 18. M4 · M3 + kiểm chứng + retry

M4 dùng lại bộ trích xuất và checkpoint BARTpho của M3. Phần bổ sung nằm ở điều khiển quy trình sau khi có bản nháp. Bộ kiểm chứng đối chiếu các claim số với nguồn. Nếu có lỗi, hệ gửi thông tin lỗi về bộ sinh và cho phép chạy lại tối đa một lần.

Nếu bản sau vẫn lỗi thì trả REJECTED kèm audit. Hệ không tự thay số bằng giá trị gần nhất. Các cấu hình còn lại cũng được chấm bằng Verifier, nhưng không có vòng thử lại này.

M4 giúp đo số bản được phục hồi và số lỗi được chặn. Gold30 hiện chưa cho thấy tăng tỷ lệ chấp nhận. Tiếp theo là M5, đối chứng dùng bằng chứng chuẩn.

## 19. M5 · Oracle

M5 được gọi là Oracle vì đầu vào của bộ sinh được lấy từ bằng chứng đã gán nhãn chuẩn. Công cụ xuất Oracle chọn câu theo gold_extractive_ids và lấy các fact từ nhãn. Hệ không đưa nguyên bản tóm tắt tham chiếu vào để chép lại.

Ý nghĩa của M5 là xem BARTpho làm được đến đâu khi vấn đề chọn bằng chứng đã được hỗ trợ bằng Gold. Chênh lệch với M3 gợi ý phần chất lượng còn có thể cải thiện ở đầu vào. M5 vẫn có thể sinh sai và vẫn phải được đánh giá.

M5 cần nhãn có sẵn, nên chỉ là đối chứng nghiên cứu. Do slot và hậu xử lý còn khác nhau, chênh lệch điểm cuối cũng không chỉ phản ánh riêng bộ trích xuất.

## 20. Đánh đổi thiết kế

Ba thành phần bổ trợ cho nhau nhưng đều có giới hạn. BiLSTM nhẹ và đọc được toàn văn theo cửa sổ, trong khi mean pooling làm mất một phần thứ tự từ. BARTpho viết mạch lạc nhưng phụ thuộc vào bằng chứng được chọn.

Bộ kiểm chứng xử lý số bằng Decimal, nhưng vẫn dựa vào từ điển chỉ tiêu và chưa kiểm tra được đầy đủ các nhận định định tính. Vì vậy nhóm tách tầng để dễ chẩn đoán, đồng thời dùng nhiều thước đo thay vì chỉ một điểm tổng hợp.

## 21. Hệ thước đo

ROUGE đo mức trùng khớp từ ngữ nên có thể bỏ qua lỗi quan trọng về số. Chẳng hạn, đổi một từ từ triệu thành tỷ làm giá trị tăng một nghìn lần dù câu gần như không đổi.

Nhóm đánh giá riêng tầng chọn câu, tầng sinh văn bản, độ trung thực số liệu và khả năng sử dụng của hệ thống. Hình tóm tắt các nhóm thước đo. Khi đọc kết quả, cần phân biệt điểm văn bản với tỷ lệ bản được chấp nhận. Phần đầu là đánh giá bộ trích xuất trên validation.

## 22. Ablation Extractor

Biểu đồ so sánh Lead-k, TextRank và các bước bổ sung vào BiLSTM. E4 có Recall@1024 là 35,55%, Micro-F1 là 34,79% và chọn đủ bốn mục ở 27 trên 32 báo cáo.

Một kết quả âm là phạt trùng Jaccard làm F1 giảm 3,14 điểm phần trăm. Câu tài chính hợp lệ thường lặp thuật ngữ kế toán. Ngoài ra, N08 dành trước ngân sách cho prompt để tránh cắt mất câu đúng khi dựng đầu vào. Sau đây là quá trình huấn luyện mô hình sinh.

## 23. Huấn luyện BARTpho

Đường loss được lấy từ lịch sử huấn luyện thực tế, gồm năm epoch giai đoạn một và hai epoch giai đoạn hai. Vùng màu đánh dấu giai đoạn tinh chỉnh bổ sung.

Điều quan trọng là loss giảm không bảo đảm bản tóm tắt có số đúng hơn. M1 và M2 đều giảm 11 bản qua kiểm chứng sau tinh chỉnh, trong khi M3 giữ được số bản đạt và cải thiện định dạng. Vì thế chỉ M3 bàn giao trọng số giai đoạn hai. Bảng chốt validation thể hiện lựa chọn cuối.

## 24. Chốt Validation

Trên 32 báo cáo validation, M3 có 27 bản qua kiểm chứng, tương ứng 84,38%. M1 có 26 bản, nên chênh lệch ở phép đo này chỉ là một bản. M3 cũng đạt đủ định dạng ở cả 32 bản và xử lý trung bình 7,99 giây mỗi báo cáo.

Oracle M5 có ROUGE-L cao hơn nhưng cùng số bản đạt với M3. Đây là tập dùng để chọn checkpoint, nên cần kiểm thử trên doanh nghiệp mới trước khi kết luận về khả năng khái quát. Phần tiếp theo là Gold30.

## 25. Frozen Gold Test

Gold Test gồm 30 báo cáo từ 10 doanh nghiệp mới, giữ cố định checkpoint đã chọn. Bảng kết quả hiện có M1 đến M4. Cả bốn hệ có 28 trên 30 bản được chấp nhận và 6,67% bị từ chối.

Number Precision là 100% trong bảng tổng hợp, nhưng đó là phép đo khác với tỷ lệ bản được chấp nhận. Chưa có kết quả M0 và M5 trên Gold30, vì vậy chưa thể đối chiếu với cắt đầu văn bản hoặc Oracle ở tập này. Sau đây là mức chênh lệch giữa bốn hệ.

## 26. So sánh Gold30

Trên Gold30, ROUGE-L của M3 là 28,35%, hơn M1 0,05 điểm phần trăm và hơn M2 0,08 điểm. M4 giữ nguyên điểm của M3. Biểu đồ dùng cùng trục từ 0 đến 30% để không phóng đại chênh lệch.

Đây là mức chênh nhỏ trên 30 báo cáo. Nhóm chưa có cơ sở để khẳng định ưu thế ổn định ở từng doanh nghiệp. Kết quả độ phủ và kết quả văn bản đầu cuối cần được diễn giải riêng. Tiếp theo là hiệu quả thử lại của M4.

## 27. Cơ chế thử lại M4

Mỗi nhóm dấu trong hình tương ứng với 30 báo cáo. Màu teal biểu thị 28 bản được chấp nhận, màu vàng là hai bản bị từ chối. Tổng số bản đạt của M3 và M4 bằng nhau.

Từ hai tổng này, chưa thể xác định bản nào được cứu sau sinh lại hoặc có bao nhiêu bản kích hoạt retry. Cần nhật ký trước và sau trên từng báo cáo để tính tỷ lệ phục hồi. Vì vậy nhóm chỉ kết luận M4 chưa tăng tỷ lệ chấp nhận trong bảng tổng hợp hiện có.

## 28. Diagnostic P1 và P2

P1 đo lượng thông tin còn lại trong gói bằng chứng. Cả 120 gói đều nằm trong 1.024 token. Độ phủ đủ bốn mục của M3b là 70%, so với 13,33% của TextRank và 0% của Lead-k.

Tuy nhiên Fact Recall của M1 đến M4 cùng đạt 92,86%, nên các thước đo phản ánh những khía cạnh khác nhau. P2 không ghi nhận lỗi số để phân chia tỷ trọng A, B, C. Không có mẫu lỗi thì chưa thể nói loại lỗi nào chiếm ưu thế. Tiếp theo là hai phép thử mở rộng.

## 29. Diagnostic P3 và P4

P3 dự kiến thêm câu chứa số gây nhiễu từ thuyết minh hoặc năm cũ ở các mức từ 0 đến 50%. Nhóm sẽ theo dõi độ chính xác số và tỷ lệ claim thiếu bằng chứng khi ngữ cảnh bị nhiễu.

P4 thay có kiểm soát doanh thu và CFO trên 10 mẫu rồi kiểm tra đầu ra có theo số mới không. Ngưỡng 85% là mục tiêu kỳ vọng. Hiện chưa có kết quả hai phép thử, nên chưa thể kết luận về độ bền hoặc việc học thuộc. Sau đây là minh họa truy vết thực tế.

## 30. Trường hợp REE 2024

Ví dụ này dùng nhãn tham chiếu Gold của REE năm 2024. Doanh thu thuần là 8.383,67 tỷ đồng, giảm 2,17% so với năm trước. Mã p12-t1-r3-c3 dẫn về trang 12, bảng 1, hàng 3 và cột 3.

Điểm cần chú ý là nhãn không tự suy đoán nguyên nhân khi nguồn chưa có giải trình riêng. Đây là minh họa cách truy vết từ câu về ô bảng, chưa phải cặp đầu ra trước và sau M4. Cuối cùng, nhóm bổ sung đánh giá con người cho các khía cạnh máy chưa đo đầy đủ.

## 31. Đánh giá con người

Đánh giá mù ẩn tên hệ thống và chấm thang một đến năm trên bốn tiêu chí. Chính xác xem số và ngữ cảnh có khớp không. Đầy đủ xem có đủ mục và đúng độ dài. Mạch lạc xem câu có dễ đọc, ít lặp. Hữu ích xem nhận định có bằng chứng.

Nhóm cần đo độ đồng thuận giữa người chấm thay vì chỉ lấy trung bình điểm. Hiện chưa có kết quả chấm mù để báo cáo. Đánh giá này cũng giúp bổ sung phần nhận định định tính mà Verifier còn hạn chế.

## 32. Kết luận và hướng đi

Kết quả rõ nhất của BiLSTM trong các số liệu hiện có là độ phủ đủ bốn mục. M3b đạt 70% trên Gold30, cao hơn TextRank. Tuy nhiên chênh lệch ROUGE-L giữa các hệ nhỏ và M4 chưa tăng tỷ lệ bản được chấp nhận.

Vì vậy nhóm giữ kết luận trong đúng phạm vi 30 báo cáo và 10 doanh nghiệp. Các bước tiếp theo là chấm mù, đối chứng với M6 về chất lượng và chi phí, rồi mở rộng sang báo cáo quý hoặc bán niên. Trang tiếp theo là các tài liệu nền tảng.

## 33. Tài liệu và tái lập

Đề tài kế thừa mô hình BARTpho cho tiếng Việt và các hướng trích xuất như TextRank, SummaRuNNer và PreSumm. Nhóm dùng ROUGE và BERTScore cùng các phép kiểm tra số liệu, định dạng và độ trễ.

Dữ liệu báo cáo đến từ ViFinQA và TiniX. Mã nguồn và notebook thực nghiệm được lưu trong repository của nhóm. Các tài liệu này giúp người đọc đối chiếu phương pháp, còn kết luận thực nghiệm cần dựa vào đúng tập dữ liệu và checkpoint đã báo cáo. Nhóm xin kết thúc phần trình bày.

## 34. Cảm ơn và hỏi đáp

Nhóm em xin cảm ơn Thầy và các bạn đã lắng nghe. Qua đề tài, nhóm xây dựng quy trình chọn bằng chứng, sinh tóm tắt và kiểm chứng số liệu có thể truy về nguồn.

Nhóm cũng đã nêu những giới hạn còn lại, đặc biệt là quy mô kiểm thử, độ trung thực của nhận định định tính và các thí nghiệm chưa có kết quả. Nhóm rất mong nhận được câu hỏi và góp ý về thiết kế hệ thống cũng như cách đánh giá.

