# Nhìn dữ liệu trước khi viết vòng lặp

Đọc câu hỏi cuối của đề trước. Một bảng hoa với bốn đặc trưng có thể dùng cho hai mục đích. Khi cần đoán loài, y là cột tên loài. Khi cần chia cụm, bỏ tên loài khỏi phép tính khoảng cách, rồi dùng nó để đánh giá nếu đề yêu cầu.

| Đầu vào và yêu cầu | Thuật toán | Thay gì trong code? |
|---|---|---|
| Cạnh cùng chi phí, hỏi ít bước nhất | BFS | `neighbors(state)`, điều kiện đích |
| Yêu cầu đúng thứ tự duyệt sâu | DFS, DLS hoặc IDS | Thứ tự các đỉnh con, giới hạn độ sâu |
| Cạnh không âm khác chi phí | UCS | Hàm sinh cặp (đỉnh kế, chi phí) |
| Có heuristic và cần đường có tổng chi phí nhỏ nhất | A* | Chọn h là cận dưới chi phí còn lại, h(đích)=0 |
| Câu hỏi yêu cầu ưu tiên nút gần đích theo ước lượng | Greedy Best-First | Điểm ưu tiên h |
| Chỉ được chuyển sang hàng xóm có điểm tốt hơn | Hill climbing | Thay hàm score. Có thể dừng ở cực đại cục bộ |
| Hai người lần lượt chọn nước đi | Minimax, Alpha–Beta | Nước hợp lệ, độ sâu, điểm theo góc nhìn MAX. Thứ tự con ảnh hưởng số nhánh cắt |
| Có đặc trưng số, không có nhãn, đề cho k | K-Means hoặc K-Medians | Chọn cột, hàm khoảng cách, cách cập nhật tâm |
| Nhãn nhị phân | PLA, logistic hoặc MLP | Mã hóa nhãn cho đúng mô hình, xác định loss |
| Nhiều lớp | Softmax hoặc nhiều neuron một-chọi-còn-lại | Số đầu ra, cách chọn lớp có điểm lớn nhất |
| Cho biểu thức hàm | Đạo hàm, Gradient Descent | Biến cần đạo hàm, điểm đầu, tốc độ học |

## Đề nói “độ dài” hay “tính điểm”

- Trên lưới bốn hướng, mỗi bước giá 1, độ dài đường đi là số cạnh, bằng số ô trên đường trừ 1. Đề lâu đài yêu cầu **số ô**, nên ghi cả ô bắt đầu. Thứ tự mở rộng có thể chứa ô nằm ngoài đường đáp án. Khi có nhiều đường tối ưu, thứ tự sinh hàng xóm quyết định một trong các kết quả hợp lệ.
- Với hai điểm chênh (3,4), Manhattan bằng 7, Euclid bằng 5, bình phương Euclid bằng 25. A* dùng $g+h$. Nếu cho đi chéo, đổi cả chi phí cạnh và heuristic cho phù hợp. Với nhiều đích, dùng khoảng cách tới đích gần nhất để tìm một đích.
- K-Means tối thiểu tổng bình phương Euclid **trong từng cụm**, dùng trung bình cộng từng chiều. K-Medians tối thiểu tổng khoảng cách Manhattan, dùng trung vị từng chiều. Nếu đề chỉ đổi phép gán sang Manhattan nhưng vẫn chỉ định tâm trung bình, mô tả rõ đây là biến thể và theo dõi đúng đại lượng đã chọn.
- Từng vòng gán và cập nhật không tăng hàm mục tiêu của cặp khoảng cách/tâm tương ứng. Khi đạt giới hạn `max_iter`, nhãn trả về được gán theo tâm cuối. Hòa chọn cụm đầu tiên. Code giữ nguyên tâm cụm rỗng. Trên dữ liệu có nhiều điểm trùng hoặc khởi tạo tâm trùng, một số cụm có thể rỗng.
- Với elbow, chạy nhiều khởi tạo cho từng k rồi xem nơi mức giảm chi phí bắt đầu nhỏ đi. k bằng số điểm phân biệt cho chi phí 0, thường không hữu ích để khái quát. Khi có nhãn, purity là tổng số mẫu thuộc lớp chiếm đa số trong từng cụm chia tổng số mẫu. Purity cho phép nhiều cụm chung một lớp và có xu hướng tăng khi tăng k. Nếu đề yêu cầu ghép một-một, phải tối ưu phép ghép giữa cụm và lớp.
- Với ma trận xoay, điểm là số cặp ô kề cạnh cùng giá trị. Xoay giữ nguyên các cặp bên trong khối. Ví dụ dùng cận dưới số lần xoay dựa vào số cạnh biên có thể thay đổi. A* giải chính xác các bảng nhỏ, số trạng thái tăng nhanh với kích thước bảng.
- Với mạng phân loại, loss đo chất lượng xác suất đầu ra, accuracy đếm số nhãn đúng chia tổng số mẫu có nhãn. Với tối ưu, độ dài gradient là một tiêu chí dừng.

## Kiểm tra trước khi train

**Vì sao Manhattan dùng trung vị?** Xét một cột số đã sắp xếp. Dịch tâm sang phải một đoạn nhỏ làm tổng khoảng cách tăng theo số điểm bên trái và giảm theo số điểm bên phải. Khi còn nhiều điểm ở bên phải, dịch phải sẽ có lợi. Tại trung vị, hai phía đã cân bằng. Với số phần tử chẵn, mọi giá trị giữa hai phần tử giữa đều tối ưu. Vì tổng L1 tách được theo tọa độ, áp dụng lập luận này cho từng cột.

In vài dòng, xác định header, số chiều, giá trị thiếu, cột ID/tên, cột nhãn và kiểu nhãn. Mã chỉ đọc bảng số sau khi bạn chọn đặc trưng. Khi có cột thể loại mang thông tin, hãy mã hóa nó, ví dụ one-hot, và dùng cùng bảng mã khi dự đoán. Quyết định bỏ hoặc điền ô trống trước khi học. Thống kê điền khuyết và chuẩn hóa lấy từ tập train. Tọa độ kinh/vĩ độ trong ví dụ được xử lý như hai cột số theo đề. Khoảng cách trên mặt cầu là một mô hình khác.

Nếu có một file duy nhất, dùng `data_tools.split` để tách trước khi chuẩn hóa. Với dữ liệu nhỏ hoặc mất cân bằng, kiểm tra mỗi lớp còn có mẫu trong train. Nếu các mẫu là chuỗi thời gian, giữ thứ tự thời gian và chia theo mốc thay vì xáo trộn.
