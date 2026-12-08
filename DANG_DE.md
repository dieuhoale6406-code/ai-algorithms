# Từ dạng đề đến mã nguồn

| Dạng đã gặp | Mã nên đọc | Kết quả tự kiểm tra |
|---|---|---|
| Đề cũ mô tả tập đỉnh V, cạnh E; BFS/DFS từ S đến đích | [Đồ thị](examples/search/graph.py) | In riêng đường đi và thứ tự duyệt |
| Đề cũ tìm một trong nhiều đích có h=0 | [A*](search.py) | Dùng `goal=lambda s: s in goals`. Chỉ dùng `h(s)==0` nếu đề quy định đó là đích |
| Đề cũ múc nước vào bể | [Gáo nước](examples/search/water_jugs.py) | Tổng trong bể đúng mục tiêu, in trạng thái qua từng thao tác |
| 2025 tìm lối thoát ở biên | [Lâu đài](examples/search/maze.py) | Đích phải là ô biên đi được; khai báo tọa độ 0-based hoặc 1-based |
| 2025 mê cung có vách giữa các ô | [Greedy và A*](examples/search/maze.py) | Truyền cạnh bị chặn, ví dụ `walls=[((0,0),(0,1))]`. Vách chặn cả hai chiều |
| 2026 xoay ma trận | [Ma trận xoay](examples/search/matrix_rotation.py) | So sánh điểm trước, số lần xoay sau. In góc trái, kích thước, chiều xoay |
| Đề cũ phân nhóm điểm Oxy, Countries hoặc hoa | [Điểm nhỏ](examples/kmeans/points.py), [CSV](examples/kmeans/countries.py) | Truyền k tâm đầu đề cho bằng tham số `centers`, đọc nhãn, tâm cuối và lịch sử chi phí |
| 2026 chọn đại diện cho loss L1 | [K-Medians](kmeans.py) | Với 0, 0, 9, trung vị là 0, tổng L1 là 9. Trung bình 3 cho tổng L1 là 12 |
| Đề phân loại hoa hai hoặc nhiều lớp | [Train và dự đoán](examples/neural_network/train_test.py) | Dùng MLP. Mỗi dòng test có một nhãn dự đoán |
| 2026 mạng từ Training.txt, Testing.txt | [Train và dự đoán](examples/neural_network/train_test.py) | Tạo NeuralNetwork([d, 8, C]) với d đặc trưng và C lớp. Bản học thuộc dùng sigmoid ở lớp ẩn và softmax ở đầu ra. Tính accuracy cho tập có nhãn |
| Đề cũ khai triển đạo hàm, tìm cực tiểu | [Hàm mũ](examples/neural_network/gradient_descent.py), [công thức đạo hàm và GD](examples/neural_network/gradient_descent.py) | So đạo hàm tại một điểm và so nghiệm GD với nghiệm biết trước |

Đề mới có thể thay mục tiêu hoặc luật sinh trạng thái dù hình vẽ giống hệt đề cũ. Với bài đi qua tất cả các góc, trạng thái là cặp (vị trí, tập góc chưa thăm). Với bài ra một cửa bất kỳ, chỉ cần vị trí hiện tại. Liên hệ này quan trọng hơn việc nhớ kích thước lưới cụ thể.
