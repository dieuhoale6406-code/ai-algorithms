# Từ dạng đề đến mã nguồn

| Dạng đã gặp | Mã nên đọc | Kết quả tự kiểm tra |
|---|---|---|
| Đề cũ mô tả tập đỉnh V, cạnh E; BFS/DFS từ S đến đích | [Đồ thị](search/examples/graph.py) | In riêng đường đi và thứ tự duyệt |
| Đề cũ tìm một trong nhiều đích có h=0 | [A*](search/algorithms/cost_search.py) | Dùng `goal=lambda s: s in goals`. Chỉ dùng `h(s)==0` nếu đề quy định đó là đích |
| Đề cũ múc nước vào bể | [Gáo nước](search/examples/water_jugs.py) | Tổng trong bể đúng mục tiêu, in trạng thái qua từng thao tác |
| 2025 tìm lối thoát ở biên | [Lâu đài](search/examples/maze.py) | Đích phải là ô biên đi được; khai báo tọa độ 0-based hoặc 1-based |
| 2025 mê cung có vách giữa các ô | [Greedy và A*](search/examples/maze.py) | Truyền cạnh bị chặn, ví dụ `walls=[((0,0),(0,1))]`. Vách chặn cả hai chiều |
| 2026 xoay ma trận | [Ma trận xoay](search/examples/matrix_rotation.py) | So sánh điểm trước, số lần xoay sau. In góc trái, kích thước, chiều xoay |
| Đề cũ phân nhóm điểm Oxy, Countries hoặc hoa | [Điểm nhỏ](kmeans/examples/points.py), [CSV](kmeans/examples/countries.py) | Nếu có tâm đầu đề cho, truyền `initial`; nếu có nhãn thật, ghi rõ chỉ số đánh giá |
| 2026 chọn đại diện cho loss L1 | [K-Medians](kmeans/algorithms/kmedians.py) | Với 0, 0, 9, trung vị là 0, tổng L1 là 9. Trung bình 3 cho tổng L1 là 12 |
| Đề phân loại hoa hai hoặc nhiều lớp | [Train và dự đoán](neural_network/examples/train_test.py) | Chọn MLP hoặc OVR. Mỗi dòng test có một nhãn dự đoán |
| 2026 mạng từ Training.txt, Testing.txt | [Train và dự đoán](neural_network/examples/train_test.py) | Lớp vào có d neuron theo số đặc trưng, mặc định lớp ẩn 8 tanh, đầu ra C softmax. In accuracy của từng tập có nhãn |
| Đề cũ khai triển đạo hàm, tìm cực tiểu | [Hàm mũ](neural_network/calculus/examples/exam.py), [hướng dẫn đạo hàm](neural_network/calculus/README.md) | So đạo hàm tại một điểm và so nghiệm GD với nghiệm biết trước |

Đề mới có thể thay mục tiêu hoặc luật sinh trạng thái dù hình vẽ giống hệt đề cũ. Với bài đi qua tất cả các góc, trạng thái là cặp (vị trí, tập góc chưa thăm). Với bài ra một cửa bất kỳ, chỉ cần vị trí hiện tại. Liên hệ này quan trọng hơn việc nhớ kích thước lưới cụ thể.
