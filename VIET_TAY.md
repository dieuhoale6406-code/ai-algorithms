# Học theo ba tệp mã nguồn

## 1. Tìm kiếm — search.py

| Thuật toán | Hàm cần học | Ý cần nhớ |
|---|---|---|
| BFS | `bfs`, `path_to` | Hàng đợi, ghi cha, truy vết rồi đảo đường |
| DFS | `dfs` | Stack, xét con theo thứ tự ngược khi đẩy |
| DFS giới hạn | `depth_limited`, `dfs(limit=...)` | Dừng sinh con ở độ sâu giới hạn, chỉ chặn chu trình trên nhánh |
| IDDFS | `iterative_deepening` | Gọi lại DFS giới hạn từ 0 trở lên |
| UCS, Greedy, A* | `best_first`, `ucs`, `greedy`, `astar` | Ưu tiên lần lượt g, h, g+h |
| Leo đồi | `hill_climb` | Chọn hàng xóm có điểm tăng cao nhất |
| Minimax, Alpha–Beta | `minimax` | MAX lấy lớn nhất, MIN lấy nhỏ nhất, cắt khi alpha >= beta |

Phần bài mẫu cùng tệp có `solve_maze`, `castle`, `visit_all`, `solve_jugs`, `solve_puzzle`, `solve_rotation`, `game_value` và `game_moves`. Các hàm sinh hàng xóm đều trả danh sách.

`path` là đường tới đích. `order` là thứ tự duyệt. Số cạnh của đường là `len(path)-1`. BFS tìm ít cạnh nhất. UCS cần chi phí không âm. A* còn cần heuristic là cận dưới và bằng 0 tại đích. [Mở source](search.py)

## 2. Phân cụm — kmeans.py

| Nội dung | Hàm cần học | Ý cần nhớ |
|---|---|---|
| K-Means | `kmeans`, `squared_distance` | Khoảng cách bình phương, tâm bằng trung bình |
| K-Medians | `kmedians`, `manhattan` | Khoảng cách L1, tâm bằng trung vị |
| Chọn k | `elbow` | Chạy nhiều k, tìm vùng chi phí giảm chậm |
| Đánh giá theo nhãn | `purity` | Cộng số mẫu lớp đông nhất trong mỗi cụm rồi chia số mẫu |
| Liệt kê hai cụm | `enumerate_splits` | Giữ điểm đầu ở nhóm 1 để bỏ nghiệm đổi tên hai nhóm |

Vòng chính chỉ là gán cụm, cập nhật tâm, gán lại và kiểm tra dừng. Tâm rỗng giữ nguyên. Với các điểm 0, 0, 9, K-Means cho tâm 3 và SSE 54. K-Medians cho tâm 0 và L1 bằng 9. [Mở source](kmeans.py)

## 3. Mạng và đạo hàm — neural_network.py

| Nội dung | Hàm cần học | Ý cần nhớ |
|---|---|---|
| Mạng nhiều lớp | `NeuralNetwork` | __init__ → forward → backward → fit → predict |
| Sigmoid | `sigmoid`, `sigmoid_deriv` | 1/(1+exp(-z)), đạo hàm a*(1-a) |
| Softmax và loss | `softmax`, `cross_entropy` | Mũ, chia tổng, âm log xác suất lớp thật |
| Neuron đơn | `neuron_step`, `train_binary` | Bình phương có delta 2*(o-y)*o*(1-o), BCE có delta o-y |
| Nhiều neuron nhị phân | `one_vs_rest`, `predict_ovr` | Mỗi lớp một neuron, chọn điểm cao nhất |
| Perceptron, ADALINE | `perceptron` | Lỗi từ nhãn đã xét dấu hoặc từ đầu ra tuyến tính |
| Sai phân và GD | `derivative`, `gradient`, `minimize`, `minimize_1d` | (f(x+h)-f(x-h))/(2h), cập nhật x -= rate*gradient |
| Đạo hàm công thức | `differentiate` | Công cụ SymPy để đối chiếu khi ôn trên máy |

Ở MLP, W có dạng (số vào, số ra). Nhớ ba tích ma trận `A @ W`, `A.T @ delta`, `delta @ W.T`. Mỗi mẫu là một hàng, nhãn Y là one-hot. Đọc thêm các hàm chuẩn hóa và đọc dữ liệu cuối tệp khi đề cho dữ liệu mới. [Mở source](neural_network.py)
