# Học thuộc từ mã nguồn

Mỗi dòng dưới đây trỏ đến tệp Python đang dùng để chạy bài. Tìm tên hàm trong cột giữa. Đoạn mô tả đầu hàm giải thích đầu vào và đầu ra, phần cần luyện viết là thân hàm bên dưới. Với một đề cụ thể, chọn đúng biến thể đề yêu cầu.

## 1. Tìm kiếm

| Thuật toán | Hàm trong mã nguồn | Bước quyết định |
|---|---|---|
| BFS | [`bfs`, `path_to`](search/algorithms/bfs_dfs.py) | Lấy đầu hàng đợi, ghi cha khi thêm đỉnh. Gặp đích thì lần theo cha rồi đảo đường. |
| DFS | [`dfs`](search/algorithms/bfs_dfs.py) | Lấy cuối ngăn xếp, đánh dấu lúc lấy ra. Đẩy hàng xóm theo thứ tự ngược để xét con đầu trước. |
| DFS giới hạn (DLS) | [`depth_limited` → `dfs`](search/algorithms/bfs_dfs.py) | Dùng cùng ngăn xếp với DFS. Tới `depth == limit` thì dừng sinh con. Chỉ chặn đỉnh đã có trên nhánh đang xét. |
| Tìm sâu dần (IDDFS) | [`iterative_deepening`](search/algorithms/bfs_dfs.py) | Chạy DLS từ giới hạn 0 trở lên. Trả nghiệm ở lần thành công đầu tiên. |
| UCS | [`ucs` → `best_first`](search/algorithms/cost_search.py) | Ưu tiên `g`, tổng chi phí đã đi. |
| Greedy Best-First | [`greedy` → `best_first`](search/algorithms/cost_search.py) | Ưu tiên `h(u)`, ước lượng còn lại. |
| A* | [`astar` → `best_first`](search/algorithms/cost_search.py) | Ưu tiên `g+h(u)`. Cả ba dùng cùng vòng lặp cập nhật cha và chi phí khi tìm thấy đường rẻ hơn. |
| Leo đồi | [`hill_climb`](search/algorithms/hill_climbing.py) | Lấy hàng xóm điểm cao nhất, chỉ đi tiếp khi điểm tăng. |
| Minimax | [`minimax(..., prune=False)`](search/algorithms/minimax.py) | Chấm lá, luân phiên MAX lấy lớn nhất và MIN lấy nhỏ nhất. Giữ nước đi đạt điểm đó. |
| Alpha–Beta | [`minimax(..., prune=True)`](search/algorithms/minimax.py) | Ở MAX nâng alpha, ở MIN hạ beta. Dừng xét các con còn lại khi `alpha >= beta`. |

`path` là đường tới đích, `order` là thứ tự các lượt duyệt. Khi có đường, `len(path)-1` là **số cạnh**. Với cạnh có trọng số, **chi phí** là tổng trọng số dọc đường. BFS và IDDFS tối ưu số cạnh. UCS tối ưu chi phí với cạnh không âm. A* còn cần heuristic là cận dưới và bằng 0 ở đích.

**Khi đề đổi trạng thái.** Mê cung dùng tọa độ, đi qua mọi đích dùng cặp (vị trí, tập đích còn lại), gáo nước dùng (lượng nước từng gáo, lượng trong bể). Bảng trượt dùng khoảng cách Manhattan của từng quân. Bảng xoay ưu tiên số cặp ghép trước, số lần xoay sau. [Mê cung và lâu đài](search/examples/maze.py) · [Gáo nước](search/examples/water_jugs.py) · [Bảng trượt](search/examples/sliding_puzzle.py) · [Bảng xoay](search/examples/matrix_rotation.py) · [Cờ ca-rô 3×3](search/examples/game_tree.py)

## 2. K-Means và đánh giá cụm

| Thuật toán | Hàm trong mã nguồn | Bước quyết định |
|---|---|---|
| K-Means | [`kmeans`](kmeans/algorithms/kmeans.py) | Mỗi hàng của `costs` ứng với một tâm, mỗi cột ứng với một điểm. `np.argmin(costs, axis=0)` chọn tâm cho từng điểm. Tâm mới là `np.mean(group, axis=0)`. |
| K-Medians | [`kmedians`, `manhattan`](kmeans/algorithms/kmedians.py) | Dùng tổng trị tuyệt đối và `np.median(group, axis=0)` trong cùng vòng lặp. |
| Elbow | [`elbow`](kmeans/algorithms/evaluate.py) | Mỗi k chạy nhiều lần, lấy chi phí cuối thấp nhất. Tìm vùng chi phí bắt đầu giảm chậm. |
| Purity | [`purity`](kmeans/algorithms/evaluate.py) | Cộng số phần tử thuộc lớp đông nhất của mỗi cụm, chia tổng số mẫu. Cần có nhãn thật. |
| Liệt kê cách chia hai cụm | [`enumerate_splits`](kmeans/examples/points.py) | Giữ điểm đầu ở nhóm 1, chọn các điểm đi cùng rồi cộng SSE của hai nhóm. Dùng với tập nhỏ. |

**Tự dò một vòng.** Với ba điểm 0, 0, 9 và một cụm, K-Means cho tâm 3 và SSE 54. K-Medians cho tâm 0 và tổng L1 bằng 9.

## 3. Mạng nơ-ron và đạo hàm

| Thuật toán | Hàm trong mã nguồn | Bước quyết định |
|---|---|---|
| Perceptron và ADALINE | [`train`](neural_network/algorithms/perceptron.py) | Tính `z = row @ w + b`. Perceptron lấy lỗi từ nhãn sau xét dấu, ADALINE lấy lỗi từ z. Cùng cập nhật `w += rate * error * row`. |
| Neuron sigmoid, loss bình phương | [`neuron_step`](neural_network/algorithms/logistic.py) | `o = sigmoid(z)`, `delta = 2*(o-y)*o*(1-o)`. Gradient theo w là `delta*x`, theo b là `delta`. |
| Logistic, binary cross-entropy | [`neuron_step`, `train_binary`, `binary_loss`](neural_network/algorithms/logistic.py) | Với BCE, `delta = o-y`. Duyệt từng mẫu và trừ tốc độ học nhân gradient. |
| One-vs-Rest | [`one_vs_rest`, `predict_ovr`](neural_network/algorithms/logistic.py) | Mỗi lớp huấn luyện một neuron nhận biết lớp đó. Chọn lớp có logit cao nhất. |
| Khởi tạo Xavier | [`initialize`](neural_network/algorithms/mlp.py) | Trọng số đều trong khoảng đối xứng với biên `sqrt(6/(n_in+n_out))`. Bias bằng 0. |
| Lan truyền xuôi MLP | [`forward`](neural_network/algorithms/mlp.py), [`softmax`](neural_network/algorithms/logistic.py) | Mỗi lớp tính `A @ W.T + b`. Lớp ẩn dùng tanh, lớp cuối dùng softmax theo từng hàng. |
| Backprop, cross-entropy | [`backward`, `cross_entropy`](neural_network/algorithms/mlp.py) | Delta cuối bằng `(p-one_hot)/số_mẫu`. Ở mỗi lớp, `dW = delta.T @ prev`, `db = delta.sum(axis=0)`. Truyền ngược qua W cũ và nhân đạo hàm tanh. |
| SGD, mini-batch, toàn batch và momentum | [`fit`, `predict`](neural_network/algorithms/mlp.py) | Bước chuẩn là `W -= rate*dW` và `b -= rate*db`. Nếu đề cho momentum, cộng thêm `momentum * gradient_cũ` vào gradient trước bước cập nhật. Dự đoán lấy lớp có xác suất lớn nhất. |
| Sai phân trung tâm và gradient | [`derivative`, `gradient`](neural_network/calculus/derivatives.py) | Lấy `(f(x+h)-f(x-h))/(2*h)`. Nhiều biến thì dịch từng tọa độ, giữ nguyên các tọa độ còn lại. |
| Gradient Descent một hoặc nhiều biến | [`minimize_1d`, `minimize`](neural_network/calculus/gradient_descent.py) | `point -= rate * slope`. Dừng khi chuẩn gradient đủ nhỏ hoặc hết số bước. |
| Đạo hàm ký hiệu | [`differentiate`](neural_network/calculus/symbolic.py) | Khi ôn trên máy, `sp.diff(expr, x)` cho công thức theo x. Khi viết giấy, dùng quy tắc dây chuyền. |

**Tự dò dấu như bài trên bảng.** Với `x=2, y=1, w=b=0, rate=0.1` và loss bình phương, phải ra `o=0.5`, `delta=-0.25`, `w_mới=0.05`, `b_mới=0.025`. [Một bước trên bảng](neural_network/calculus/examples/board.py) · [Một bước với nhiều lớp](neural_network/examples/one_step.py)

Khi đề phân loại cho file train/test, chuẩn hóa bằng trung bình và độ lệch chuẩn **tính trên train**. Áp dụng cùng hai giá trị theo từng cột cho test. Nếu có nhãn thật thì accuracy là số dự đoán đúng chia số mẫu. [Chuẩn hóa và chia tập](data_tools.py) · [Huấn luyện, dự đoán và tính accuracy](neural_network/examples/train_test.py)
