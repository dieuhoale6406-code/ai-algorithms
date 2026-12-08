# Học theo ba tệp mã nguồn

## Thứ tự ưu tiên theo cẩm nang ôn thi

Dành khoảng **45% thời gian cho mạng nơ-ron và đạo hàm, 30% cho phân cụm, 25% cho tìm kiếm**. Đây là cách phân bổ thời gian trong mục “Lộ trình ôn thi” của `OnThiCuoiKy_TTNT.html`. Các tỉ lệ dự đoán ra đề trong cẩm nang là ước đoán của tài liệu.

### Ưu tiên 1 — Mạng nơ-ron và đạo hàm

| Thứ tự | Cần học và luyện trên giấy | Nằm ở đâu |
|---|---|---|
| 1 | Sigmoid, đạo hàm a*(1-a), softmax. Tự tính một neuron với x=2, y=1, w=b=0. | `sigmoid`, `sigmoid_deriv`, `softmax`, `neuron_step` trong [neural_network.py](neural_network.py) |
| 2 | Phân biệt loss. Với E=(o-y)², delta=2*(o-y)*o*(1-o). Nếu có hệ số 1/2 thì bỏ số 2. Với sigmoid+BCE hoặc softmax+CE, delta=p-y. | `neuron_step`, `binary_loss`, `cross_entropy` trong [neural_network.py](neural_network.py) |
| 3 | Thuộc lớp mạng theo thứ tự khởi tạo → forward → backward → fit → predict. Tính tay một vòng mạng 2→2→1, rồi luyện viết mạng có hai lớp ẩn. | `NeuralNetwork` ở đầu [neural_network.py](neural_network.py) |
| 4 | Ba phép nhân A@W, A.T@delta, delta@W.T. Tính delta bằng W cũ trước khi cập nhật. Chia số mẫu đúng một lần khi tính gradient trung bình. | `NeuralNetwork.forward`, `NeuralNetwork.backward` |
| 5 | Ôn quy tắc dây chuyền, đạo hàm hàm mũ và vòng x -= rate*df(x). Sau đó biết dùng sai phân để tự kiểm tra đạo hàm. | `minimize_1d`, `minimize`, `derivative`, `gradient` trong [neural_network.py](neural_network.py) |
| 6 | Nhìn dữ liệu để chọn số đầu vào và số lớp. Tính chuẩn hóa trên train rồi dùng lại cho test. | `inspect`, `read_xy` trong [examples/data_tools.py](examples/data_tools.py), `fit_scaler`, `transform` trong [neural_network.py](neural_network.py) |

Cẩm nang còn yêu cầu ReLU. Công thức cần thuộc là `np.maximum(0, z)`, đạo hàm lấy 1 khi z>0 và 0 khi z<=0. Mạng hiện tại dùng sigmoid ở lớp ẩn. Khi đề yêu cầu ReLU, sửa hàm kích hoạt trong forward và đạo hàm trong backward.

Mạng hiện tại dùng softmax đầu ra và `fit` nhận nhãn gốc để đổi sang one-hot. Nếu đề bắt một đầu ra sigmoid cho phân loại nhị phân, cần đổi cả đầu ra, nhãn đích về cột 0/1 và cách dự đoán sang ngưỡng 0.5. Phần neuron đơn `train_binary` đã dùng sigmoid với nhãn 0/1.

**Mốc đạt.** Gấp tài liệu, viết lại lớp mạng và tính đúng một bước cập nhật cho neuron trên bảng. Với x=2, y=1, w=b=0, rate=0.1 và E=(o-y)², phải ra w=0.05, b=0.025.

### Ưu tiên 2 — K-Means, K-Medians và Elbow

| Thứ tự | Cần học và luyện trên giấy | Nằm ở đâu |
|---|---|---|
| 1 | Vòng gán cụm → cập nhật tâm → kiểm tra dừng. Biết xử lý cụm rỗng và dùng tâm ban đầu đề cho. | `kmeans` trong [kmeans.py](kmeans.py) |
| 2 | Euclid bình phương đi với trung bình, Manhattan đi với trung vị. Giải thích vì sao mean tối ưu tổng bình phương còn median tối ưu tổng trị tuyệt đối. | `squared_distance`, `manhattan`, `kmedians` trong [kmeans.py](kmeans.py), phần giải thích trong [NHAN_DANG_BAI.md](NHAN_DANG_BAI.md) |
| 3 | Tính WCSS/SSE và bảng chi phí theo k. Giải thích chọn vùng khuỷu tay khi chi phí bắt đầu giảm chậm. | Dòng `history.append(...)` trong `kmeans` tính tổng chi phí. Hàm `elbow` khảo sát k. |

**Mốc đạt.** Tính tay hai vòng trên 4–6 điểm hai chiều, ghi được nhãn, tâm và chi phí từng vòng. Với các điểm 0, 0, 9, kiểm tra tâm mean=3, SSE=54 và tâm median=0, tổng L1=9.

### Ưu tiên 3 — BFS, A* và chạy tay Greedy

| Thứ tự | Cần học và luyện trên giấy | Nằm ở đâu |
|---|---|---|
| 1 | BFS và truy vết parent. Phân biệt thứ tự duyệt, đường đi, số bước và số ô. | `bfs`, `path_to` trong [search.py](search.py) |
| 2 | Một khung ưu tiên chung. UCS dùng g, Greedy dùng h, A* dùng g+h. Chỉ sửa chi phí và cha khi có đường rẻ hơn. | `best_first`, `ucs`, `greedy`, `astar` trong [search.py](search.py) |
| 3 | Sinh bốn hướng, kiểm tra biên và quy ước tường/đường. Viết Manhattan đến một đích hoặc cận dưới số bước ra rìa. | `around`, `solve_maze`, `castle` trong [examples/search/maze.py](examples/search/maze.py) |
| 4 | Chạy tay BFS, Greedy, A* trên cùng lưới, làm đúng thứ tự hướng và phá hòa đề cho. Giải thích h<=h* vì bỏ tường chỉ có thể giảm số bước cần đi. | `best_first` dùng ticket để phá hòa theo thứ tự đưa vào hàng đợi. |

**Mốc đạt.** Tự viết BFS và best_first, truy vết được đường. Một đường có 5 ô thì có 4 bước. Với A*, heuristic phải là cận dưới và bằng 0 ở đích, chi phí cạnh không âm.

### Học sau khi đã làm được ba phần trên

Đây là thứ tự ôn bổ sung mình đề xuất từ trọng tâm của cẩm nang. Học DFS và hiểu UCS là trường hợp A* có h bằng 0 trước. Sau đó mới luyện One-vs-Rest, Perceptron/ADALINE, DLS/IDDFS, leo đồi, Minimax/Alpha–Beta và purity. Các bài gáo nước, bảng trượt, xoay ma trận dùng để luyện thay cách biểu diễn trạng thái và heuristic của cùng khung tìm kiếm.

Cuối cùng làm ít nhất **hai đề tự luyện trong HTML, mỗi đề 70 phút trên giấy**. Ghi riêng lỗi về đạo hàm, chiều ma trận, tường 0/1, cụm rỗng và truy vết để ôn lại.

---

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

Các bài mẫu nằm trong [examples/search/](examples/search/). Mê cung và lâu đài ở `maze.py`, gáo nước ở `water_jugs.py`, bảng trượt ở `sliding_puzzle.py`, xoay ma trận ở `matrix_rotation.py`, trò chơi ở `game_tree.py`. Các hàm sinh hàng xóm đều trả danh sách.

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

Ở MLP, W có dạng (số vào, số ra). Nhớ ba tích ma trận `A @ W`, `A.T @ delta`, `delta @ W.T`. Mỗi mẫu là một hàng, nhãn Y là one-hot. [Mở source thuật toán](neural_network.py). Bài đọc dữ liệu và phân loại ở [examples/neural_network/train_test.py](examples/neural_network/train_test.py).
