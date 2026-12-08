# Thứ tự ôn và bài luyện theo cẩm nang

Căn cứ mục “Lộ trình ôn thi” và checklist trong `OnThiCuoiKy_TTNT.html`, dành **45% thời gian cho mạng nơ-ron và đạo hàm, 30% cho K-Means, 25% cho tìm kiếm**. Thứ tự bài cụ thể bên dưới là cách mình sắp xếp để đi từ tính một bước đến tự giải cả bài.

Làm từ bước 1 đến bước 9 trước. Mỗi bước cần đọc hàm, tính một ví dụ trên giấy, tự viết lại rồi chạy bài mẫu để đối chiếu. Chạy các lệnh từ thư mục gốc `ai-algorithms/`.

## Ưu tiên 1 — Mạng nơ-ron và đạo hàm, 45% thời gian

Mã thuật toán ở [neural_network.py](neural_network.py). Bài áp dụng ở [examples/neural_network/](examples/neural_network/).

| Bước | Hàm cần học trong neural_network.py | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **1** | `linear`, `sigmoid`, `sigmoid_deriv`, `neuron_step` | [board.py](examples/neural_network/board.py) | Tính output, loss, delta, gradient theo w/b và một bước cập nhật giống ảnh bảng. |
| **2** | `softmax`, `cross_entropy`, `NeuralNetwork.__init__`, `NeuralNetwork.forward`, `NeuralNetwork.backward` | [one_step.py](examples/neural_network/one_step.py) | Tính một vòng của mạng nhiều lớp. Ghi kích thước W, A, delta và dW. Tính delta bằng W cũ trước khi sửa W. |
| **3** | `NeuralNetwork.fit`, `NeuralNetwork.predict`, `train_binary` | [xor.py](examples/neural_network/xor.py) | Viết lại cả lớp mạng. Giải thích neuron đơn học AND, còn XOR cần lớp ẩn. Trong bài mẫu này có cả Perceptron/ADALINE để đọc thêm sau. |
| **4** | `minimize_1d`, `minimize`, `derivative`, `gradient` | [gradient_descent.py](examples/neural_network/gradient_descent.py) | Tự khai triển đạo hàm hàm mũ rồi viết bước x -= rate*df(x). Sai phân dùng để kiểm tra đạo hàm đã tính. |
| **5** | `fit_scaler`, `transform`, ôn lại `NeuralNetwork.fit`, `NeuralNetwork.predict` | [train_test.py](examples/neural_network/train_test.py) | Nhìn dữ liệu để xác định d đặc trưng và C lớp. Tạo mạng [d,8,C] hoặc [d,8,6,C]. Tính chuẩn hóa trên train, dùng lại cho test và tính accuracy nếu có nhãn. |

Chạy lần lượt các bài 1–5.

```shell
python -m examples.neural_network.board
python -m examples.neural_network.one_step
python -m examples.neural_network.xor
python -m examples.neural_network.gradient_descent
python -m examples.neural_network.train_test
```

Sau bài mặc định, thử dữ liệu TXT của đề thi bằng lệnh sau. Đường dẫn tính từ thư mục repo.

```shell
python -m examples.neural_network.train_test "../Final exam/2026/Đề 1/NeuralNetworkProject/Training.txt" "../Final exam/2026/Đề 1/NeuralNetworkProject/Testing.txt"
```

### Công thức phải thuộc

- Sigmoid là `o = 1/(1+exp(-z))`, đạo hàm `o*(1-o)`.
- Nếu E=(o-y)² thì delta=2*(o-y)*o*(1-o). Nếu E=½(o-y)² thì bỏ số 2.
- Sigmoid+BCE và softmax+CE cho delta cuối bằng p-y. Khi lấy trung bình, chia số mẫu đúng một lần trong dW và db.
- Với W dạng (số vào, số ra), ba phép nhân cần nhớ là `A @ W`, `A.T @ delta` và `delta @ W.T`.
- Cập nhật `W -= lr*dW`, `b -= lr*db`.
- ReLU là `np.maximum(0,z)`, đạo hàm bằng 1 khi z>0 và bằng 0 khi z<=0. Cẩm nang yêu cầu ôn thêm biến thể này. Mạng hiện tại dùng sigmoid ở lớp ẩn.

Mạng trong source dùng softmax đầu ra. `fit(X,y)` nhận nhãn gốc và tự tạo one-hot. `backward(Y)` nhận Y đã one-hot. Nếu đề bắt một đầu ra sigmoid, cần đổi cả đầu ra, nhãn thành một cột 0/1 và dự đoán bằng ngưỡng 0.5. Neuron đơn `train_binary` hiện có sigmoid cho nhãn 0/1, dùng `binary_loss` để đọc công thức BCE.

Trong bài 5, các hàm `read` và `run` thuộc file ví dụ. Các hàm `inspect`, `read_csv`, `select`, `read_xy` nằm ở [examples/data_tools.py](examples/data_tools.py). Đọc để biết cách chọn dữ liệu khi đề đổi file.

**Mốc tự kiểm tra.** Gấp tài liệu, viết lại lớp mạng có hai lớp ẩn. Tự giải một vòng mạng nhỏ. Với x=2, y=1, w=b=0, lr=0.1 và E=(o-y)², phải ra o=0.5, delta=-0.25, w_mới=0.05, b_mới=0.025.

## Ưu tiên 2 — K-Means, K-Medians và Elbow, 30% thời gian

Mã thuật toán ở [kmeans.py](kmeans.py). Bài áp dụng ở [examples/kmeans/](examples/kmeans/).

| Bước | Hàm cần học trong kmeans.py | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **6** | `squared_distance`, `kmeans`, `manhattan`, `kmedians` | [points.py](examples/kmeans/points.py) | Tính tay ít nhất hai vòng trên các điểm đề cho. Ghi nhãn, tâm, chi phí. Giải thích bình phương Euclid dùng mean, Manhattan dùng median. |
| **7** | `elbow`, dòng tính `history` trong `kmeans`, ôn lại bước khởi tạo `initial_centers` | [countries.py](examples/kmeans/countries.py) | Chọn cột số, chạy nhiều k, đọc tổng chi phí và giải thích điểm khuỷu tay. Đổi Euclid sang Manhattan và so kết quả. |

```shell
python -m examples.kmeans.points
python -m examples.kmeans.countries --k 2
python -m examples.kmeans.countries --k 2 --metric manhattan
```

### Ý phải thuộc

- Gán điểm vào tâm gần nhất → lấy trung bình/trung vị trong cụm → gán lại → dừng khi nhãn ổn định.
- Nếu có tâm đề cho thì truyền `initial`. Cụm rỗng giữ tâm cũ. Khi hòa khoảng cách, source chọn tâm có chỉ số nhỏ nhất.
- Trong source, mỗi hàng của `costs` là một tâm, mỗi cột là một điểm. Vì vậy `np.argmin(costs, axis=0)` chọn tâm của từng điểm.
- WCSS/SSE của K-Means là tổng bình phương khoảng cách đến tâm được gán. Dòng `history.append(...)` lưu tổng đó sau mỗi lần cập nhật.
- Mean tối ưu tổng sai số bình phương. Median tối ưu tổng sai số tuyệt đối. Phần giải thích nằm trong [NHAN_DANG_BAI.md](NHAN_DANG_BAI.md).
- Elbow khảo sát chi phí theo k để chọn vùng mức giảm bắt đầu chậm lại.

Trong `points.py`, phần gọi `purity` và `enumerate_splits` là luyện thêm sau hai bước trên. `partition` là hàm cho phép truyền khoảng cách và cách tính tâm tùy chọn. `numeric_matrix` kiểm tra bảng dữ liệu. Khi đề yêu cầu viết K-Means, luyện vòng lặp `kmeans` trước.

**Mốc tự kiểm tra.** Với ba điểm 0,0,9 và một cụm, K-Means cho tâm 3, SSE=54. K-Medians cho tâm 0, tổng L1=9. Sau đó tự chia bốn điểm hai chiều thành hai cụm, dùng tâm ban đầu đã chọn và tính hai vòng.

## Ưu tiên 3 — BFS, A*, Greedy và mê cung, 25% thời gian

Mã thuật toán ở [search.py](search.py). Bài áp dụng ở [examples/search/](examples/search/).

| Bước | Hàm cần học trong search.py | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **8** | `path_to`, `bfs`, `best_first`, `ucs`, `greedy`, `astar` | [graph.py](examples/search/graph.py) | Chạy tay thứ tự lấy đỉnh ra, truy vết đường và cộng chi phí. Trong bài này học BFS/UCS/Greedy/A* trước, DFS/DLS/IDDFS đọc thêm sau. |
| **9** | Ôn `bfs`, `path_to`, `best_first`, `astar`, `greedy` | [maze.py](examples/search/maze.py) | Tự viết sinh bốn hướng, kiểm tra biên, tường và heuristic. Tìm một đích, cửa ra bất kỳ ở rìa và chạy tay Greedy so với A*. |

```shell
python -m examples.search.graph
python -m examples.search.maze
```

Ở bước 9, đọc các hàm trong file ví dụ theo thứ tự **around → solve_maze → castle**. Sau đó mới đọc `visit_all`, bài đi qua mọi mục tiêu dùng A*. Chạy module mặc định sẽ so BFS, DFS, Greedy và A* trên cùng mê cung, rồi in bài đi qua mọi mục tiêu. Để luyện lâu đài CSV, gọi riêng hàm `castle` từ thư mục repo.

```python
from examples.search.maze import castle
path = castle("data/castle.csv", "castle_out.csv", base=1)
print(path)
```

Chọn thuật toán bằng `solve_maze(..., algorithm=bfs)`, `algorithm=dfs`, `algorithm=greedy` hoặc `algorithm=astar`. Hàm trả `(path, cost, order)` để bạn ghi riêng đường đi, số bước và thứ tự duyệt. BFS và A* cho ít bước nhất trên lưới này, DFS có thể đi vòng xa hơn.

### Ý phải thuộc

- BFS tìm đường ít cạnh nhất. UCS ưu tiên g, Greedy ưu tiên h, A* ưu tiên g+h.
- `path` là đường tới đích. `order` là các lượt duyệt. Đường có 5 ô gồm 4 bước.
- Với cạnh có trọng số, chi phí bằng tổng trọng số trên đường, có thể khác số bước.
- A* cần cạnh không âm, h là cận dưới và h=0 ở đích để bảo đảm tối ưu.
- Trên lưới bốn hướng, Manhattan đến một đích là |r-rg|+|c-cg|. Cận dưới đến rìa bảng R×C là min(r,R-1-r,c,C-1-c). Tường chỉ có thể làm đường thực dài thêm.
- Đọc quy ước 0/1 trước khi viết điều kiện đi được. Ví dụ repo dùng 1=đường, 0=tường.
- Đọc thứ tự xét hướng và cách phá hòa trong đề. `best_first` dùng ticket để giữ thứ tự đưa vào hàng đợi khi bằng độ ưu tiên.

**Mốc tự kiểm tra.** Gấp tài liệu, viết BFS có truy vết và vòng `best_first`. Trên một lưới nhỏ, ghi được bảng thứ tự duyệt Greedy và A*, giải thích được h<=h*.

## Bài làm tiếp sau bước 1–9

Đây là thứ tự bổ sung mình đề xuất để luyện đổi trạng thái và các thuật toán còn lại.

| Bước | Bài và lệnh chạy | Hàm thuật toán cần ôn | Mục tiêu |
|---|---|---|---|
| **10** | [matrix_rotation.py](examples/search/matrix_rotation.py), `python -m examples.search.matrix_rotation` | `astar`, `bfs`, `best_first` | Đọc score, rotations, solve_rotation. Chọn trạng thái, heuristic và phân biệt tối đa điểm với tối thiểu số bước. Cẩm nang có dạng xoay ma trận của đề 2026. |
| **11** | [water_jugs.py](examples/search/water_jugs.py), `python -m examples.search.water_jugs` | `astar` | Biểu diễn lượng nước trong gáo và bể, liệt kê thao tác, giải thích cận dưới số bước. |
| **12** | [sliding_puzzle.py](examples/search/sliding_puzzle.py), `python -m examples.search.sliding_puzzle` | `astar` | Đổi trạng thái sang bảng trượt, tính Manhattan từng quân và tìm ít lần trượt nhất. |
| **13** | [game_tree.py](examples/search/game_tree.py), `python -m examples.search.game_tree` | `minimax` với prune=False rồi True | Luân phiên MAX/MIN, ghi alpha/beta và chỉ ra các nhánh cắt. |

Các phần bổ sung trong ba tệp thuật toán có thể ôn như sau.

| Phần | Vị trí và bài liên quan |
|---|---|
| DFS, DLS, IDDFS | `dfs`, `depth_limited`, `iterative_deepening` trong [search.py](search.py). Quay lại `examples/search/graph.py` và đọc ba kết quả này. |
| Leo đồi | `hill_climb` trong [search.py](search.py). Tự thử từ x=1, hàng xóm x-1/x+1, điểm -(x-3)²; đường phải là [1,2,3]. |
| Perceptron/ADALINE | `perceptron` trong [neural_network.py](neural_network.py). Quay lại `examples/neural_network/xor.py`, xem phần học AND. |
| One-vs-Rest | `one_vs_rest`, `predict_ovr` trong [neural_network.py](neural_network.py). Chạy `python -m examples.neural_network.train_test --model ovr`. |
| Purity và liệt kê hai cụm | `purity`, `enumerate_splits` trong [kmeans.py](kmeans.py). Quay lại phần kết quả bổ sung của `examples/kmeans/points.py`. |
| Chia train/test | `split` trong [neural_network.py](neural_network.py), dùng khi đề cho một tập chung cần chia. |
| Đạo hàm ký hiệu | `differentiate` trong [neural_network.py](neural_network.py). Công cụ SymPy để đối chiếu công thức khi ôn trên máy. |

## Tự luyện trước khi thi

Sau bước 1–9, làm ít nhất **hai đề tự luyện trong HTML, mỗi đề 70 phút trên giấy**. Trong mỗi bài ghi ý tưởng, công thức, code và đầu ra theo yêu cầu đề. Chạy lại ví dụ tương ứng để dò lỗi. Ghi riêng các lỗi về hệ số đạo hàm, chiều ma trận, tường 0/1, cụm rỗng và truy vết.

Danh sách này ưu tiên theo nội dung cẩm nang. Các con số xác suất ra đề trong HTML là ước đoán của tài liệu.
