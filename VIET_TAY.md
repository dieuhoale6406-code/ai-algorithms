# Thứ tự ôn và bài luyện theo cẩm nang

Căn cứ mục “Lộ trình ôn thi” và checklist trong `OnThiCuoiKy_TTNT.html`, dành **45% thời gian cho mạng nơ-ron và đạo hàm, 30% cho K-Means, 25% cho tìm kiếm**. Thứ tự bài cụ thể bên dưới là cách mình sắp xếp để đi từ tính một bước đến tự giải cả bài. Source đã được thu gọn theo các phần này.

Làm từ bước 1 đến bước 9 trước. Mỗi bước cần đọc hàm, tính một ví dụ trên giấy, tự viết lại rồi chạy bài mẫu để đối chiếu. Chạy các lệnh từ thư mục gốc `ai-algorithms/`.

Ngay cuối `search.py`, `kmeans.py` và `neural_network.py` đều có mục **VÍ DỤ ÁP DỤNG** với dữ liệu nhỏ. Sau khi đọc thuật toán, xem đoạn này trước khi sang bài đầy đủ trong `examples/`. Chạy trực tiếp bằng `python search.py`, `python kmeans.py`, `python neural_network.py`.

## Ưu tiên 1 — Mạng nơ-ron và đạo hàm, 45% thời gian

Mã thuật toán ở [neural_network.py](neural_network.py). Bài áp dụng ở [examples/neural_network/](examples/neural_network/).

| Bước | Hàm cần học / vị trí | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **1** | `sigmoid`, `sigmoid_deriv` trong source; công thức cập nhật viết trực tiếp trong bài mẫu | [board.py](examples/neural_network/board.py) | Tính output, loss, delta, gradient theo w/b và một bước cập nhật giống ảnh bảng. |
| **2** | `softmax`, `cross_entropy`, `NeuralNetwork.__init__`, `NeuralNetwork.forward`, `NeuralNetwork.backward` | [one_step.py](examples/neural_network/one_step.py) | Tính một vòng của mạng nhiều lớp. Ghi kích thước W, A, delta và dW. Tính delta bằng W cũ trước khi sửa W. |
| **3** | `NeuralNetwork.fit`, `NeuralNetwork.predict` | [xor.py](examples/neural_network/xor.py) | Viết lại cả lớp mạng. So mạng không có lớp ẩn trên AND với mạng có lớp ẩn trên XOR. |
| **4** | `gradient_descent` trong neural_network.py; `df`, `derivative`, `gradient` trong file ví dụ | [gradient_descent.py](examples/neural_network/gradient_descent.py) | Tự khai triển đạo hàm hàm mũ rồi viết bước x -= rate*df(x). Sai phân dùng để kiểm tra đạo hàm đã tính. |
| **5** | `NeuralNetwork.fit`, `NeuralNetwork.predict` trong source; `fit_scaler`, `transform` trong examples/data_tools.py | [train_test.py](examples/neural_network/train_test.py) | Nhìn dữ liệu để xác định d đặc trưng và C lớp. Tạo mạng [d,8,C] hoặc [d,8,6,C]. Tính chuẩn hóa trên train, dùng lại cho test và tính accuracy nếu có nhãn. |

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

Mạng trong source dùng softmax đầu ra. Cả `fit(X,Y)` và `backward(Y)` nhận Y one-hot. Ví dụ `Y = np.eye(3)[[0,2,1]]` cho ba mẫu thuộc lớp 0,2,1. `predict(X)` trả chỉ số lớp, đổi lại nhãn chữ trong file ví dụ. Nếu đề bắt một đầu ra sigmoid, đổi softmax thành sigmoid, nhãn thành một cột 0/1 và dự đoán bằng ngưỡng 0.5.

Trong bài 5, các hàm `read` và `run` thuộc file ví dụ. Các hàm `inspect`, `read_csv`, `select`, `read_xy` nằm ở [examples/data_tools.py](examples/data_tools.py). Đọc để biết cách chọn dữ liệu khi đề đổi file.

**Mốc tự kiểm tra.** Gấp tài liệu, viết lại lớp mạng có hai lớp ẩn. Tự giải một vòng mạng nhỏ. Với x=2, y=1, w=b=0, lr=0.1 và E=(o-y)², phải ra o=0.5, delta=-0.25, w_mới=0.05, b_mới=0.025.

## Ưu tiên 2 — Một khung K-Means/K-Medians, 30% thời gian

Mã thuật toán ở [kmeans.py](kmeans.py) chỉ có **dist → kmeans**. Bài áp dụng ở [examples/kmeans/](examples/kmeans/).

| Bước | Cần học trong kmeans.py | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **6** | `dist`, `kmeans(X, k, centers, max_iter=100)` | [points.py](examples/kmeans/points.py) | Tính tay hai vòng, ghi nhãn, tâm và chi phí. Truyền đúng k tâm ban đầu. |
| **7** | Đổi hai dòng sang K-Medians, đọc tổng chi phí trong `history` | [countries.py](examples/kmeans/countries.py) | Chạy K-Means, sau đó sửa đúng hai dòng và chạy lại để so với K-Medians. Hiểu mean tối ưu L2 bình phương, median tối ưu L1. |

```shell
python -m examples.kmeans.points
python -m examples.kmeans.countries --k 2
```

### Hai dòng cần đổi khi đề hỏi K-Medians

| Vị trí | K-Means | K-Medians |
|---|---|---|
| Dòng return trong `dist` | `np.sum((a - b) ** 2, axis=-1)` | `np.sum(np.abs(a - b), axis=-1)` |
| Cập nhật tâm trong `kmeans` | `np.mean(group, axis=0)` | `np.median(group, axis=0)` |

Học nguyên vòng lặp theo ảnh mẫu. Gán nhãn ban đầu → cập nhật tâm → gán lại → ghi chi phí → dừng khi nhãn không đổi. Cụm rỗng giữ tâm cũ, hòa khoảng cách thì lấy tâm đầu tiên.

`X` và `centers` phải là bảng số hữu hạn có cùng số cột, có đúng k tâm và k>=1. Ví dụ nhận dữ liệu hợp lệ theo đề, `max_iter` là số vòng cho phép. `centers` được sao chép trước khi cập nhật.

`history` là SSE khi dùng K-Means, tổng L1 khi đã đổi sang K-Medians. Muốn ôn Elbow theo cẩm nang, chạy cùng dữ liệu với k=1,2,3,... rồi ghi chi phí cuối vào bảng, tìm vùng mức giảm chậm lại. Chọn tâm ban đầu tương ứng với từng k. Bài Countries lấy k dòng đầu làm tâm ban đầu.

```shell
python -m examples.kmeans.countries --k 1
python -m examples.kmeans.countries --k 2
python -m examples.kmeans.countries --k 3
```

**Mốc tự kiểm tra.** Với ba điểm 0,0,9 và tâm đầu [[0]], K-Means cho tâm 3 và SSE=54. Đổi hai dòng sang K-Medians thì tâm bằng 0, chi phí L1=9.

## Ưu tiên 3 — BFS, A*, Greedy và mê cung, 25% thời gian

Mã thuật toán ở [search.py](search.py). Bài áp dụng ở [examples/search/](examples/search/).

| Bước | Hàm cần học trong search.py | Bài làm ngay sau đó | Cần tự làm được |
|---|---|---|---|
| **8** | `path_to`, `bfs`, `best_first`, `ucs`, `greedy`, `astar` | [graph.py](examples/search/graph.py) | Chạy tay thứ tự lấy đỉnh ra, truy vết đường và cộng chi phí. Sau BFS, so sánh thêm DFS rồi UCS/Greedy/A*. |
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
- `heuristic` là vai trò của hàm ước lượng chi phí còn lại, Manhattan là cách tính cụ thể cho lưới bốn hướng. Ngay cuối `search.py` có hàm `manhattan(pos)` cùng cách gọi BFS, DFS, UCS, Greedy và A* trên một lưới.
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

## Thứ tự hàm trong ba tệp

| Tệp | Thứ tự đọc từ trên xuống |
|---|---|
| [neural_network.py](neural_network.py) | sigmoid → sigmoid_deriv → softmax → cross_entropy → NeuralNetwork (__init__, forward, backward, fit, predict) → gradient_descent |
| [kmeans.py](kmeans.py) | dist → kmeans (đổi hai dòng để thành K-Medians) |
| [search.py](search.py) | path_to → bfs → best_first → ucs → greedy → astar → dfs |

DFS được giữ để so với BFS trong bài mê cung. Phần chuẩn hóa và đọc dữ liệu nằm trong examples/data_tools.py. Vòng Gradient Descent dùng chung nằm trong neural_network.py. Hàm mục tiêu, đạo hàm cụ thể và phép sai phân nằm trong examples/neural_network/gradient_descent.py. Trong kmeans.py, chỉ học dist và vòng kmeans như ảnh mẫu.

## Tự luyện trước khi thi

Sau bước 1–9, làm ít nhất **hai đề tự luyện trong HTML, mỗi đề 70 phút trên giấy**. Trong mỗi bài ghi ý tưởng, công thức, code và đầu ra theo yêu cầu đề. Chạy lại ví dụ tương ứng để dò lỗi. Ghi riêng các lỗi về hệ số đạo hàm, chiều ma trận, tường 0/1, cụm rỗng và truy vết.

Danh sách này ưu tiên theo nội dung cẩm nang. Các con số xác suất ra đề trong HTML là ước đoán của tài liệu.
