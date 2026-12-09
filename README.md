# ai-algorithms

Ba tệp mã nguồn để học và viết Python trên giấy. Cài NumPy một lần bằng `python -m pip install -r requirements.txt`.

| Nhóm | Tệp | Học từ đâu |
|---|---|---|
| Tìm kiếm | [search.py](search.py) | `path_to`, `bfs`, `best_first`, `dfs` |
| Phân cụm | [kmeans.py](kmeans.py) | `dist`, `kmeans`. Đổi hai dòng ghi chú để thành K-Medians |
| Mạng nơ-ron | [neural_network.py](neural_network.py) | `sigmoid`, `sigmoid_deriv`, `softmax`, `cross_entropy` → lớp `NeuralNetwork` → `gradient_descent` |

Mỗi hàm có đoạn mô tả để đọc trước khi luyện viết phần thân. Ngay cuối mỗi tệp thuật toán có một ví dụ nhỏ để đọc và chạy trực tiếp. Các bài đầy đủ ở `examples/`, dữ liệu mẫu ở `data/`, kiểm thử ở `tests/`.

```shell
python search.py
python kmeans.py
python neural_network.py
```

```text
ai-algorithms/
├── search.py
├── kmeans.py
├── neural_network.py
├── examples/
│   ├── search/          # Đồ thị, mê cung, gáo nước, bảng trượt, xoay ma trận
│   ├── kmeans/          # Điểm nhỏ và Countries.csv
│   ├── neural_network/  # Neuron trên bảng, XOR, một bước backprop, GD, train/test
│   └── data_tools.py    # Đọc và khảo sát dữ liệu cho các bài mẫu
├── data/
└── tests/
```

```shell
python -m examples.search.graph
python -m examples.kmeans.points
python -m examples.neural_network.xor
python -m examples.neural_network.board
python -m examples.neural_network.train_test
python -m unittest discover -v
```

## Mạng nơ-ron theo cẩm nang

Mạng dùng sigmoid ở lớp ẩn, softmax và cross-entropy ở đầu ra. Mỗi epoch cập nhật toàn bộ tập train. Đổi số lớp bằng danh sách kích thước. Giống khung trong HTML, `fit(X,Y)` nhận nhãn one-hot, `predict(X)` trả chỉ số lớp.

```python
import numpy as np
from neural_network import NeuralNetwork
from examples.data_tools import fit_scaler, transform

scaler = fit_scaler(X_train)
X = transform(X_train, scaler)
test = transform(X_test, scaler)
classes = list(dict.fromkeys(y_train))
Y = np.eye(len(classes))[[classes.index(label) for label in y_train]]
model = NeuralNetwork([len(X[0]), 8, 6, len(classes)], lr=0.1)
model.fit(X, Y, epochs=1000)
predicted = [classes[i] for i in model.predict(test)]
accuracy = sum(a == b for a, b in zip(y_test, predicted)) / len(y_test)
```

Với trọng số `W` dạng (số vào, số ra), forward dùng `A @ W + b`, gradient dùng `A.T @ delta`, truyền lỗi về dùng `delta @ W.T`. Tính delta lớp trước bằng trọng số cũ rồi mới cập nhật.

Muốn tính tay một vòng, gọi `forward(X)`, chép `model.A`, rồi `backward(Y)` với Y là one-hot. Loss là `cross_entropy(Y, p)` từ xác suất p. Các hàm loss dùng 1e-9 để tránh log(0), nên giá trị với xác suất cực nhỏ là xấp xỉ. Nếu đề cho lớp ẩn ReLU, thay sigmoid bằng `np.maximum(0, z)` và đạo hàm bằng `(a > 0)`.

Để tìm cực tiểu của một hàm riêng, dùng `gradient_descent(df, x, lr, steps)` trong `neural_network.py`. Ví dụ với f(x)=(x-3)², đạo hàm là 2(x-3).

```python
from neural_network import gradient_descent
x = gradient_descent(lambda x: 2*(x-3), x=0, lr=0.1)
```

Trong mạng, hai dòng `W -= lr*dW` và `b -= lr*db` ở `backward` chính là bước Gradient Descent cho trọng số và bias.

## Tìm kiếm và phân cụm

```python
from search import bfs, astar
from kmeans import kmeans

path, order = bfs(start, goal, neighbors)
path, cost, order = astar(start, goal, edges, heuristic)
labels, centers, history = kmeans(X, 3, centers)
```

`goal(u)` trả True khi gặp đích, `neighbors(u)` trả danh sách các trạng thái kế. Với UCS, Greedy và A*, `edges(u)` trả danh sách (trạng thái kế, chi phí). Trong K-Means, `centers` chứa đúng k tâm đề cho, `history` ghi chi phí sau mỗi lần cập nhật. Để thành K-Medians, đổi bình phương hiệu sang trị tuyệt đối trong `dist` và `np.mean` sang `np.median` trong `kmeans`.

## Dữ liệu và bài thi

CSV có thể đọc bằng `read_csv`, chọn cột bằng `select`. TXT theo định dạng `X=[...]`, `Y=[...]` đọc bằng `read_xy`. Các hàm này nằm trong [examples/data_tools.py](examples/data_tools.py) và dùng chung cho các bài mẫu. Dữ liệu phải có các đặc trưng số, cùng số cột và được xử lý ô trống trước khi học.

```python
from examples.data_tools import read_csv, select, read_xy
rows = read_csv("data/countries.csv", header=True)
X, names = select(rows, features=[1, 2], label=0)
X_train, y_train = read_xy("Training.txt")
```

Các bài còn lại chạy cùng cách từ thư mục gốc.

```shell
python -m examples.search.maze
python -m examples.search.water_jugs
python -m examples.search.sliding_puzzle
python -m examples.search.matrix_rotation
python -m examples.kmeans.countries --k 2
python -m examples.neural_network.one_step
python -m examples.neural_network.gradient_descent
python -m examples.neural_network.train_test Training.txt Testing.txt
```

- [Ưu tiên ôn theo cẩm nang và vị trí từng hàm](VIET_TAY.md)
- [Nhận dạng bài và chọn độ đo](NHAN_DANG_BAI.md)
- [Các dạng đề đã khảo sát](DANG_DE.md)

Lý thuyết chính dựa trên bài giảng của thầy Phạm Minh Tuấn. Phần mạng sigmoid và cách viết code ngắn tham khảo cẩm nang `OnThiCuoiKy_TTNT.html` của bạn. Phân cụm đối chiếu thêm slide lớp và đề cũ. [Bài giảng](https://thuvienso.net/document/view/bai-giang-mon-tri-tue-nhan-tao-pham-minh-tuan-726284)

Phiên bản ba tệp đổi cách gọi mạng thành `NeuralNetwork.fit(X,Y)` với Y one-hot, dùng trọng số (số vào, số ra), lớp ẩn sigmoid và huấn luyện toàn batch. Khi học bài yêu cầu thư viện chuẩn, tham khảo [bản Python thuần](https://github.com/dieuhoale6406-code/ai-algorithms/tree/4469992).
