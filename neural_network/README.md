# Mạng nơ-ron và đạo hàm

**Học theo thứ tự**: chạy bài sigmoid trên bảng → thay hàm loss → học một neuron → chạy một bước backprop trên mạng nhỏ → huấn luyện với file dữ liệu.

| Nội dung | Mở mã |
|---|---|
| Đạo hàm trên bảng, GD và công cụ SymPy | [Hướng dẫn đạo hàm](calculus/README.md), [thực hành](calculus/examples/board.py) |
| Perceptron ngưỡng cứng và ADALINE | [perceptron.py](algorithms/perceptron.py) |
| Một neuron sigmoid, loss bình phương/BCE, một-chọi-còn-lại | [logistic.py](algorithms/logistic.py) |
| MLP, softmax, backprop, SGD/mini-batch và momentum | [mlp.py](algorithms/mlp.py) |
| In từng ma trận gradient | [Một bước trên mạng nhỏ](examples/one_step.py) |
| AND và XOR | [Ví dụ cổng logic](examples/xor.py) |
| Phân loại CSV hoặc TXT, xuất nhãn mới | [train_test.py](examples/train_test.py) |

Chạy từ thư mục gốc:

```shell
python -m neural_network.calculus.examples.board
python -m neural_network.examples.one_step
python -m neural_network.examples.train_test
python -m unittest discover -s neural_network/tests -v
```

Mặc định mạng MLP có dạng **d đầu vào → 8 neuron tanh → C đầu ra softmax**. d lấy từ số cột đặc trưng, C là số nhãn khác nhau trong tập train. Để dùng mô hình softmax tuyến tính, đặt `hidden=()`. Để luyện mạng nhiều lớp ẩn, ví dụ đặt `hidden=(8,4)`.
