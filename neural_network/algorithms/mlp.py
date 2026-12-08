"""Mạng phân loại nhiều lớp. Lớp ẩn tanh, đầu ra softmax, loss cross-entropy."""

from itertools import pairwise
from math import exp, log, sqrt, tanh
from random import Random

from data_tools import numeric_rows
from neural_network.algorithms.logistic import linear, softmax


def initialize(sizes, seed=0):
    """Khởi tạo tham số cho mạng có kích thước lớp ghi trong sizes.

    Hai kích thước liên tiếp cho biết số đầu vào và đầu ra của một lớp.
    Lấy trọng số ngẫu nhiên đều với biên phụ thuộc cả hai kích thước.
    Dùng seed để tái tạo kết quả và đặt các bias ban đầu bằng 0.
    Trả danh sách (ma trận trọng số, vectơ bias) theo thứ tự truyền xuôi.
    """
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("Cần kích thước dương cho mỗi lớp")
    rng = Random(seed)
    layers = []
    for inputs, outputs in pairwise(sizes):
        limit = sqrt(6 / (inputs + outputs))
        weights = [
            [rng.uniform(-limit, limit) for _ in range(inputs)] for _ in range(outputs)
        ]
        layers.append((weights, [0.0] * outputs))
    return layers


def forward(layers, row):
    """Lan truyền một mẫu từ lớp đầu vào đến lớp đầu ra.

    Tại mỗi lớp, nhân đầu vào với từng hàng trọng số rồi cộng bias.
    Áp dụng tanh ở các lớp ẩn và softmax tại lớp cuối.
    Giữ cả mẫu đầu vào và các đầu ra trung gian cho bước backprop.
    Trả (các vectơ kích hoạt, logits cuối) để tính xác suất và loss.
    """
    activations = [row]
    for i, (weights, biases) in enumerate(layers):
        logits = [linear(activations[-1], w, b) for w, b in zip(weights, biases)]
        if i == len(layers) - 1:
            activations.append(softmax(logits))
        else:
            activations.append([tanh(z) for z in logits])
    return activations, logits


def backward(layers, activations, target):
    """Lan truyền ngược để tính gradient của mọi tham số cho một mẫu.

    target là chỉ số lớp thật, activations lấy từ lần forward tương ứng.
    Đầu ra softmax kết hợp cross-entropy cho delta bằng p trừ one-hot.
    Ở lớp ẩn, truyền delta qua các trọng số cũ rồi nhân đạo hàm tanh.
    Trả các cặp (dW, db) theo thứ tự lớp để bước học cập nhật cùng lúc.
    """
    delta = activations[-1].copy()
    delta[target] -= 1
    gradients = []
    for i in reversed(range(len(layers))):
        prev = activations[i]
        dw = [[d * x for x in prev] for d in delta]
        gradients.append((dw, delta))
        if i:
            weights, _ = layers[i]
            delta = [
                (1 - a * a) * sum(w[j] * d for w, d in zip(weights, delta))
                for j, a in enumerate(prev)
            ]
    return gradients[::-1]


def cross_entropy(logits, target):
    """Tính loss nhiều lớp từ điểm đầu ra chưa qua softmax.

    target là chỉ số của lớp đúng trong vectơ logits.
    Tính log tổng các hàm mũ sau khi dịch điểm theo giá trị lớn nhất.
    Trừ điểm của lớp thật để thu được âm log xác suất của lớp đó.
    Trả loss của một mẫu; xác suất lớp thật càng cao thì loss càng nhỏ.
    """
    top = max(logits)
    return (top - logits[target]) + log(sum(exp(z - top) for z in logits))


def fit(X, y, hidden=(8,), epochs=150, rate=0.05, seed=0, batch_size=1, momentum=0.0):
    """Huấn luyện mạng phân loại với lớp ẩn tanh và đầu ra softmax.

    Lấy số chiều từ X và mã hóa các nhãn của y thành chỉ số lớp.
    Mỗi epoch xáo mẫu, chia batch rồi cộng gradient qua từng mẫu.
    Lấy trung bình gradient của batch và cập nhật với rate và momentum.
    batch_size bằng 1 cho SGD, bằng số mẫu cho cập nhật toàn tập.
    Trả (layers, classes) để predict khôi phục đúng nhãn ban đầu.
    """
    X = numeric_rows(X)
    if len(y) != len(X) or epochs < 1 or batch_size < 1 or rate <= 0:
        raise ValueError("Kiểm tra X, y, epochs, batch_size và rate")
    if not 0 <= momentum < 1:
        raise ValueError("momentum phải nằm trong [0, 1)")
    classes = list(dict.fromkeys(y))
    if len(classes) < 2:
        raise ValueError("Train cần ít nhất hai lớp")
    index = {label: i for i, label in enumerate(classes)}
    layers = initialize([len(X[0]), *hidden, len(classes)], seed)

    def zeros():
        """Tạo bộ đệm toàn số 0 có kích thước khớp với tham số mạng.

        Duyệt từng cặp ma trận trọng số và vectơ bias trong layers.
        Tạo riêng từng hàng để cập nhật một hàng không làm đổi hàng khác.
        Cấu trúc này dùng cho tổng gradient của batch và vận tốc momentum.
        Mỗi lần gọi trả các danh sách mới, độc lập với tham số của mạng.
        """
        return [
            ([[0.0] * len(w) for w in weights], [0.0] * len(b)) for weights, b in layers
        ]

    velocity = zeros()
    order = list(range(len(X)))
    rng = Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(X), batch_size):
            batch = order[start : start + batch_size]
            sums = zeros()
            for idx in batch:
                activations, _ = forward(layers, X[idx])
                grads = backward(layers, activations, index[y[idx]])
                for (sw, sb), (dw, db) in zip(sums, grads):
                    for j in range(len(db)):
                        sb[j] += db[j]
                        for k, g in enumerate(dw[j]):
                            sw[j][k] += g
            for (w, b), (sw, sb), (vw, vb) in zip(layers, sums, velocity):
                for j in range(len(b)):
                    vb[j] = momentum * vb[j] - rate * sb[j] / len(batch)
                    b[j] += vb[j]
                    for k in range(len(w[j])):
                        vw[j][k] = momentum * vw[j][k] - rate * sw[j][k] / len(batch)
                        w[j][k] += vw[j][k]
    return layers, classes


def predict(model, X):
    """Dùng mạng đã học để gán nhãn cho một hoặc nhiều mẫu.

    Tách layers và danh sách classes từ kết quả của fit.
    Chạy forward cho từng dòng đặc trưng trong X.
    Lấy chỉ số có xác suất lớn nhất ở lớp cuối rồi tra nhãn gốc.
    Trả danh sách nhãn theo đúng thứ tự các mẫu đầu vào.
    """
    layers, classes = model
    result = []
    for row in X:
        activations, _ = forward(layers, row)
        probabilities = activations[-1]
        result.append(classes[max(range(len(classes)), key=probabilities.__getitem__)])
    return result
