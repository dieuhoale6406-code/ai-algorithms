"""Mạng phân loại nhiều lớp. Lớp ẩn tanh, đầu ra softmax, loss cross-entropy."""

from itertools import pairwise

import numpy as np

from data_tools import numeric_matrix
from neural_network.algorithms.logistic import softmax


def initialize(sizes, seed=0):
    """Khởi tạo tham số cho mạng có kích thước lớp ghi trong sizes.

    Hai kích thước liên tiếp cho biết số đầu vào và đầu ra của một lớp.
    Lấy trọng số ngẫu nhiên đều với biên phụ thuộc cả hai kích thước.
    Dùng seed để tái tạo kết quả và đặt các bias ban đầu bằng 0.
    Trả danh sách (ma trận trọng số, vectơ bias) theo thứ tự truyền xuôi.
    """
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("Cần kích thước dương cho mỗi lớp")
    rng = np.random.default_rng(seed)
    layers = []
    for inputs, outputs in pairwise(sizes):
        limit = np.sqrt(6 / (inputs + outputs))
        weights = rng.uniform(-limit, limit, (outputs, inputs))
        layers.append((weights, np.zeros(outputs)))
    return layers


def forward(layers, row):
    """Lan truyền một mẫu hoặc một batch từ lớp đầu vào đến lớp đầu ra.

    Tại mỗi lớp, nhân đầu vào với từng hàng trọng số rồi cộng bias.
    Áp dụng tanh ở các lớp ẩn và softmax tại lớp cuối.
    Giữ cả mẫu đầu vào và các đầu ra trung gian cho bước backprop.
    Trả (các vectơ kích hoạt, logits cuối) để tính xác suất và loss.
    """
    activations = [np.asarray(row, dtype=float)]
    for i, (weights, biases) in enumerate(layers):
        logits = activations[-1] @ np.asarray(weights).T + biases
        output = softmax(logits) if i == len(layers) - 1 else np.tanh(logits)
        activations.append(output)
    return activations, logits


def backward(layers, activations, target):
    """Lan truyền ngược để tính gradient cho một mẫu hoặc một batch.

    target là chỉ số lớp thật cho một mẫu hoặc vectơ chỉ số của batch.
    Đầu ra softmax kết hợp cross-entropy cho delta bằng p trừ one-hot.
    Ở lớp ẩn, truyền delta qua các trọng số cũ rồi nhân đạo hàm tanh.
    Trả các cặp (dW, db) theo thứ tự lớp, lấy trung bình trên batch.
    """
    delta = np.atleast_2d(activations[-1]).copy()
    targets = np.atleast_1d(target)
    if targets.shape != (len(delta),):
        raise ValueError("Cần một chỉ số lớp thật cho mỗi dòng")
    delta[np.arange(len(delta)), targets] -= 1
    delta /= len(delta)
    gradients = []
    for i in reversed(range(len(layers))):
        prev = np.atleast_2d(activations[i])
        gradients.append((delta.T @ prev, delta.sum(axis=0)))
        if i:
            weights, _ = layers[i]
            delta = (delta @ weights) * (1 - prev**2)
    return gradients[::-1]


def cross_entropy(logits, target):
    """Tính loss nhiều lớp từ điểm đầu ra chưa qua softmax.

    target là chỉ số của lớp đúng trong vectơ logits.
    Tính log tổng các hàm mũ sau khi dịch điểm theo giá trị lớn nhất.
    Trừ điểm của lớp thật để thu được âm log xác suất của lớp đó.
    Trả loss của một mẫu; xác suất lớp thật càng cao thì loss càng nhỏ.
    """
    scores = np.asarray(logits, dtype=float)
    shifted = scores - scores.max()
    return float(np.logaddexp.reduce(shifted) - shifted[target])


def fit(X, y, hidden=(8,), epochs=150, rate=0.05, seed=0, batch_size=1, momentum=0.0):
    """Huấn luyện mạng phân loại với lớp ẩn tanh và đầu ra softmax.

    Lấy số chiều từ X và mã hóa các nhãn của y thành chỉ số lớp.
    Mỗi epoch xáo mẫu, chia batch rồi tính gradient cả batch bằng tích ma trận.
    Lấy trung bình gradient của batch và cập nhật với rate và momentum.
    batch_size bằng 1 cho SGD, bằng số mẫu cho cập nhật toàn tập.
    Trả (layers, classes) để predict khôi phục đúng nhãn ban đầu.
    """
    X = numeric_matrix(X)
    if len(y) != len(X) or epochs < 1 or batch_size < 1 or rate <= 0:
        raise ValueError("Kiểm tra X, y, epochs, batch_size và rate")
    if not 0 <= momentum < 1:
        raise ValueError("momentum phải nằm trong [0, 1)")
    classes = list(dict.fromkeys(y))
    if len(classes) < 2:
        raise ValueError("Train cần ít nhất hai lớp")
    index = {label: i for i, label in enumerate(classes)}
    targets = np.array([index[label] for label in y])
    layers = initialize([X.shape[1], *hidden, len(classes)], seed)
    velocity = [(np.zeros_like(w), np.zeros_like(b)) for w, b in layers]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            batch = order[start : start + batch_size]
            activations, _ = forward(layers, X[batch])
            grads = backward(layers, activations, targets[batch])
            for i, ((w, b), (dw, db)) in enumerate(zip(layers, grads)):
                vw, vb = velocity[i]
                vw = momentum * vw - rate * dw
                vb = momentum * vb - rate * db
                w += vw
                b += vb
                velocity[i] = vw, vb
    return layers, classes


def predict(model, X):
    """Dùng mạng đã học để gán nhãn cho một hoặc nhiều mẫu.

    Tách layers và danh sách classes từ kết quả của fit.
    Chạy forward cho các dòng đặc trưng trong X bằng một phép tính theo batch.
    Lấy chỉ số có xác suất lớn nhất ở lớp cuối rồi tra nhãn gốc.
    Trả danh sách nhãn theo đúng thứ tự các mẫu đầu vào.
    """
    layers, classes = model
    rows = list(X) if not isinstance(X, np.ndarray) else X
    if not len(rows):
        return []
    activations, _ = forward(layers, numeric_matrix(rows))
    return [classes[i] for i in activations[-1].argmax(axis=1)]
