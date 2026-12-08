"""MLP phân loại. Mỗi hàng của X là một mẫu, mỗi hàng của W là một neuron."""

import numpy as np

from data_tools import numeric_matrix
from neural_network.algorithms.logistic import softmax


def forward(layers, row):
    """Tính đầu ra của một mẫu hoặc một batch.
    A[0] là dữ liệu đầu vào.
    Mỗi lớp tính z = A @ W.T + b.
    Lớp ẩn dùng tanh, lớp cuối dùng softmax.
    Trả mọi kích hoạt A và logits z của lớp cuối.
    """
    A = [np.asarray(row, dtype=float)]
    for i, (W, b) in enumerate(layers):
        z = A[-1] @ np.asarray(W).T + b
        A.append(softmax(z) if i == len(layers) - 1 else np.tanh(z))
    return A, z


def backward(layers, activations, target):
    """Tính gradient từ lớp cuối về lớp đầu.
    Delta của softmax + cross-entropy là p trừ one-hot.
    Chia delta cho số mẫu để lấy gradient trung bình.
    Với lớp ẩn tanh, nhân thêm đạo hàm 1 - a².
    Trả các cặp (dW, db) theo thứ tự các lớp.
    """
    p = np.atleast_2d(activations[-1])
    target = np.atleast_1d(target)
    if target.shape != (len(p),):
        raise ValueError("Cần một chỉ số lớp thật cho mỗi dòng")
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(p)), target] = 1
    delta = (p - one_hot) / len(p)
    grads = []
    for i in reversed(range(len(layers))):
        a = np.atleast_2d(activations[i])
        dW = delta.T @ a
        db = np.sum(delta, axis=0)
        grads.append((dW, db))
        if i:
            delta = (delta @ layers[i][0]) * (1 - a**2)
    return grads[::-1]


def fit(X, y, hidden=(8,), epochs=150, rate=0.05, seed=0, batch_size=1, momentum=0.0):
    """Học mạng bằng forward, backward và cập nhật trọng số.
    hidden ghi lần lượt số neuron của các lớp ẩn.
    batch_size=1 cập nhật sau từng mẫu, batch_size=len(X) dùng toàn tập.
    momentum=0 cho bước thông thường W -= rate*dW và b -= rate*db.
    Trả trọng số các lớp và bảng nhãn dùng khi dự đoán.
    """
    X = numeric_matrix(X)
    if len(y) != len(X) or epochs < 1 or batch_size < 1 or rate <= 0 or not 0 <= momentum < 1:
        raise ValueError("Kiểm tra nhãn, epochs, batch_size, rate và momentum")
    classes = list(dict.fromkeys(y))
    if len(classes) < 2:
        raise ValueError("Train cần ít nhất hai lớp")
    index = {c: i for i, c in enumerate(classes)}
    targets = np.array([index[c] for c in y])
    layers = initialize([X.shape[1], *hidden, len(classes)], seed)
    rng = np.random.default_rng(seed)
    previous = [(0, 0)] * len(layers)
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            batch = order[start:start + batch_size]
            A, _ = forward(layers, X[batch])
            grads = backward(layers, A, targets[batch])
            for i, (dW, db) in enumerate(grads):
                W, b = layers[i]
                if momentum:
                    old_dW, old_db = previous[i]
                    dW = dW + momentum * old_dW
                    db = db + momentum * old_db
                    previous[i] = dW, db
                W -= rate * dW
                b -= rate * db
    return layers, classes


def predict(model, X):
    """Chọn lớp có xác suất lớn nhất cho mỗi mẫu.
    model là cặp (layers, classes) do fit trả về.
    X dùng cùng thứ tự đặc trưng như khi học.
    Lấy chỉ số lớn nhất theo từng hàng xác suất.
    Trả các nhãn gốc theo thứ tự mẫu.
    """
    layers, classes = model
    rows = X if isinstance(X, np.ndarray) else list(X)
    if len(rows) == 0:
        return []
    A, _ = forward(layers, numeric_matrix(rows))
    return [classes[i] for i in A[-1].argmax(axis=1)]


def initialize(sizes, seed=0):
    """Khởi tạo Xavier với bias bằng 0.
    sizes chứa số neuron của từng lớp, kể cả lớp vào.
    W có số hàng bằng số neuron ra và số cột bằng số đầu vào.
    Giới hạn đều của trọng số là ±sqrt(6/(số vào + số ra)).
    Trả danh sách (W, b) theo thứ tự truyền xuôi.
    """
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("Cần kích thước dương cho mỗi lớp")
    rng = np.random.default_rng(seed)
    layers = []
    for i in range(len(sizes) - 1):
        inputs, outputs = sizes[i], sizes[i + 1]
        bound = np.sqrt(6 / (inputs + outputs))
        W = rng.uniform(-bound, bound, (outputs, inputs))
        layers.append((W, np.zeros(outputs)))
    return layers


def cross_entropy(logits, target):
    """Tính cross-entropy của một mẫu từ logits.
    target là chỉ số lớp thật.
    Dịch các logit để ổn định phép tính.
    Lấy log tổng hàm mũ rồi trừ logit lớp thật.
    Kết quả bằng âm log xác suất của lớp thật.
    """
    z = np.asarray(logits, dtype=float)
    z = z - z.max()
    return float(np.log(np.sum(np.exp(z))) - z[target])
