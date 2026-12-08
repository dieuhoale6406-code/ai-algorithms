import numpy as np

from data_tools import numeric_matrix
from neural_network.algorithms.logistic import linear


def train(X, y, rate=0.1, epochs=100, adaline=False):
    """Huấn luyện một bộ phân loại tuyến tính với nhãn -1 và +1.

    Với perceptron, tính lỗi từ nhãn sau khi xét dấu đầu ra.
    Với adaline=True, tính lỗi từ giá trị tuyến tính trước khi xét dấu.
    Cập nhật trọng số theo đặc trưng và cập nhật bias sau mỗi mẫu.
    PLA có thể dừng khi cả lượt đúng hết; ADALINE chạy đủ số epoch.
    Trả trọng số và bias để dùng cho các mẫu có cùng đặc trưng.
    """
    X = numeric_matrix(X)
    if len(X) != len(y) or any(label not in (-1, 1) for label in y):
        raise ValueError("Cần nhãn -1 hoặc +1 cho mỗi dòng")
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        mistakes = 0
        for row, target in zip(X, y):
            z = linear(row, w, b)
            label = 1 if z >= 0 else -1
            error = target - (z if adaline else label)
            w += rate * error * row
            b += rate * error
            mistakes += label != target
        if not adaline and mistakes == 0:
            break
    return w.tolist(), b
