"""Một neuron sigmoid. dot + bias → output → delta → cập nhật."""

import numpy as np

from data_tools import numeric_matrix


def sigmoid(z):
    """Đổi điểm tuyến tính z thành đầu ra của neuron logistic.

    Giá trị tại z=0 là 0.5, thường là ngưỡng phân lớp nhị phân.
    Công thức là 1 / (1 + exp(-z)) cho một số hoặc một mảng.
    Khi z rất âm, mẫu số có thể thành vô cực và kết quả làm tròn về 0.
    Trả một số từ 0 đến 1 để tính loss hoặc dự đoán.
    """
    z = np.asarray(z, dtype=float)
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-z))


def linear(x, weights, bias):
    """Tính tổng có trọng số của một mẫu rồi cộng bias.

    x chứa đặc trưng, weights chứa trọng số theo cùng thứ tự.
    Ghép từng giá trị với trọng số của chính đặc trưng đó.
    Cộng các tích và thêm bias một lần cho toàn bộ mẫu.
    Trả logit z để truyền vào hàm kích hoạt hoặc xét dấu.
    """
    return np.dot(x, weights) + bias


def softmax(scores):
    """Chuyển điểm của các lớp thành một phân phối xác suất.

    scores chứa một điểm thực cho mỗi lớp của cùng một mẫu.
    Trừ điểm lớn nhất trước khi lấy hàm mũ để tránh tràn số.
    Chia từng kết quả cho tổng các kết quả hàm mũ.
    Trả mảng xác suất theo thứ tự lớp; tổng trên trục cuối xấp xỉ 1.
    """
    scores = np.asarray(scores, dtype=float)
    e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def binary_loss(z, y):
    """Tính binary cross-entropy của một mẫu từ logit z.

    Nhãn y có giá trị 0 hoặc 1.
    Công thức trên giấy là -y*log(p) - (1-y)*log(1-p), với p = sigmoid(z).
    Ví dụ, z rất âm trong khi y=1 cho mức phạt lớn.
    Trả một giá trị loss để đo mức phù hợp với nhãn thật.
    """
    z = np.asarray(z, dtype=float)
    # log1p(t) = log(1+t). Dùng logit để vẫn tính đúng khi p làm tròn thành 0 hoặc 1.
    penalty = np.maximum(z, 0) - y * z
    return penalty + np.log1p(np.exp(-np.abs(z)))


def neuron_step(x, y, weights, bias, rate, loss="squared"):
    """Thực hiện một bước học cho một neuron sigmoid trên một mẫu.

    Tính logit và đầu ra o từ trọng số, bias và đặc trưng x.
    Với loss bình phương, delta bằng 2(o-y)o(1-o).
    Với binary cross-entropy, delta rút gọn thành o-y.
    Trừ rate nhân gradient tương ứng rồi trả (trọng số mới, bias mới).
    """
    if loss not in ("squared", "bce"):
        raise ValueError("loss phải là squared hoặc bce")
    x = np.asarray(x)
    o = sigmoid(x @ weights + bias)
    delta = o - y
    if loss == "squared":
        delta *= 2 * o * (1 - o)
    updated = weights - rate * delta * x
    if not isinstance(weights, np.ndarray):
        updated = updated.tolist()
    return updated, bias - rate * delta


def train_binary(X, y, epochs=200, rate=0.1, loss="bce"):
    """Huấn luyện một neuron sigmoid để phân loại hai lớp.

    X là bảng đặc trưng, y phải chứa một nhãn 0/1 cho từng dòng.
    Khởi tạo các trọng số và bias bằng 0.
    Mỗi epoch duyệt dữ liệu theo thứ tự và cập nhật ngay sau từng mẫu.
    Trả (weights, bias) dùng với linear và sigmoid để dự đoán.
    """
    X = numeric_matrix(X)
    if len(y) != len(X) or not np.isin(y, [0, 1]).all():
        raise ValueError("Cần một nhãn 0/1 cho mỗi dòng")
    weights, bias = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for row, target in zip(X, y):
            weights, bias = neuron_step(row, target, weights, bias, rate, loss)
    return weights.tolist(), bias


def one_vs_rest(X, labels, **options):
    """Huấn luyện nhiều neuron nhị phân cho bài toán nhiều lớp.

    Mỗi nhãn xuất hiện trong labels sẽ có một bộ tham số riêng.
    Ở lượt học lớp c, đổi nhãn c thành 1 và mọi lớp còn lại thành 0.
    Dùng chung tập đặc trưng X và các tùy chọn của train_binary.
    Trả từ điển ánh xạ nhãn lớp sang (trọng số, bias) của neuron đó.
    """
    models = {}
    for c in dict.fromkeys(labels):
        targets = [int(y == c) for y in labels]
        models[c] = train_binary(X, targets, **options)
    return models


def predict_ovr(row, models):
    """Chọn nhãn cho một mẫu theo cách một-chọi-phần-còn-lại.

    row phải có các cột theo thứ tự đã dùng khi huấn luyện.
    Tính điểm tuyến tính từ từng bộ trọng số và bias trong models.
    Sigmoid tăng theo logit nên có thể so trực tiếp các điểm tuyến tính.
    Trả nhãn của mô hình có điểm cao nhất cho mẫu này.
    """
    scores = {c: linear(row, w, b) for c, (w, b) in models.items()}
    return max(scores, key=scores.get)
