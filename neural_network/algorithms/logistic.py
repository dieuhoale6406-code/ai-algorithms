"""Một neuron sigmoid. dot + bias → output → delta → cập nhật."""

from math import exp, log1p

from data_tools import numeric_rows


def sigmoid(z):
    """Đổi điểm tuyến tính z thành đầu ra của neuron logistic.

    Giá trị tại z=0 là 0.5, thường là ngưỡng phân lớp nhị phân.
    Tính exp với số mũ không dương để tránh tràn số.
    Chọn dạng tương đương của công thức tùy dấu của z.
    Trả một số từ 0 đến 1 để tính loss hoặc dự đoán.
    """
    small = exp(-abs(z))
    return 1 / (1 + small) if z >= 0 else small / (1 + small)


def linear(x, weights, bias):
    """Tính tổng có trọng số của một mẫu rồi cộng bias.

    x chứa đặc trưng, weights chứa trọng số theo cùng thứ tự.
    Ghép từng giá trị với trọng số của chính đặc trưng đó.
    Cộng các tích và thêm bias một lần cho toàn bộ mẫu.
    Trả logit z để truyền vào hàm kích hoạt hoặc xét dấu.
    """
    return sum(v * w for v, w in zip(x, weights, strict=True)) + bias


def softmax(scores):
    """Chuyển điểm của các lớp thành một phân phối xác suất.

    scores chứa một điểm thực cho mỗi lớp của cùng một mẫu.
    Trừ điểm lớn nhất trước khi lấy hàm mũ để tránh tràn số.
    Chia từng kết quả cho tổng các kết quả hàm mũ.
    Trả danh sách xác suất theo thứ tự lớp ban đầu, tổng xấp xỉ 1.
    """
    peak = max(scores)
    values = [exp(z - peak) for z in scores]
    total = sum(values)
    return [v / total for v in values]


def binary_loss(z, y):
    """Tính binary cross-entropy của một mẫu từ logit z.

    Nhãn y có giá trị 0 hoặc 1.
    Công thức dùng log1p và exp(-abs(z)) để giữ ổn định số.
    Ví dụ, z rất âm trong khi y=1 cho mức phạt lớn.
    Trả một giá trị loss để đo mức phù hợp với nhãn thật.
    """
    return max(z, 0) - y * z + log1p(exp(-abs(z)))


def neuron_step(x, y, weights, bias, rate, loss="squared"):
    """Thực hiện một bước học cho một neuron sigmoid trên một mẫu.

    Tính logit và đầu ra o từ trọng số, bias và đặc trưng x.
    Với loss bình phương, delta bằng 2(o-y)o(1-o).
    Với binary cross-entropy, delta rút gọn thành o-y.
    Trừ rate nhân gradient tương ứng rồi trả (trọng số mới, bias mới).
    """
    z = linear(x, weights, bias)
    o = sigmoid(z)
    if loss == "squared":
        delta = 2 * (o - y) * o * (1 - o)
    elif loss == "bce":
        delta = o - y
    else:
        raise ValueError("loss phải là squared hoặc bce")
    updated = [w - rate * delta * v for w, v in zip(weights, x)]
    return updated, bias - rate * delta


def train_binary(X, y, epochs=200, rate=0.1, loss="bce"):
    """Huấn luyện một neuron sigmoid để phân loại hai lớp.

    X là bảng đặc trưng, y phải chứa một nhãn 0/1 cho từng dòng.
    Khởi tạo các trọng số và bias bằng 0.
    Mỗi epoch duyệt dữ liệu theo thứ tự và cập nhật ngay sau từng mẫu.
    Trả (weights, bias) dùng với linear và sigmoid để dự đoán.
    """
    X = numeric_rows(X)
    if len(y) != len(X) or any(v not in (0, 1) for v in y):
        raise ValueError("Cần một nhãn 0/1 cho mỗi dòng")
    weights = [0.0] * len(X[0])
    bias = 0.0
    for _ in range(epochs):
        for row, target in zip(X, y):
            weights, bias = neuron_step(row, target, weights, bias, rate, loss)
    return weights, bias


def one_vs_rest(X, labels, **options):
    """Huấn luyện nhiều neuron nhị phân cho bài toán nhiều lớp.

    Mỗi nhãn xuất hiện trong labels sẽ có một bộ tham số riêng.
    Ở lượt học lớp c, đổi nhãn c thành 1 và mọi lớp còn lại thành 0.
    Dùng chung tập đặc trưng X và các tùy chọn của train_binary.
    Trả từ điển ánh xạ nhãn lớp sang (trọng số, bias) của neuron đó.
    """
    return {
        c: train_binary(X, [int(y == c) for y in labels], **options)
        for c in dict.fromkeys(labels)
    }


def predict_ovr(row, models):
    """Chọn nhãn cho một mẫu theo cách một-chọi-phần-còn-lại.

    row phải có các cột theo thứ tự đã dùng khi huấn luyện.
    Tính điểm tuyến tính từ từng bộ trọng số và bias trong models.
    Sigmoid tăng theo logit nên có thể so trực tiếp các điểm tuyến tính.
    Trả nhãn của mô hình có điểm cao nhất cho mẫu này.
    """
    return max(models, key=lambda c: linear(row, *models[c]))
