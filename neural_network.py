"""Mạng nơ-ron và đạo hàm."""




import numpy as np


def sigmoid(z):
    """Đổi điểm tuyến tính z thành đầu ra của neuron logistic.

    Giá trị tại z=0 là 0.5, thường là ngưỡng phân lớp nhị phân.
    Công thức là 1 / (1 + exp(-z)) cho một số hoặc một mảng.
    Khi z rất âm, mẫu số có thể thành vô cực và kết quả làm tròn về 0.
    Trả một số từ 0 đến 1 để tính loss hoặc dự đoán.
    """
    z = np.asarray(z, dtype=float)
    return 1 / (1 + np.exp(-z))


def sigmoid_deriv(a):
    """Tính đạo hàm sigmoid từ đầu ra a.
    a bằng sigmoid(z), có thể là số hoặc mảng.
    Đạo hàm theo z là a nhân (1-a).
    Dùng khi truyền delta về lớp ẩn.
    Khi viết giấy chỉ cần nhớ a * (1-a).
    """
    return a * (1 - a)


def linear(x, weights, bias):
    """Tính tổng có trọng số của một mẫu rồi cộng bias.

    x chứa đặc trưng, weights chứa trọng số theo cùng thứ tự.
    Ghép từng giá trị với trọng số của chính đặc trưng đó.
    Cộng các tích và thêm bias một lần cho toàn bộ mẫu.
    Trả logit z để truyền vào hàm kích hoạt hoặc xét dấu.
    """
    return np.dot(x, weights) + bias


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


def cross_entropy(Y, p):
    """Tính loss nhiều lớp từ nhãn one-hot Y và xác suất p.
    Mỗi hàng là một mẫu, mỗi cột là một lớp.
    Nhân log xác suất với nhãn để chọn đúng lớp thật.
    Lấy số đối rồi chia số mẫu.
    Cộng 1e-9 để tránh log(0), như mẫu trong cẩm nang.
    """
    return -np.sum(Y * np.log(p + 1e-9)) / len(Y)


class NeuralNetwork:
    """MLP với lớp ẩn sigmoid và lớp ra softmax, giống khung trong cẩm nang.
    sizes ghi số neuron từ đầu vào đến đầu ra, ví dụ [4, 8, 6, 3].
    Mỗi hàng X là một mẫu; y khi fit là nhãn lớp, ví dụ chữ hoặc số.
    forward lưu kích hoạt, backward tính gradient rồi sửa trọng số.
    Bias là một vectơ riêng cho từng lớp.
    """

    def __init__(self, sizes, lr=0.1, seed=0):
        """Khởi tạo trọng số nhỏ ngẫu nhiên và bias bằng 0.
        sizes có ít nhất hai kích thước dương.
        W[i] có dạng (số neuron vào, số neuron ra).
        lr là tốc độ học, seed giúp chạy lại cùng kết quả.
        Số lớp ẩn có thể thay đổi bằng danh sách sizes.
        """
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W = [rng.normal(0, 0.1, (sizes[i], sizes[i+1])) for i in range(len(sizes)-1)]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        """Truyền từ đầu vào qua từng lớp để tính xác suất.
        A[0] là bảng X, A[i+1] là đầu ra lớp i.
        Mỗi lớp tính z = A @ W + b.
        Lớp ẩn dùng sigmoid, lớp cuối dùng softmax.
        Trả bảng xác suất và giữ A cho bước backward.
        """
        self.A = [np.atleast_2d(X)]
        for i in range(len(self.W)):
            z = self.A[-1] @ self.W[i] + self.b[i]
            a = softmax(z) if i == len(self.W) - 1 else sigmoid(z)
            self.A.append(a)
        return self.A[-1]

    def backward(self, Y):
        """Lan truyền ngược với Y là bảng nhãn one-hot.
        Delta cuối là xác suất dự đoán trừ nhãn thật.
        dW và db lấy trung bình trên số mẫu.
        Truyền lỗi qua W cũ và nhân đạo hàm sigmoid trước khi sửa W.
        Cập nhật W và b bằng cách trừ lr nhân gradient.
        """
        delta = self.A[-1] - Y
        for i in reversed(range(len(self.W))):
            dW = self.A[i].T @ delta / len(Y)
            db = np.mean(delta, axis=0)
            if i:
                delta = (delta @ self.W[i].T) * sigmoid_deriv(self.A[i])
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def fit(self, X, y, epochs=500):
        """Học toàn bộ mẫu trong mỗi vòng lặp.
        Mã hóa nhãn gốc thành chỉ số 0, 1, 2, ... theo thứ tự xuất hiện.
        np.eye tạo nhãn one-hot cho phép tính cross-entropy.
        Mỗi vòng chạy forward rồi backward để sửa trọng số.
        Trả chính mạng đã học để có thể gọi predict.
        """
        self.classes = list(dict.fromkeys(y))
        Y = np.eye(len(self.classes))[[self.classes.index(t) for t in y]]
        for _ in range(epochs):
            self.forward(X)
            self.backward(Y)
        return self

    def predict(self, X):
        """Dự đoán nhãn cho các hàng dữ liệu mới.
        Dùng cùng số cột và thứ tự đặc trưng như tập train.
        forward cho xác suất thuộc mỗi lớp.
        argmax chọn lớp có xác suất cao nhất.
        Trả danh sách nhãn gốc theo thứ tự mẫu.
        """
        return [self.classes[i] for i in np.argmax(self.forward(X), axis=1)]


def minimize_1d(df, x, **options):
    """Áp dụng Gradient Descent cho bài toán chỉ có một biến.

    df nhận một số x và trả đạo hàm tại số đó.
    Bọc điểm đầu và độ dốc vào các vectơ một phần tử.
    Chuyển các tùy chọn rate, steps và tol cho minimize.
    Lấy tọa độ duy nhất của điểm cuối rồi trả dưới dạng số.
    """
    return minimize(lambda p: [df(p[0])], [x], **options)[0]


def minimize(grad, point, rate=0.05, steps=1000, tol=1e-8):
    """Tìm điểm gần dừng của hàm nhiều biến bằng Gradient Descent.

    grad nhận một điểm và trả một thành phần đạo hàm cho mỗi tọa độ.
    Bắt đầu từ bản sao của point, kiểm tra kích thước và tính hữu hạn của gradient.
    Dừng nếu chuẩn Euclid của gradient không vượt tol hoặc đã đủ steps.
    Mỗi bước trừ rate nhân gradient rồi trả điểm cuối cùng.
    """
    point = np.asarray(list(point), dtype=float)
    if rate <= 0 or steps < 0 or tol < 0 or not point.size:
        raise ValueError("Kiểm tra điểm đầu, rate, steps và tol")
    for _ in range(steps):
        slope = np.array(list(grad(point.tolist())), dtype=float)
        if slope.shape != point.shape or not np.isfinite(slope).all():
            raise ValueError("Gradient sai kích thước hoặc không hữu hạn")
        if np.linalg.norm(slope) <= tol:
            break
        point -= rate * slope
    return point.tolist()


def derivative(f, x, h=1e-5):
    """Xấp xỉ đạo hàm của hàm một biến tại x bằng sai phân trung tâm.

    Chọn bước h dương và tính hàm tại x+h và x-h.
    Lấy hiệu hai giá trị rồi chia cho khoảng cách 2h.
    Kết quả là độ dốc gần đúng, có thể dùng để kiểm tra đạo hàm tay.
    Chọn h phù hợp với thang của x để hạn chế sai số làm tròn.
    """
    if h <= 0:
        raise ValueError("h phải dương")
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient(f, point, h=1e-5):
    """Xấp xỉ vectơ đạo hàm riêng của hàm nhiều biến tại point.

    Lần lượt chọn từng tọa độ làm biến đang được khảo sát.
    Giữ các tọa độ khác cố định trong khi đo độ dốc theo trục đó.
    Dùng cùng bước h cho phép sai phân trung tâm ở mỗi trục.
    Trả danh sách gradient theo đúng thứ tự tọa độ của point.
    """
    if h <= 0:
        raise ValueError("h phải dương")
    p = np.asarray(point, dtype=float)
    result = []
    for j in range(len(p)):
        step = np.zeros_like(p)
        step[j] = h
        result.append((f((p + step).tolist()) - f((p - step).tolist())) / (2 * h))
    return result


def fit_scaler(X):
    """Tính các tham số chuẩn hóa từ tập huấn luyện.

    Gom các giá trị của cùng một đặc trưng theo cột.
    Tính trung bình và độ lệch chuẩn tổng thể của từng cột.
    Với cột hằng, dùng mẫu số 1 để tránh chia cho 0.
    Trả hai danh sách (means, scales) để dùng lại cho tập kiểm thử.
    """
    X = numeric_matrix(X)
    scales = X.std(axis=0)
    return X.mean(axis=0).tolist(), np.where(scales == 0, 1.0, scales).tolist()


def transform(X, scaler):
    """Chuẩn hóa bảng X bằng bộ tham số đã tính trên train.

    Mỗi mẫu phải có đủ cột tương ứng với means và scales.
    Ở cột j, lấy giá trị trừ trung bình rồi chia cho độ lệch chuẩn.
    Dùng cùng thứ tự đặc trưng như lúc gọi fit_scaler.
    Trả về bảng số mới có cùng số hàng và cột với X.
    """
    X = numeric_matrix(X)
    means, scales = map(np.asarray, scaler)
    if means.shape != (X.shape[1],) or scales.shape != means.shape:
        raise ValueError("Số cột phải khớp với bộ chuẩn hóa")
    return ((X - means) / scales).tolist()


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


def binary_loss(z, y):
    """Tính binary cross-entropy của một mẫu từ logit z.

    Nhãn y có giá trị 0 hoặc 1.
    Công thức là -y*log(p) - (1-y)*log(1-p), với p = sigmoid(z).
    Giới hạn p cách 0 và 1 một lượng 1e-9 để tránh log(0).
    Trả một giá trị loss để đo mức phù hợp với nhãn thật.
    """
    p = np.clip(sigmoid(z), 1e-9, 1 - 1e-9)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


def numeric_matrix(rows):
    """Đưa các mẫu về ma trận float có dạng (số mẫu, số đặc trưng).

    Mỗi dòng phải có cùng số phần tử và ít nhất một cột.
    Chấp nhận mảng NumPy, bảng số và bộ sinh các dòng.
    Kiểm tra NaN và vô cực trước khi đưa dữ liệu vào thuật toán.
    Trả ma trận hai chiều; các hàm học chỉ đọc ma trận đầu vào.
    """
    if not isinstance(rows, np.ndarray):
        rows = [list(row) for row in rows]
    X = np.asarray(rows, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Cần bảng số hai chiều, khác rỗng và hữu hạn")
    return X


def numeric_rows(rows):
    """Chuyển bảng đặc trưng sang các hàng số thực.

    Mỗi hàng tương ứng với một mẫu, mỗi cột là một đặc trưng.
    Lấy số cột của mẫu đầu làm kích thước cho cả bảng.
    Báo lỗi nếu bảng rỗng, hàng lệch chiều hoặc có NaN hay vô cực.
    Trả về danh sách mới để các thuật toán có thể lặp lại nhiều lần.
    """
    return numeric_matrix(rows).tolist()
