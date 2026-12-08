"""Mạng nơ-ron. Chạy thử bằng python neural_network.py."""


import ast
import csv
import operator
from collections import Counter
from math import isfinite
from random import Random

import numpy as np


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


def sigmoid_deriv(a):
    """Tính đạo hàm sigmoid từ đầu ra a.
    a bằng sigmoid(z), có thể là số hoặc mảng.
    Đạo hàm theo z là a nhân (1-a).
    Dùng khi truyền delta về lớp ẩn.
    Khi viết giấy chỉ cần nhớ a * (1-a).
    """
    return a * (1 - a)


def cross_entropy(Y, p):
    """Tính loss nhiều lớp từ nhãn one-hot Y và xác suất p.
    Mỗi hàng là một mẫu, mỗi cột là một lớp.
    Nhân log xác suất với nhãn để chọn đúng lớp thật.
    Lấy số đối rồi chia số mẫu.
    Cộng 1e-9 để tránh log(0), như mẫu trong cẩm nang.
    """
    return -np.sum(Y * np.log(p + 1e-9)) / len(Y)


def sigmoid(z):
    """Đổi điểm tuyến tính z thành đầu ra của neuron logistic.

    Giá trị tại z=0 là 0.5, thường là ngưỡng phân lớp nhị phân.
    Công thức là 1 / (1 + exp(-z)) cho một số hoặc một mảng.
    Khi z rất âm, mẫu số có thể thành vô cực và kết quả làm tròn về 0.
    Trả một số từ 0 đến 1 để tính loss hoặc dự đoán.
    """
    z = np.asarray(z, dtype=float)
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
    Công thức là -y*log(p) - (1-y)*log(1-p), với p = sigmoid(z).
    Giới hạn p cách 0 và 1 một lượng 1e-9 để tránh log(0).
    Trả một giá trị loss để đo mức phù hợp với nhãn thật.
    """
    p = np.clip(sigmoid(z), 1e-9, 1 - 1e-9)
    return -y * np.log(p) - (1 - y) * np.log(1 - p)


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


def perceptron(X, y, rate=0.1, epochs=100, adaline=False):
    """Huấn luyện một bộ phân loại tuyến tính với nhãn -1 và +1.

    Với perceptron, tính lỗi từ nhãn sau khi xét dấu đầu ra.
    Với adaline=True, tính lỗi từ giá trị tuyến tính trước khi xét dấu.
    Cập nhật trọng số theo đặc trưng và cập nhật bias sau mỗi mẫu.
    PLA có thể dừng khi cả lượt đúng hết; ADALINE chạy đủ số epoch.
    Trả trọng số và bias để dùng cho các mẫu có cùng đặc trưng.
    """
    X = numeric_matrix(X)
    if len(X) != len(y) or not np.isin(y, [-1, 1]).all():
        raise ValueError("Cần nhãn -1 hoặc +1 cho mỗi dòng")
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        mistakes = 0
        for row, target in zip(X, y):
            z = row @ w + b
            label = 1 if z >= 0 else -1
            error = target - (z if adaline else label)
            w += rate * error * row
            b += rate * error
            mistakes += label != target
        if not adaline and mistakes == 0:
            break
    return w.tolist(), b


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


def minimize_1d(df, x, **options):
    """Áp dụng Gradient Descent cho bài toán chỉ có một biến.

    df nhận một số x và trả đạo hàm tại số đó.
    Bọc điểm đầu và độ dốc vào các vectơ một phần tử.
    Chuyển các tùy chọn rate, steps và tol cho minimize.
    Lấy tọa độ duy nhất của điểm cuối rồi trả dưới dạng số.
    """
    return minimize(lambda p: [df(p[0])], [x], **options)[0]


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


def read_csv(path, header=False):
    """Đọc một tệp CSV thành danh sách các dòng.

    Dùng UTF-8 có hỗ trợ dấu BOM thường gặp ở tệp xuất từ Excel.
    Bỏ qua dòng rỗng khi duyệt bằng csv.reader.
    Nếu header=True, bỏ dòng đầu tiên còn lại.
    Giữ nguyên các ô ở dạng chuỗi để người gọi chọn cột số và nhãn.
    """
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if header:
        rows = rows[1:]
    return rows


def select(rows, features, label=None):
    """Tách các cột đặc trưng và cột nhãn từ bảng đầu vào.

    features chứa các chỉ số cột theo đúng thứ tự muốn huấn luyện.
    Mỗi dòng của X chỉ giữ các cột đã chọn và được chuyển sang float.
    Nếu truyền label, lấy nguyên giá trị ở cột đó làm nhãn.
    Trả về (X, y), trong đó y bằng None khi chỉ cần đặc trưng.
    """
    X = numeric_rows([[row[i] for i in features] for row in rows])
    y = None if label is None else [row[label] for row in rows]
    return X, y


def read_xy(path):
    """Đọc định dạng TXT của đề với hai phép gán X và Y.

    Phân tích cú pháp để nhận cả danh sách viết trên nhiều dòng.
    Đọc giá trị literal của từng phép gán và chuyển X sang bảng số.
    Nếu có Y, kiểm tra số nhãn có bằng số mẫu hay không.
    Trả về (X, Y), hoặc (X, None) cho tệp chỉ có dữ liệu dự đoán.
    """
    with open(path, encoding="utf-8-sig") as stream:
        statements = ast.parse(stream.read()).body
    fields = {}
    for line in statements:
        if not isinstance(line, ast.Assign) or len(line.targets) != 1:
            raise ValueError("Cần phép gán X hoặc Y")
        target = line.targets[0]
        if not isinstance(target, ast.Name) or target.id not in ("X", "Y"):
            raise ValueError("Chỉ chấp nhận X và Y")
        fields[target.id] = ast.literal_eval(line.value)
    X = numeric_rows(fields["X"])
    y = fields.get("Y")
    if y is not None and len(y) != len(X):
        raise ValueError("X và Y khác số mẫu")
    return X, y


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


def split(X, y, fraction=0.2, seed=0):
    """Chia ngẫu nhiên các cặp mẫu và nhãn thành train và test.

    fraction là tỉ lệ dành cho test, nằm giữa 0 và 1.
    Xáo chỉ số theo seed để giữ mỗi mẫu đi cùng đúng nhãn.
    Giữ ít nhất một mẫu ở mỗi phần khi dữ liệu có từ hai mẫu.
    Trả hai cặp theo thứ tự (X_train, y_train), (X_test, y_test).
    """
    if len(X) != len(y) or len(y) < 2 or not 0 < fraction < 1:
        raise ValueError("Cần X, y cùng độ dài >= 2 và 0 < fraction < 1")
    indices = list(range(len(y)))
    Random(seed).shuffle(indices)
    cut = max(1, min(len(y) - 1, round(len(y) * fraction)))
    return [
        ([X[i] for i in part], [y[i] for i in part])
        for part in (indices[cut:], indices[:cut])
    ]


def inspect(rows):
    """Khảo sát từng cột trước khi chọn đặc trưng và nhãn.

    Kiểm tra mọi dòng có cùng số cột rồi duyệt theo chiều dọc.
    Đếm riêng chuỗi, số hữu hạn và số không hữu hạn.
    Đếm ô trống và số giá trị khác nhau sau khi bỏ khoảng trắng.
    Trả một bộ (thống kê kiểu, số ô trống, số giá trị riêng) cho mỗi cột.
    """
    if not rows:
        return []
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Số cột thay đổi giữa các dòng. Kiểm tra dấu phân cách")
    report = []
    for col in zip(*rows):
        values = [str(v).strip() for v in col if str(v).strip()]
        kinds: Counter[str] = Counter()
        for v in values:
            try:
                kind = "số" if isfinite(float(v)) else "số không hữu hạn"
            except ValueError:
                kind = "chữ"
            kinds[kind] += 1
        report.append((dict(kinds), len(col) - len(values), len(set(values))))
    return report



def differentiate(formula, variables):
    """Tính công thức đạo hàm riêng của biểu thức theo từng biến.

    formula có thể chứa phép toán số học và các hàm toán được hỗ trợ.
    Chấp nhận cả dấu mũ ^ và ** rồi phân tích thành cây cú pháp.
    Chuyển cây sang biểu thức SymPy và lấy đạo hàm theo từng tên biến.
    Trả từ điển ghép tên biến với biểu thức đạo hàm đã phân tích nhân tử.
    """
    import sympy as sp

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    functions = {
        name: getattr(sp, name)
        for name in ("exp", "log", "sin", "cos", "tan", "sqrt", "tanh")
    }

    def convert(node):
        """Dịch một nút của cây cú pháp thành biểu thức SymPy.

        Nút số và nút tên cho hằng số hoặc ký hiệu biến thực.
        Với phép toán, dịch các toán hạng con rồi áp dụng toán tử tương ứng.
        Lời gọi hàm phải có tên được hỗ trợ và đúng một đối số vị trí.
        Trả biểu thức đã dựng hoặc báo ValueError khi gặp cú pháp ngoài phạm vi.
        """
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name):
            return sp.pi if node.id == "pi" else sp.Symbol(node.id, real=True)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = convert(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](convert(node.left), convert(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and len(node.args) == 1
            and not node.keywords
        ):
            return functions[node.func.id](convert(node.args[0]))
        raise ValueError("Dùng biến, số, + - * / ** và hàm toán một đối số")

    expression = convert(ast.parse(formula.replace("^", "**"), mode="eval").body)
    return {
        name: sp.factor(sp.diff(expression, sp.Symbol(name, real=True)))
        for name in variables
    }


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = [0, 1, 1, 0]
    model = NeuralNetwork([2, 4, 2], lr=1, seed=1).fit(X, y, epochs=10000)
    print("XOR:", model.predict(X))
    print("Board step:", neuron_step([2], 1, [0], 0, 0.1))
    print("Gradient Descent:", minimize_1d(lambda x: 2*(x-3), 0))
