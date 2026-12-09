"""Khung mạng sigmoid → softmax theo cẩm nang ôn thi."""

import numpy as np


def sigmoid(z):
    """Đổi điểm z thành đầu ra sigmoid.
    z là một số hoặc mảng NumPy.
    Đầu ra nằm từ 0 đến 1, tại z=0 có giá trị 0.5.
    Dùng cho các lớp ẩn của mạng.
    Công thức cần thuộc là 1/(1+exp(-z)).
    """
    return 1 / (1 + np.exp(-z))


def sigmoid_deriv(a):
    """Tính đạo hàm sigmoid từ đầu ra a.
    a đã bằng sigmoid(z).
    Đạo hàm theo z bằng a nhân (1-a).
    Dùng khi truyền lỗi về lớp ẩn.
    Trả mảng có cùng kích thước với a.
    """
    return a * (1 - a)


def softmax(z):
    """Đổi điểm của các lớp thành xác suất.
    Mỗi hàng là một mẫu, mỗi cột là một lớp.
    Trừ điểm lớn nhất trên hàng trước khi lấy mũ.
    Chia cho tổng cùng hàng để các xác suất cộng thành 1.
    Dùng ở lớp đầu ra của mạng phân loại.
    """
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def cross_entropy(Y, p):
    """Tính loss từ nhãn one-hot Y và xác suất dự đoán p.
    Mỗi hàng là một mẫu, mỗi cột là một lớp.
    Y chọn xác suất của lớp đúng trong mỗi mẫu.
    Lấy âm log rồi trung bình theo số mẫu.
    Cộng 1e-9 để tránh log(0), giống cẩm nang.
    """
    return -np.sum(Y * np.log(p + 1e-9)) / len(Y)


class NeuralNetwork:
    """Mạng nhiều lớp với sigmoid ẩn và softmax đầu ra.
    sizes ghi số neuron từng lớp, ví dụ [4,8,6,3].
    W có dạng (số vào, số ra), mỗi mẫu là một hàng X.
    fit nhận nhãn one-hot Y, predict trả chỉ số lớp.
    Đổi số lớp bằng sizes, giữ nguyên vòng forward/backward.
    """

    def __init__(self, sizes, lr=0.1, seed=0):
        """Khởi tạo trọng số nhỏ ngẫu nhiên và bias bằng 0.
        sizes gồm lớp vào, các lớp ẩn và lớp ra.
        lr là tốc độ học.
        seed cho phép chạy lại cùng ví dụ.
        W[i] và b[i] là tham số của lớp i.
        """
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W = [rng.normal(0, 0.1, (sizes[i], sizes[i+1])) for i in range(len(sizes)-1)]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        """Tính xác suất từ dữ liệu đầu vào.
        A[0] là X, A[i+1] là đầu ra lớp i.
        Mỗi lớp tính z = A @ W + b.
        Lớp ẩn dùng sigmoid, lớp cuối dùng softmax.
        Giữ A để dùng trong bước backward.
        """
        self.A = [np.atleast_2d(X)]
        for i in range(len(self.W)):
            z = self.A[-1] @ self.W[i] + self.b[i]
            a = softmax(z) if i == len(self.W)-1 else sigmoid(z)
            self.A.append(a)
        return self.A[-1]

    def backward(self, Y):
        """Tính gradient rồi cập nhật trọng số.
        Y là bảng one-hot có cùng dạng với xác suất đầu ra.
        Delta cuối là p-Y.
        dW và db lấy trung bình trên số mẫu.
        Tính delta qua W cũ trước khi sửa W.
        """
        delta = self.A[-1] - Y
        for i in reversed(range(len(self.W))):
            dW = self.A[i].T @ delta / len(Y)
            db = np.mean(delta, axis=0)
            if i:
                delta = (delta @ self.W[i].T) * sigmoid_deriv(self.A[i])
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def fit(self, X, Y, epochs=500):
        """Huấn luyện bằng cách lặp forward và backward.
        X có mỗi mẫu trên một hàng.
        Y là nhãn one-hot của các mẫu đó.
        Mỗi epoch cập nhật trên toàn bộ tập train.
        Trả mạng đã học để gọi predict.
        """
        for _ in range(epochs):
            self.forward(X)
            self.backward(Y)
        return self

    def predict(self, X):
        """Dự đoán chỉ số lớp cho từng mẫu.
        forward tính xác suất thuộc các lớp.
        argmax chọn cột có xác suất lớn nhất.
        Trả mảng chỉ số 0,1,2,... theo thứ tự mẫu.
        Đổi chỉ số về nhãn chữ trong file ví dụ khi cần.
        """
        return np.argmax(self.forward(X), axis=1)


def gradient_descent(df, x, lr=0.05, steps=1000):
    """Tìm cực tiểu bằng cách đi ngược chiều đạo hàm.
    df là đạo hàm của f, x là điểm bắt đầu.
    Với nhiều biến, df trả vectơ gradient.
    Mỗi vòng cập nhật x = x - lr*df(x).
    Trả điểm sau steps vòng, dùng lr dương phù hợp với bài.
    """
    x = np.array(x, dtype=float)
    for _ in range(steps):
        x -= lr * np.asarray(df(x))
    return x


# VÍ DỤ ÁP DỤNG — chạy python neural_network.py.
if __name__ == "__main__":
    # Bài XOR có 2 đặc trưng và 2 lớp.
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = [0, 1, 1, 0]
    Y = np.eye(2)[y]  # Nhãn one-hot.
    model = NeuralNetwork([2, 4, 2], lr=1, seed=1)  # 2 vào → 4 ẩn → 2 ra.
    model.fit(X, Y, epochs=10000)
    print("Predicted:", model.predict(X))
    print("Loss:", cross_entropy(Y, model.forward(X)))

    # Bài đạo hàm riêng. f(x)=(x-3)², df(x)=2(x-3), điểm đầu x=0.
    x = gradient_descent(lambda x: 2*(x-3), x=0, lr=0.1)
    print("Minimum at x:", x)  # Tiến về 3.
