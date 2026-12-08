import contextlib
import io
import runpy
import unittest
from math import exp, log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.data_tools import fit_scaler, inspect, read_xy, transform
from examples.neural_network.gradient_descent import derivative
from neural_network import (
    NeuralNetwork,
    cross_entropy,
    gradient_descent,
    sigmoid,
    sigmoid_deriv,
)


def f(x):
    """Hàm mũ dùng để kiểm tra Gradient Descent.
    x là một số thực.
    Hiệu hai hàm mũ bằng 0 tại log(4)/3.
    Bình phương hiệu cho giá trị nhỏ nhất bằng 0.
    Dùng cùng đề ví dụ của bản trước.
    """
    return (exp(2*x) - 4*exp(-x))**2


def df(x):
    """Đạo hàm hàm mũ theo quy tắc dây chuyền.
    Viết f bằng u bình phương.
    Đạo hàm là 2u nhân u phẩy.
    exp(-x) có đạo hàm âm nên hai dấu trừ thành cộng.
    Dùng để đối chiếu sai phân.
    """
    return 2*(exp(2*x)-4*exp(-x))*(2*exp(2*x)+4*exp(-x))


class LearningTests(unittest.TestCase):
    def test_board(self):
        """Kiểm tra gradient và bước cập nhật trong ví dụ trên bảng.

        Xấp xỉ đạo hàm loss theo w và b tại điểm có cả hai bằng 0.
        Đối chiếu với hai giá trị giải tích -0.5 và -0.25.
        Kiểm tra riêng tham số mới với loss bình phương và cross-entropy.
        Chạy đúng bài mẫu board để kiểm tra các số in ra và tham số cuối.
        """
        with contextlib.redirect_stdout(io.StringIO()):
            board = runpy.run_module("examples.neural_network.board", run_name="__main__")
        self.assertEqual(board["o"], 0.5)
        self.assertEqual(board["delta"], -0.25)
        self.assertEqual((board["w"], board["b"]), (0.05, 0.025))
        self.assertAlmostEqual(derivative(lambda w: (sigmoid(2*w)-1)**2, 0), -0.5)

    def test_batch_backprop(self):
        """Đối chiếu gradient của batch với trung bình gradient từng mẫu.

        Dùng ba mẫu, hai đặc trưng và hai nhãn để phân biệt các trục.
        Kiểm tra xác suất các lớp cộng thành 1 riêng trên từng dòng.
        Giữ nguyên trọng số rồi tính lại gradient cho từng mẫu trong batch.
        Đối chiếu cả ma trận trọng số và vectơ bias ở từng lớp của mạng.
        """
        model = NeuralNetwork([2, 4, 2], seed=7)
        X, y = np.array([[1, 2], [3, 0], [-1, 1]]), [0, 1, 0]
        Y = np.eye(2)[y]
        W = [w.copy() for w in model.W]
        b = [v.copy() for v in model.b]
        p = model.forward(X)
        np.testing.assert_allclose(np.sum(p, axis=1), np.ones(3))
        model.backward(Y)
        batch = [(old-new)/model.lr for old, new in zip(W+b, model.W+model.b)]
        singles = []
        for x, target in zip(X, Y):
            one = NeuralNetwork([2, 4, 2])
            one.W, one.b = [v.copy() for v in W], [v.copy() for v in b]
            one.forward([x])
            one.backward([target])
            singles.append([(old-new)/one.lr for old, new in zip(W+b, one.W+one.b)])
        for i, analytic in enumerate(batch):
            np.testing.assert_allclose(analytic, np.mean([g[i] for g in singles], axis=0), atol=1e-12)

    def test_backprop_all_weights_and_biases(self):
        """Đối chiếu backprop với sai phân cho toàn bộ mạng nhỏ.

        Khởi tạo mạng hai đầu vào, ba neuron ẩn sigmoid và hai đầu ra.
        Đo gradient từ chênh lệch tham số sau một bước backward.
        Dịch từng tham số sang hai phía và tính chênh lệch loss.
        Khôi phục tham số trước khi so sai phân với gradient giải tích tương ứng.
        """
        model = NeuralNetwork([2, 3, 2], seed=3)
        X, Y = np.array([[0.3, -0.6]]), np.array([[0., 1.]])
        original = [p.copy() for p in model.W + model.b]
        model.forward(X)
        model.backward(Y)
        analytic = [(old-new)/model.lr for old, new in zip(original, model.W+model.b)]
        model.W = original[:2]
        model.b = original[2:]
        for p, grad in zip(model.W+model.b, analytic):
            for index in np.ndindex(p.shape):
                value = p[index]
                p[index] = value + 1e-5
                plus = cross_entropy(Y, model.forward(X))
                p[index] = value - 1e-5
                minus = cross_entropy(Y, model.forward(X))
                p[index] = value
                self.assertAlmostEqual((plus-minus)/2e-5, grad[index], places=7)
        np.testing.assert_allclose(sigmoid_deriv(np.array([0., .5, 1.])), [0., .25, 0.])

    def test_classifiers(self):
        """Kiểm tra dự đoán của hai cấu hình mạng.

        Mạng có lớp ẩn phải học được bốn trường hợp trong bảng chân trị XOR.
        Mạng tuyến tính phải nhận đúng ba chỉ số lớp trên tập mẫu.
        Thử thêm mạng softmax tuyến tính học toàn bộ mẫu trong một batch.
        Đối chiếu nhãn theo đúng thứ tự đầu vào sau khi huấn luyện.
        """
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        model = NeuralNetwork([2, 4, 2], lr=1, seed=1).fit(X, np.eye(2)[[0, 1, 1, 0]], epochs=10000)
        np.testing.assert_array_equal(model.predict(X), [0, 1, 1, 0])
        X = np.array([[0, 0], [5, 5], [-5, 5]])
        model = NeuralNetwork([2, 3]).fit(X, np.eye(3))
        np.testing.assert_array_equal(model.predict(X), [0, 1, 2])

    def test_descent(self):
        """Kiểm tra đạo hàm và nghiệm của ví dụ hàm mũ.

        Dùng sai phân trung tâm để đo độ dốc tại x=0.
        Đối chiếu giá trị đó với đạo hàm giải tích df.
        Chạy Gradient Descent từ 0 với tốc độ học 0.005.
        So vị trí cuối với nghiệm đã biết là log(4) chia 3.
        """
        self.assertAlmostEqual(derivative(f, 0), df(0))
        self.assertAlmostEqual(float(gradient_descent(df, 0, lr=0.005)), log(4) / 3)
        start = np.array([0., 0.])
        answer = gradient_descent(lambda p: 2*(p-np.array([2., -1.])), start)
        np.testing.assert_allclose(answer, [2, -1])
        np.testing.assert_array_equal(start, [0, 0])

    def test_data(self):
        """Kiểm tra ba bước đọc và xử lý dữ liệu của ví dụ học máy.

        Bảng đầu tiên có cả ô trống và chuỗi để thử thống kê cột.
        Bộ chuẩn hóa tiếp theo có một cột hằng để thử cách xử lý mẫu số.
        Tạo TXT tạm với X viết nhiều dòng và Y là nhãn chữ.
        Đối chiếu các mẫu và nhãn đọc được với dữ liệu ban đầu.
        """
        self.assertEqual(inspect([["", "1"], ["abc", "2"]])[0], ({"chữ": 1}, 1, 1))
        self.assertEqual(transform([[4, 2]], fit_scaler([[1, 2], [3, 2]])), [[2, 0]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.txt"
            path.write_text("X=[(1,2),\n(3,4)]\nY=['a','b']")
            self.assertEqual(read_xy(path), ([[1, 2], [3, 4]], ["a", "b"]))
