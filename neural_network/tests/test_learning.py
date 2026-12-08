import unittest
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_tools import fit_scaler, read_xy, transform
from inspect_data import inspect
from neural_network.algorithms.logistic import (
    binary_loss,
    neuron_step,
    one_vs_rest,
    predict_ovr,
    sigmoid,
)
from neural_network.algorithms.mlp import (
    backward,
    cross_entropy,
    fit,
    forward,
    initialize,
    predict,
)
from neural_network.calculus.derivatives import derivative, gradient
from neural_network.calculus.examples.exam import df, f
from neural_network.calculus.gradient_descent import minimize_1d


class LearningTests(unittest.TestCase):
    def test_board(self):
        """Kiểm tra gradient và bước cập nhật trong ví dụ trên bảng.

        Xấp xỉ đạo hàm loss theo w và b tại điểm có cả hai bằng 0.
        Đối chiếu với hai giá trị giải tích -0.5 và -0.25.
        Kiểm tra riêng tham số mới với loss bình phương và cross-entropy.
        Thử thêm một logit âm lớn để kiểm tra độ ổn định của binary_loss.
        """
        grad = gradient(lambda p: (sigmoid(2 * p[0] + p[1]) - 1) ** 2, [0, 0])
        self.assertAlmostEqual(grad[0], -0.5)
        self.assertAlmostEqual(grad[1], -0.25)
        self.assertEqual(neuron_step([2], 1, [0], 0, 0.1), ([0.05], 0.025))
        self.assertEqual(neuron_step([2], 1, [0], 0, 0.1, "bce"), ([0.1], 0.05))
        self.assertEqual(binary_loss(-1000, 1), 1000)
        self.assertGreater(binary_loss(50, 1), 0)

    def test_batch_backprop(self):
        """Đối chiếu gradient của batch với trung bình gradient từng mẫu.

        Dùng ba mẫu, hai đặc trưng và hai nhãn để phân biệt các trục.
        Kiểm tra xác suất các lớp cộng thành 1 riêng trên từng dòng.
        Giữ nguyên trọng số rồi tính lại gradient cho từng mẫu trong batch.
        Đối chiếu cả ma trận trọng số và vectơ bias ở từng lớp của mạng.
        """
        layers = initialize([2, 4, 2], seed=7)
        X, y = np.array([[1, 2], [3, 0], [-1, 1]]), [0, 1, 0]
        activations, _ = forward(layers, X)
        np.testing.assert_allclose(activations[-1].sum(axis=1), np.ones(3))
        batch = backward(layers, activations, y)
        single = [backward(layers, forward(layers, x)[0], t) for x, t in zip(X, y)]
        for i, (dw, db) in enumerate(batch):
            np.testing.assert_allclose(dw, np.mean([g[i][0] for g in single], axis=0))
            np.testing.assert_allclose(db, np.mean([g[i][1] for g in single], axis=0))

    def test_backprop_all_weights_and_biases(self):
        """Đối chiếu backprop với sai phân cho toàn bộ mạng nhỏ.

        Khởi tạo mạng hai đầu vào, ba neuron ẩn và hai đầu ra với seed cố định.
        Tính gradient giải tích qua forward và backward trên cùng một mẫu.
        Dịch từng tham số sang hai phía và tính chênh lệch loss.
        Khôi phục tham số trước khi so sai phân với gradient giải tích tương ứng.
        """
        layers = initialize([2, 3, 2], seed=3)
        x, target = [0.3, -0.6], 1

        def loss():
            """Tính lại loss của mẫu kiểm tra với các tham số hiện tại.

            Hàm dùng chung layers, x và target của bài kiểm thử bên ngoài.
            Truyền x qua mạng để lấy logits ứng với tham số vừa được dịch.
            Tính cross-entropy theo đúng chỉ số lớp thật của mẫu.
            Trả một số để phép sai phân so sánh hai lần dịch tham số.
            """
            return cross_entropy(forward(layers, x)[1], target)

        grads = backward(layers, forward(layers, x)[0], target)
        for (w, b), (dw, db) in zip(layers, grads):
            for vec, analytic in [*zip(w, dw), (b, db)]:
                for j, g in enumerate(analytic):
                    original = vec[j]
                    vec[j] = original + 1e-5
                    plus = loss()
                    vec[j] = original - 1e-5
                    minus = loss()
                    vec[j] = original
                    self.assertAlmostEqual((plus - minus) / 2e-5, g, places=7)

    def test_classifiers(self):
        """Kiểm tra dự đoán của ba cấu hình phân loại.

        Mạng có lớp ẩn phải học được bốn trường hợp trong bảng chân trị XOR.
        Mô hình một-chọi-còn-lại phải nhận đúng ba nhãn chữ trên tập mẫu.
        Thử thêm mạng softmax tuyến tính với toàn bộ mẫu trong một batch.
        Đối chiếu nhãn theo thứ tự đầu vào sau khi huấn luyện với momentum.
        """
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        model = fit(X, [0, 1, 1, 0], hidden=(4,), epochs=500, seed=1)
        self.assertEqual(predict(model, X), [0, 1, 1, 0])
        X = [[0, 0], [5, 5], [-5, 5]]
        labels = ["a", "b", "c"]
        ovr = one_vs_rest(X, labels)
        self.assertEqual([predict_ovr(x, ovr) for x in X], labels)
        model = fit(X, labels, hidden=(), batch_size=3, momentum=0.5)
        self.assertEqual(predict(model, X), labels)

    def test_descent(self):
        """Kiểm tra đạo hàm và nghiệm của ví dụ hàm mũ.

        Dùng sai phân trung tâm để đo độ dốc tại x=0.
        Đối chiếu giá trị đó với đạo hàm giải tích df.
        Chạy Gradient Descent từ 0 với tốc độ học 0.005.
        So vị trí cuối với nghiệm đã biết là log(4) chia 3.
        """
        self.assertAlmostEqual(derivative(f, 0), df(0))
        self.assertAlmostEqual(minimize_1d(df, 0, rate=0.005), log(4) / 3)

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
