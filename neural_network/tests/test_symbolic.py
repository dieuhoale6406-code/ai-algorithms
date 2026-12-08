import unittest
from importlib.util import find_spec

from neural_network.calculus.symbolic import differentiate


@unittest.skipUnless(find_spec("sympy"), "SymPy là phần cài thêm")
class SymbolicTests(unittest.TestCase):
    def test_two_variables(self):
        """Kiểm tra công cụ đạo hàm riêng theo hai biến.

        Dùng biểu thức có cả tích x bình phương nhân y và hàm sin của y.
        Tính đạo hàm riêng lần lượt theo x và y.
        Trừ từng kết quả khỏi công thức giải tích tương ứng.
        Hai hiệu phải rút gọn về 0 khi SymPy được cài đặt.
        """
        import sympy as sp

        x, y = sp.symbols("x y", real=True)
        grads = differentiate("x^2*y + sin(y)", ["x", "y"])
        self.assertEqual(sp.simplify(grads["x"] - 2 * x * y), 0)
        self.assertEqual(sp.simplify(grads["y"] - x**2 - sp.cos(y)), 0)

    def test_exam(self):
        """Đối chiếu đạo hàm ký hiệu với bài tập hàm mũ.

        Tạo biến thực x và công thức kỳ vọng từ quy tắc dây chuyền.
        Truyền biểu thức bình phương ở dạng chuỗi cho differentiate.
        Lấy kết quả theo x và rút gọn hiệu với đạo hàm kỳ vọng.
        Kiểm tra hiệu bằng 0 dù hai công thức có thể hiển thị khác nhau.
        """
        import sympy as sp

        x = sp.Symbol("x", real=True)
        expected = (
            2 * (sp.exp(2 * x) - 4 * sp.exp(-x)) * (2 * sp.exp(2 * x) + 4 * sp.exp(-x))
        )
        result = differentiate("(exp(2*x)-4*exp(-x))**2", ["x"])
        self.assertEqual(sp.simplify(result["x"] - expected), 0)
