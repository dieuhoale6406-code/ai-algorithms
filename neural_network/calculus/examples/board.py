"""Đối chiếu một bước trên bảng. Chạy với --symbolic để kiểm tra đẳng thức."""

import argparse
from math import isclose

from neural_network.algorithms.logistic import neuron_step, sigmoid
from neural_network.calculus.derivatives import gradient


def demonstrate(symbolic=False):
    """Minh họa phép cập nhật trọng số và bias từ ảnh bảng.

    Dùng x=2, y=1 và neuron sigmoid ban đầu có w=b=0.
    Tính gradient của loss bình phương rồi so với sai phân hai biến.
    In tham số mới sau một bước học để người đọc đối chiếu.
    Khi symbolic=True, dùng SymPy kiểm tra hai công thức đạo hàm.
    Báo lỗi nếu cách tính đối chiếu cho kết quả khác nhau.
    """
    x, y, w, b = 2.0, 1.0, 0.0, 0.0
    output = sigmoid(w * x + b)
    delta = 2 * (output - y) * output * (1 - output)
    analytic = [delta * x, delta]
    numeric = gradient(lambda p: (sigmoid(p[0] * x + p[1]) - y) ** 2, [w, b])
    print("o =", output, "| loss =", (output - y) ** 2)
    print("Gradient [w,b]:", analytic, "| sai phân:", numeric)
    if not all(isclose(a, n, abs_tol=1e-8) for a, n in zip(analytic, numeric)):
        raise ArithmeticError("Hai kết quả lệch nhau")
    print("w,b mới:", neuron_step([x], y, [w], b, 0.1))
    if symbolic:
        import sympy as sp

        w, b, x, y = sp.symbols("w b x y", real=True)
        o = 1 / (1 + sp.exp(-(w * x + b)))
        loss = (o - y) ** 2
        delta = 2 * (o - y) * o * (1 - o)
        for v, expected in [(w, delta * x), (b, delta)]:
            diff = sp.simplify(sp.diff(loss, v) - expected)
            print(f"dE/d{v}: chênh lệch hai biểu thức =", diff)
            if diff != 0:
                raise ArithmeticError("Biểu thức chưa khớp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbolic", action="store_true")
    demonstrate(parser.parse_args().symbolic)
