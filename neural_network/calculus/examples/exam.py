from math import exp, log

from neural_network.calculus.derivatives import derivative
from neural_network.calculus.gradient_descent import minimize, minimize_1d


def f(x):
    """Tính giá trị hàm mục tiêu của bài tập hàm mũ.

    x là vị trí muốn đánh giá trên trục số.
    Tính hiệu giữa exp(2x) và bốn lần exp(-x).
    Bình phương hiệu nên kết quả luôn không âm trong miền tính được.
    Dùng giá trị này để kiểm tra nghiệm do Gradient Descent tìm ra.
    """
    return (exp(2 * x) - 4 * exp(-x)) ** 2


def df(x):
    """Tính đạo hàm giải tích của hàm f trong cùng bài tập.

    Đặt u bằng exp(2x) trừ bốn lần exp(-x).
    Đạo hàm của u là 2exp(2x) cộng 4exp(-x).
    Theo quy tắc dây chuyền, đạo hàm của u bình phương bằng 2u nhân u'.
    Trả độ dốc tại x làm đầu vào cho một bước Gradient Descent.
    """
    return 2 * (exp(2 * x) - 4 * exp(-x)) * (2 * exp(2 * x) + 4 * exp(-x))


if __name__ == "__main__":
    x = minimize_1d(df, 0.0, rate=0.005)
    print("f'(0):", df(0), "| sai phân:", derivative(f, 0))
    print("x:", x, "| giá trị hàm:", f(x), "| nghiệm đối chiếu:", log(4) / 3)
    print("Hai biến:", minimize(lambda p: [2 * (p[0] - 2), 2 * (p[1] + 1)], [0, 0]))
