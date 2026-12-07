from math import exp, log

from neural_network.calculus.derivatives import derivative
from neural_network.calculus.gradient_descent import minimize, minimize_1d


def f(x):
    return (exp(2 * x) - 4 * exp(-x)) ** 2


def df(x):
    return 2 * (exp(2 * x) - 4 * exp(-x)) * (2 * exp(2 * x) + 4 * exp(-x))


if __name__ == "__main__":
    x = minimize_1d(df, 0.0, rate=0.005)
    print("f'(0):", df(0), "| sai phân:", derivative(f, 0))
    print("x:", x, "| giá trị hàm:", f(x), "| nghiệm đối chiếu:", log(4) / 3)
    print("Hai biến:", minimize(lambda p: [2 * (p[0] - 2), 2 * (p[1] + 1)], [0, 0]))
