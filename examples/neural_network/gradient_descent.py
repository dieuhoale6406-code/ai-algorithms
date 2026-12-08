from math import exp, log

from neural_network import derivative, minimize, minimize_1d


def f(x):
    """Tính hàm mục tiêu của bài đạo hàm hàm mũ.
    Đặt u = exp(2x) - 4exp(-x).
    Giá trị f là u bình phương.
    Nghiệm u bằng 0 đạt cực tiểu bằng 0.
    Dùng để đối chiếu đạo hàm và nghiệm GD.
    """
    return (exp(2*x)-4*exp(-x))**2

def df(x):
    """Đạo hàm theo quy tắc dây chuyền.
    f bằng u bình phương nên f phẩy bằng 2u nhân u phẩy.
    u phẩy bằng 2exp(2x) cộng 4exp(-x).
    Dấu cộng đến từ hai dấu trừ khi lấy đạo hàm exp(-x).
    Trả độ dốc cho bước Gradient Descent.
    """
    return 2*(exp(2*x)-4*exp(-x))*(2*exp(2*x)+4*exp(-x))

if __name__ == "__main__":
    print("Derivative:", df(0), "Finite difference:", derivative(f, 0))
    print("GD:", minimize_1d(df, 0, rate=.005), "Exact:", log(4)/3)
    print("Two variables:", minimize(lambda p: [2*(p[0]-2), 2*(p[1]+1)], [0,0]))
