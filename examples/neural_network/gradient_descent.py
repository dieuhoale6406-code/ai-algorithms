from math import exp, log

import numpy as np

from neural_network import gradient_descent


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
    print("GD:", gradient_descent(df, 0, lr=.005), "Exact:", log(4)/3)
    print("Two variables:", gradient_descent(lambda p: [2*(p[0]-2), 2*(p[1]+1)], [0,0]))
