from math import exp, log

import numpy as np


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
