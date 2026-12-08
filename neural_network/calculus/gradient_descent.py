"""Gradient Descent với đạo hàm do người dùng cung cấp."""

import numpy as np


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
