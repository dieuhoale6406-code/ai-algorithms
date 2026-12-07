"""Gradient Descent với đạo hàm do người dùng cung cấp."""

from math import hypot, isfinite


def minimize(grad, point, rate=0.05, steps=1000, tol=1e-8):
    if rate <= 0 or steps < 0 or tol < 0 or not point:
        raise ValueError("Kiểm tra điểm đầu, rate, steps và tol")
    point = list(point)
    for _ in range(steps):
        slope = list(grad(point))
        if len(slope) != len(point) or not all(map(isfinite, slope)):
            raise ValueError("Gradient sai kích thước hoặc không hữu hạn")
        if hypot(*slope) <= tol:
            break
        point = [x - rate * dx for x, dx in zip(point, slope)]
    return point


def minimize_1d(df, x, **options):
    return minimize(lambda p: [df(p[0])], [x], **options)[0]
