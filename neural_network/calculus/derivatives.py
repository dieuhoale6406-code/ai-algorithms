"""Sai phân trung tâm dùng để kiểm tra đạo hàm tại một điểm."""


def derivative(f, x, h=1e-5):
    if h <= 0:
        raise ValueError("h phải dương")
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient(f, point, h=1e-5):
    result = []
    for j, x in enumerate(point):

        def along_axis(value, index=j):
            other = list(point)
            other[index] = value
            return f(other)

        result.append(derivative(along_axis, x, h))
    return result
