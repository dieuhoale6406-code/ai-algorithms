"""Sai phân trung tâm dùng để kiểm tra đạo hàm tại một điểm."""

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
