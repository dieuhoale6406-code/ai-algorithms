"""Đánh giá có nhãn và không nhãn."""

from collections import Counter, defaultdict
from collections.abc import Hashable

from kmeans.algorithms.kmeans import kmeans


def elbow(X, k_values, runs=5, algorithm=kmeans):
    """Lập bảng chi phí phân cụm để khảo sát số cụm k.

    Với mỗi k được yêu cầu, chạy thuật toán nhiều lần với seed khác nhau.
    Mỗi lần chạy cung cấp lịch sử hàm mục tiêu của chính thuật toán đó.
    Chọn chi phí cuối nhỏ nhất trong các lần khởi tạo cho cùng k.
    Trả các cặp (k, chi phí) để tìm vùng mà mức giảm bắt đầu chậm lại.
    """
    if runs < 1:
        raise ValueError("runs phải >= 1")
    table = []
    for k in k_values:
        costs = []
        for seed in range(runs):
            _, _, history = algorithm(X, k, seed=seed)
            costs.append(history[-1])
        table.append((k, min(costs)))
    return table


def purity(labels, truth):
    """Đo mức độ thuần nhất của cụm bằng các nhãn thật.

    Ghép từng mã cụm với nhãn thật của cùng một mẫu.
    Trong mỗi cụm, đếm số mẫu thuộc lớp xuất hiện nhiều nhất.
    Cộng các số đếm này và chia cho tổng số mẫu để được purity.
    Việc đổi tên cụm giữ nguyên kết quả, nhiều cụm có thể cùng đại diện một lớp.
    """
    groups: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    for cluster, actual in zip(labels, truth, strict=True):
        groups[cluster][actual] += 1
    if not groups:
        raise ValueError("Cần ít nhất một nhãn")
    return sum(max(group.values()) for group in groups.values()) / len(labels)
