"""Gán điểm vào tâm gần nhất rồi cập nhật từng tâm."""

from random import Random

import numpy as np

from data_tools import numeric_matrix


def squared_distance(a, b):
    """Tính bình phương khoảng cách Euclid giữa hai điểm.

    a và b là hai vectơ số có cùng số chiều.
    Trừ hai vectơ rồi bình phương các độ lệch theo tọa độ.
    Cộng trên trục cuối để cũng có thể tính cả bảng điểm với một tâm.
    Ví dụ, độ lệch (3, 4) cho chi phí 25 trong hàm mục tiêu K-Means.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("Hai điểm phải cùng số chiều")
    return np.sum((a - b) ** 2, axis=-1)


def partition(
    X,
    k,
    distance,
    center,
    *,
    initial=None,
    seed=0,
    max_iter=100,
    trace=False,
    vectorized=False,
):
    """Lặp hai bước gán cụm và cập nhật tâm trên bảng số X.

    Chọn k tâm từ dữ liệu theo seed hoặc dùng các tâm trong initial.
    Với nhãn hiện tại, áp dụng center cho từng cột trong từng cụm.
    Giữ tâm cũ cho cụm rỗng, rồi dùng distance để gán lại các điểm.
    Ghi chi phí mỗi vòng và dừng khi nhãn ổn định hoặc hết max_iter.
    Trả (nhãn, tâm, lịch sử chi phí). Bật trace để theo dõi từng vòng.
    """
    X = numeric_matrix(X)
    unique = list(dict.fromkeys(map(tuple, X)))
    if not 1 <= k <= len(unique) or max_iter < 1:
        raise ValueError("Cần 1 <= k <= số điểm phân biệt và max_iter >= 1")
    centers = numeric_matrix(
        initial if initial is not None else Random(seed).sample(unique, k)
    ).copy()
    if centers.shape != (k, X.shape[1]):
        raise ValueError("Tâm ban đầu phải có kích thước k × số đặc trưng")

    def assign():
        """Tìm tâm gần nhất và chi phí của từng mẫu.

        Mỗi cột của bảng chi phí ứng với một tâm.
        Hàm đo NumPy tính cả cột cùng lúc; hàm đo tùy chỉnh có thể nhận từng điểm.
        argmin theo hàng lấy tâm đầu tiên khi có nhiều tâm cùng khoảng cách.
        Trả nhãn từng mẫu và tổng chi phí đến những tâm vừa chọn.
        """
        if vectorized:
            costs = np.column_stack([distance(X, c) for c in centers])
        else:
            costs = np.array([[distance(x, c) for c in centers] for x in X])
        labels = costs.argmin(axis=1)
        return labels, float(costs[np.arange(len(X)), labels].sum())

    labels, _ = assign()
    history = []
    for step in range(max_iter):
        for j in range(k):
            group = X[labels == j]
            if len(group):
                centers[j] = (
                    center(group, axis=0)
                    if vectorized
                    else np.apply_along_axis(center, 0, group)
                )
        new_labels, cost = assign()
        history.append(cost)
        if trace:
            print(
                "Vòng",
                step + 1,
                "| tâm:",
                centers.tolist(),
                "| nhãn:",
                new_labels.tolist(),
                "| J:",
                cost,
            )
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels.tolist(), centers.tolist(), history


def kmeans(X, k, **options):
    """Phân cụm bằng K-Means với hàm mục tiêu tổng bình phương Euclid.

    X là bảng số, k là số cụm muốn tìm.
    Gán điểm theo bình phương khoảng cách tới tâm.
    Cập nhật tâm bằng trung bình cộng từng chiều của các điểm trong cụm.
    Chuyển tùy chọn khởi tạo và dừng cho partition, trả nhãn, tâm và chi phí.
    """
    return partition(X, k, squared_distance, np.mean, vectorized=True, **options)
