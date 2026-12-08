"""K-Means và bước cập nhật tâm dùng chung với K-Medians."""

from random import Random

import numpy as np

from data_tools import numeric_matrix


def squared_distance(a, b):
    """Tính khoảng cách Euclid bình phương.
    Hai điểm phải có cùng số đặc trưng.
    a cũng có thể là bảng gồm nhiều điểm.
    Bình phương hiệu rồi cộng theo trục đặc trưng.
    Trả một chi phí cho mỗi điểm.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("Hai điểm phải cùng số chiều")
    return np.sum((a - b) ** 2, axis=-1)


def kmeans(X, k, *, initial=None, seed=0, max_iter=100, trace=False,
           distance=squared_distance, center=np.mean):
    """Gán điểm vào tâm gần nhất, rồi lấy trung bình từng cụm.
    X chứa một điểm mỗi hàng, initial có thể chứa k tâm đề cho.
    Cụm rỗng giữ tâm cũ. Hòa khoảng cách thì chọn tâm đầu tiên.
    Dừng khi nhãn ổn định hoặc đã cập nhật tâm max_iter lần.
    Trả nhãn cuối, tâm cuối và chi phí sau mỗi lần cập nhật.
    """
    X = numeric_matrix(X)
    points = list(dict.fromkeys(map(tuple, X)))
    if not 1 <= k <= len(points) or max_iter < 1:
        raise ValueError("Cần 1 <= k <= số điểm phân biệt và max_iter >= 1")
    C = numeric_matrix(Random(seed).sample(points, k) if initial is None else initial).copy()
    if C.shape != (k, X.shape[1]):
        raise ValueError("Tâm ban đầu phải có kích thước k × số đặc trưng")

    labels = np.column_stack([distance(X, c) for c in C]).argmin(axis=1)
    history = []
    for _ in range(max_iter):
        for j in range(k):
            group = X[labels == j]
            if len(group):
                C[j] = center(group, axis=0)
        costs = np.column_stack([distance(X, c) for c in C])
        new = costs.argmin(axis=1)
        history.append(float(costs.min(axis=1).sum()))
        if trace:
            print(f"Vòng {len(history)} | tâm: {C.tolist()} | nhãn: {new.tolist()} | J: {history[-1]}")
        if np.array_equal(new, labels):
            break
        labels = new
    return labels.tolist(), C.tolist(), history


def partition(X, k, distance, center, *, vectorized=False, **options):
    """Dùng vòng lặp K-Means với cặp hàm khoảng cách và cập nhật do người gọi chọn.
    Với vectorized=True, distance nhận toàn bảng X và một tâm.
    center khi đó tính theo cột bằng axis=0.
    Với hàm đo hai điểm, áp dụng lần lượt hàm đó cho mỗi hàng.
    Các tùy chọn và ba giá trị trả về giống kmeans.
    """
    if vectorized:
        return kmeans(X, k, distance=distance, center=center, **options)
    metric = np.vectorize(distance, signature="(d),(d)->()", otypes=[float])
    return kmeans(X, k, distance=metric,
                  center=lambda group, axis: np.apply_along_axis(center, axis, group), **options)
