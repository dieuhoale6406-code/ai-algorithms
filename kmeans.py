"""Phân cụm. Chạy thử bằng python kmeans.py."""


from collections import Counter, defaultdict
from collections.abc import Hashable
from itertools import combinations
from random import Random

import numpy as np


def numeric_matrix(rows):
    """Đưa các mẫu về ma trận float có dạng (số mẫu, số đặc trưng).

    Mỗi dòng phải có cùng số phần tử và ít nhất một cột.
    Chấp nhận mảng NumPy, bảng số và bộ sinh các dòng.
    Kiểm tra NaN và vô cực trước khi đưa dữ liệu vào thuật toán.
    Trả ma trận hai chiều; các hàm học chỉ đọc ma trận đầu vào.
    """
    if not isinstance(rows, np.ndarray):
        rows = [list(row) for row in rows]
    X = np.asarray(rows, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Cần bảng số hai chiều, khác rỗng và hữu hạn")
    return X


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
    C = initial_centers(X, k, initial, seed)
    if max_iter < 1:
        raise ValueError("max_iter phải >= 1")
    labels = np.argmin([distance(X, c) for c in C], axis=0)
    history = []
    for _ in range(max_iter):
        for j in range(k):
            group = X[labels == j]
            if len(group):
                C[j] = center(group, axis=0)
        costs = np.array([distance(X, c) for c in C])  # Một hàng cho mỗi tâm.
        old = labels
        labels = np.argmin(costs, axis=0)
        history.append(float(np.sum(np.min(costs, axis=0))))
        if trace:
            print(f"Vòng {len(history)} | tâm: {C.tolist()} | nhãn: {labels.tolist()} | J: {history[-1]}")
        if np.array_equal(labels, old):
            break
    return labels.tolist(), C.tolist(), history


def initial_centers(X, k, initial, seed):
    """Lấy k tâm ban đầu cho bảng số X.
    Nếu đề cho tâm, dùng đúng thứ tự trong initial.
    Nếu đề chỉ cho k, chọn ngẫu nhiên k điểm khác nhau.
    Mỗi tâm phải có cùng số tọa độ với một dòng X.
    Sao chép các tâm để có thể cập nhật trong vòng lặp.
    """
    points = list(dict.fromkeys(map(tuple, X)))
    if not 1 <= k <= len(points):
        raise ValueError("k phải từ 1 đến số điểm phân biệt")
    if initial is None:
        initial = Random(seed).sample(points, k)
    C = numeric_matrix(initial)
    if C.shape != (k, X.shape[1]):
        raise ValueError("Tâm ban đầu phải có kích thước k × số đặc trưng")
    return C.copy()


def partition(X, k, distance, center, *, vectorized=False, **options):
    """Dùng vòng lặp K-Means với cặp hàm khoảng cách và cập nhật do người gọi chọn.
    Với vectorized=True, distance nhận toàn bảng X và một tâm.
    center khi đó tính theo cột bằng axis=0.
    Với hàm đo hai điểm, áp dụng lần lượt hàm đó cho mỗi hàng.
    Các tùy chọn và ba giá trị trả về giống kmeans.
    """
    if vectorized:
        return kmeans(X, k, distance=distance, center=center, **options)
    return kmeans(X, k, **options,
                  distance=lambda rows, c: [distance(x, c) for x in rows],
                  center=lambda group, axis: [center(col) for col in group.T])


def manhattan(a, b):
    """Tính khoảng cách Manhattan giữa hai vectơ cùng chiều.

    Ghép từng tọa độ của a với tọa độ tương ứng của b.
    Lấy trị tuyệt đối của từng hiệu để tránh triệt tiêu các chiều.
    Cộng các độ lệch thành khoảng cách L1 của hai điểm.
    Ví dụ, chênh lệch 3 và 4 theo hai trục cho khoảng cách 7.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("Hai điểm phải cùng số chiều")
    return np.sum(np.abs(a - b), axis=-1)


def kmedians(X, k, **options):
    """Chia X thành k cụm để giảm tổng khoảng cách Manhattan.

    Dùng mỗi hàng của X như một điểm trong không gian đặc trưng.
    Gán điểm cho tâm có khoảng cách L1 nhỏ nhất.
    Dùng trung vị của từng cột làm tọa độ tâm ở vòng kế tiếp.
    Trả nhãn, tâm và lịch sử tổng khoảng cách L1 qua các vòng.
    """
    return kmeans(X, k, distance=manhattan, center=np.median, **options)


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


def enumerate_splits(points):
    """Liệt kê các cách chia một tập điểm nhỏ thành hai nhóm không rỗng.

    Giữ điểm đầu ở nhóm thứ nhất để hai nhóm đổi tên chỉ tính một lần.
    Chọn các điểm đi cùng nó bằng cách duyệt các tổ hợp chỉ số.
    Với mỗi cách chia, tính tâm trung bình và tổng bình phương khoảng cách.
    Trả danh sách (chi phí, hai nhóm) để so với nghiệm K-Means.
    """
    splits = []
    for size in range(len(points) - 1):
        for rest in combinations(range(1, len(points)), size):
            ids = {0, *rest}
            groups = (
                [p for i, p in enumerate(points) if i in ids],
                [p for i, p in enumerate(points) if i not in ids],
            )
            cost = 0.0
            for group in groups:
                X = np.asarray(group, dtype=float)
                cost += float(((X - X.mean(axis=0)) ** 2).sum())
            splits.append((cost, groups))
    return splits


if __name__ == "__main__":
    X = [[0,1], [0,3], [5,0], [5,2]]
    for algorithm in (kmeans, kmedians):
        print(algorithm.__name__, algorithm(X, 2, initial=[X[0],X[2]]))
    print("Elbow:", elbow(X, [1,2,3]))
