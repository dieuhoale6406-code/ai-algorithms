"""Học vòng lặp kmeans một lần. K-Medians đổi khoảng cách và mean thành median."""
from random import Random

import numpy as np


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
    return np.sum((a - b) ** 2, axis=-1)  # K-Medians: np.sum(np.abs(a-b), axis=-1)


def kmeans(X, k, *, initial=None, seed=0, max_iter=100, trace=False,
           distance=squared_distance, center=np.mean):
    """Khung chung cho K-Means và K-Medians, chỉ học một vòng lặp.
    K-Means dùng distance=squared_distance và center=np.mean.
    K-Medians dùng distance=manhattan và center=np.median.
    X chứa một điểm mỗi hàng, initial có thể chứa k tâm đề cho.
    Cụm rỗng giữ tâm cũ. Hòa khoảng cách thì chọn tâm đầu tiên.
    Dừng khi nhãn ổn định hoặc đã cập nhật tâm max_iter lần.
    Trả nhãn cuối, tâm cuối và chi phí sau mỗi lần cập nhật.
    """
    X = numeric_matrix(X)
    C = initial_centers(X, k, initial, seed)
    if max_iter < 1:
        raise ValueError("max_iter phải >= 1")
    # 1. Gán cụm theo tâm ban đầu.
    labels = np.argmin([distance(X, c) for c in C], axis=0)
    history = []
    for _ in range(max_iter):
        # 2. Cập nhật tâm. K-Means dùng np.mean, K-Medians dùng np.median.
        for j in range(k):
            group = X[labels == j]
            if len(group):
                C[j] = center(group, axis=0)
        # 3. Gán lại, ghi chi phí và kiểm tra nhãn có đổi hay không.
        costs = np.array([distance(X, c) for c in C])  # Dạng (k, số điểm).
        new_labels = np.argmin(costs, axis=0)
        history.append(float(np.sum(np.min(costs, axis=0))))
        if trace:
            print(f"Vòng {len(history)} | tâm: {C.tolist()} | nhãn: {new_labels.tolist()} | J: {history[-1]}")
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels.tolist(), C.tolist(), history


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
    """K-Medians gọi lại đúng vòng lặp của kmeans.
    Chỉ đổi distance sang manhattan và center sang np.median.
    Khi viết giấy, chép khung kmeans và thay hai chỗ này.
    initial, max_iter và các tùy chọn khác dùng như K-Means.
    Trả nhãn, tâm và tổng chi phí L1 sau mỗi lần cập nhật.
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
