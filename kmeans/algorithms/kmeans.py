"""Gán điểm vào tâm gần nhất rồi cập nhật từng tâm."""

from math import dist
from random import Random
from statistics import fmean

from data_tools import numeric_rows


def squared_distance(a, b):
    """Tính bình phương khoảng cách Euclid giữa hai điểm.

    a và b là hai vectơ số có cùng số chiều.
    Khoảng cách Euclid được tính trên tất cả các tọa độ.
    Bình phương kết quả để lấy chi phí của một điểm đối với một tâm.
    Ví dụ, độ lệch (3, 4) cho chi phí 25 trong hàm mục tiêu K-Means.
    """
    return dist(a, b) ** 2


def partition(
    X, k, distance, center, *, initial=None, seed=0, max_iter=100, trace=False
):
    """Lặp hai bước gán cụm và cập nhật tâm trên bảng số X.

    Chọn k tâm từ dữ liệu theo seed hoặc dùng các tâm trong initial.
    Với nhãn hiện tại, áp dụng center cho từng cột trong từng cụm.
    Giữ tâm cũ cho cụm rỗng, rồi dùng distance để gán lại các điểm.
    Ghi chi phí mỗi vòng và dừng khi nhãn ổn định hoặc hết max_iter.
    Trả (nhãn, tâm, lịch sử chi phí). Bật trace để theo dõi từng vòng.
    """
    X = numeric_rows(X)
    unique = list(dict.fromkeys(map(tuple, X)))
    if not 1 <= k <= len(unique) or max_iter < 1:
        raise ValueError("Cần 1 <= k <= số điểm phân biệt và max_iter >= 1")
    centers = (
        numeric_rows(initial) if initial is not None else Random(seed).sample(unique, k)
    )
    if len(centers) != k or len(centers[0]) != len(X[0]):
        raise ValueError("Tâm ban đầu phải có kích thước k × số đặc trưng")

    def assign():
        """Gán mỗi điểm của X cho một trong các tâm hiện tại.

        X, centers, k và hàm distance lấy từ vòng lặp bên ngoài.
        Với mỗi điểm, xét chi phí tới cả k tâm.
        Nếu nhiều tâm cùng chi phí nhỏ nhất, chọn chỉ số đầu tiên.
        Trả danh sách mã cụm theo đúng thứ tự các dòng của X.
        """
        return [min(range(k), key=lambda j: distance(x, centers[j])) for x in X]

    labels = assign()
    history = []
    for _ in range(max_iter):
        groups: list[list[list[float]]] = [[] for _ in range(k)]
        for x, label in zip(X, labels):
            groups[label].append(x)
        for j, group in enumerate(groups):
            if group:  # Cụm rỗng giữ tâm cũ, tránh phép chia cho 0.
                centers[j] = [center(col) for col in zip(*group)]
        new_labels = assign()
        history.append(sum(distance(x, centers[j]) for x, j in zip(X, new_labels)))
        if trace:
            print(
                "Vòng",
                len(history),
                "| tâm:",
                centers,
                "| nhãn:",
                new_labels,
                "| J:",
                history[-1],
            )
        if new_labels == labels:
            break
        labels = new_labels
    return labels, centers, history


def kmeans(X, k, **options):
    """Phân cụm bằng K-Means với hàm mục tiêu tổng bình phương Euclid.

    X là bảng số, k là số cụm muốn tìm.
    Gán điểm theo bình phương khoảng cách tới tâm.
    Cập nhật tâm bằng trung bình cộng từng chiều của các điểm trong cụm.
    Chuyển tùy chọn khởi tạo và dừng cho partition, trả nhãn, tâm và chi phí.
    """
    return partition(X, k, squared_distance, fmean, **options)
