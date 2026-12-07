"""Gán điểm vào tâm gần nhất rồi cập nhật từng tâm."""

from math import dist
from random import Random
from statistics import fmean

from data_tools import numeric_rows


def squared_distance(a, b):
    return dist(a, b) ** 2


def partition(
    X, k, distance, center, *, initial=None, seed=0, max_iter=100, trace=False
):
    """Trả (nhãn theo thứ tự dòng, tâm, lịch sử chi phí). Hòa chọn tâm đầu."""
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
    return partition(X, k, squared_distance, fmean, **options)
