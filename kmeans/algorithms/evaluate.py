"""Đánh giá có nhãn và không nhãn."""

from collections import Counter, defaultdict
from collections.abc import Hashable

from kmeans.algorithms.kmeans import kmeans


def elbow(X, k_values, runs=5, algorithm=kmeans):
    if runs < 1:
        raise ValueError("runs phải >= 1")
    return [
        (k, min(algorithm(X, k, seed=s)[2][-1] for s in range(runs))) for k in k_values
    ]


def purity(labels, truth):
    """Đếm nhãn thật phổ biến nhất trong từng cụm. Không phụ thuộc mã số cụm."""
    groups: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    for cluster, actual in zip(labels, truth, strict=True):
        groups[cluster][actual] += 1
    if not groups:
        raise ValueError("Cần ít nhất một nhãn")
    return sum(max(group.values()) for group in groups.values()) / len(labels)
