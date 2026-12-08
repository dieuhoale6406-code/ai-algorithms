from itertools import combinations

import numpy as np

from kmeans.algorithms.evaluate import elbow, purity
from kmeans.algorithms.kmeans import kmeans
from kmeans.algorithms.kmedians import kmedians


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
    X = [[0, 1], [0, 3], [5, 0], [5, 2]]
    print("Nghiệm liệt kê:", min(enumerate_splits(X)))
    for algorithm in (kmeans, kmedians):
        labels, centers, costs = algorithm(X, 2, initial=[X[0], X[2]], trace=True)
        print(algorithm.__name__, labels, centers, costs)
        print("Purity:", purity(labels, ["A", "A", "B", "B"]))
    print("(k, SSE):", elbow(X, [1, 2, 3]))
