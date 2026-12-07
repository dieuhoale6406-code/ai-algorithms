from itertools import combinations
from statistics import fmean

from kmeans.algorithms.evaluate import elbow, purity
from kmeans.algorithms.kmeans import kmeans, squared_distance
from kmeans.algorithms.kmedians import kmedians


def enumerate_splits(points):
    """Liệt kê các phân hoạch 2 cụm không rỗng. Cố định điểm 0 ở cụm 1 để tránh lặp."""
    for size in range(len(points) - 1):
        for rest in combinations(range(1, len(points)), size):
            ids = {0, *rest}
            groups = (
                [p for i, p in enumerate(points) if i in ids],
                [p for i, p in enumerate(points) if i not in ids],
            )
            cost = 0.0
            for group in groups:
                center = list(map(fmean, zip(*group)))
                cost += sum(squared_distance(p, center) for p in group)
            yield cost, groups


if __name__ == "__main__":
    X = [[0, 1], [0, 3], [5, 0], [5, 2]]
    print("Nghiệm liệt kê:", min(enumerate_splits(X)))
    for algorithm in (kmeans, kmedians):
        labels, centers, costs = algorithm(X, 2, initial=[X[0], X[2]], trace=True)
        print(algorithm.__name__, labels, centers, costs)
        print("Purity:", purity(labels, ["A", "A", "B", "B"]))
    print("(k, SSE):", elbow(X, [1, 2, 3]))
