from statistics import median

from kmeans.algorithms.kmeans import partition


def manhattan(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def kmedians(X, k, **options):
    return partition(X, k, manhattan, median, **options)
