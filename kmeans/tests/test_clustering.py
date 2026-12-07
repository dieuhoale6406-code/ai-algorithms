import unittest

from kmeans.algorithms.evaluate import elbow, purity
from kmeans.algorithms.kmeans import kmeans
from kmeans.algorithms.kmedians import kmedians


class ClusterTests(unittest.TestCase):
    def test_mean_and_median(self):
        X = [[0], [0], [9]]
        self.assertEqual(kmeans(X, 1)[1:], ([[3.0]], [54.0]))
        self.assertEqual(kmedians(X, 1)[1:], ([[0.0]], [9.0]))

    def test_many_dimensions(self):
        X = [[i, i + 1, 0, 0] for i in [0, 1, 8, 9]]
        for algo in [kmeans, kmedians]:
            ids, centers, costs = algo(X, 2, initial=[X[0], X[1]])
            self.assertEqual(ids, [0, 0, 1, 1])
            self.assertEqual(len(centers[0]), 4)
            self.assertEqual(costs, sorted(costs, reverse=True))
            self.assertEqual(purity(ids, ["b", "b", "a", "a"]), 1)

    def test_edge_cases(self):
        for X, k in [
            ([], 1),
            ([[1], [1]], 2),
            ([[1], [1, 2]], 1),
            ([[float("nan")]], 1),
        ]:
            with self.assertRaises(ValueError):
                kmeans(X, k)
        self.assertEqual(elbow([[0], [2]], [1, 2]), [(1, 2.0), (2, 0.0)])
