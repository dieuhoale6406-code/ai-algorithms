import unittest

from kmeans.algorithms.evaluate import elbow, purity
from kmeans.algorithms.kmeans import kmeans
from kmeans.algorithms.kmedians import kmedians


class ClusterTests(unittest.TestCase):
    def test_mean_and_median(self):
        """Kiểm tra sự khác nhau giữa tâm trung bình và tâm trung vị.

        Dùng một cụm gồm ba điểm một chiều 0, 0 và 9.
        K-Means phải cho tâm 3 với tổng bình phương sai số 54.
        K-Medians phải cho tâm 0 với tổng khoảng cách bằng 9.
        Đối chiếu cả tâm lẫn chi phí để phát hiện dùng sai độ đo.
        """
        X = [[0], [0], [9]]
        self.assertEqual(kmeans(X, 1)[1:], ([[3.0]], [54.0]))
        self.assertEqual(kmedians(X, 1)[1:], ([[0.0]], [9.0]))

    def test_many_dimensions(self):
        """Kiểm tra hai thuật toán khi điểm có bốn đặc trưng.

        Ấn định tâm ban đầu để kết quả có thể đối chiếu từng lần chạy.
        Hai điểm gần nhau phải được gán cùng một nhãn cụm.
        Kiểm tra số chiều của tâm và chi phí không tăng qua các vòng.
        Đối chiếu purity với nhãn chữ để loại sự phụ thuộc vào tên cụm.
        """
        X = [[i, i + 1, 0, 0] for i in [0, 1, 8, 9]]
        for algo in [kmeans, kmedians]:
            ids, centers, costs = algo(X, 2, initial=[X[0], X[1]])
            self.assertEqual(ids, [0, 0, 1, 1])
            self.assertEqual(len(centers[0]), 4)
            self.assertEqual(costs, sorted(costs, reverse=True))
            self.assertEqual(purity(ids, ["b", "b", "a", "a"]), 1)

    def test_edge_cases(self):
        """Kiểm tra đầu vào không hợp lệ và bảng chi phí elbow.

        Lần lượt thử bảng rỗng, quá nhiều cụm và các hàng lệch chiều.
        Thử thêm giá trị NaN và yêu cầu thuật toán báo ValueError.
        Với hai điểm 0 và 2, một tâm ở giữa cho chi phí bằng 2.
        Dùng hai tâm phải cho chi phí 0 vì mỗi điểm có tâm riêng.
        """
        for X, k in [
            ([], 1),
            ([[1], [1]], 2),
            ([[1], [1, 2]], 1),
            ([[float("nan")]], 1),
        ]:
            with self.assertRaises(ValueError):
                kmeans(X, k)
        self.assertEqual(elbow([[0], [2]], [1, 2]), [(1, 2.0), (2, 0.0)])
