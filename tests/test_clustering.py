import unittest

import numpy as np

from kmeans import kmeans


class ClusterTests(unittest.TestCase):
    def test_tied_centers(self):
        """Kiểm tra hòa khoảng cách và cụm rỗng.
        Hai tâm cùng ở 0, hai điểm đối xứng quanh 0.
        Khi hòa, cả hai điểm vào cụm đầu tiên.
        Cụm thứ hai rỗng và giữ tâm cũ.
        Cập nhật tâm không làm đổi mảng centers của người gọi.
        """
        X = np.array([[-1.0], [1.0]])
        centers = np.zeros((2, 1))
        self.assertEqual(kmeans(X, 2, centers), ([0, 0], [[0.0], [0.0]], [2.0]))
        kmeans([[2], [4]], 2, centers)
        np.testing.assert_array_equal(centers, [[0], [0]])

    def test_mean(self):
        """Kiểm tra tâm trung bình và tổng bình phương sai số.
        Dùng ba điểm một chiều là 0, 0 và 9.
        Đề cho tâm ban đầu bằng 0 và k bằng 1.
        Tâm cuối phải bằng 3, tổng chi phí bằng 54.
        Cả ba điểm phải có cùng nhãn 0.
        """
        self.assertEqual(kmeans([[0], [0], [9]], 1, [[0]]), ([0, 0, 0], [[3.0]], [54.0]))

    def test_many_dimensions(self):
        """Kiểm tra dữ liệu có bốn đặc trưng.
        Chọn hai tâm ban đầu từ hai điểm đầu tiên.
        Các điểm tạo thành hai nhóm ở gần 0 và gần 9.
        Tâm cuối giữ đủ số chiều của dữ liệu.
        Chi phí không tăng qua các vòng lặp.
        """
        X = [[i, i + 1, 0, 0] for i in [0, 1, 8, 9]]
        labels, centers, costs = kmeans(X, 2, [X[0], X[1]])
        self.assertEqual(labels, [0, 0, 1, 1])
        self.assertEqual(len(centers[0]), 4)
        self.assertEqual(costs, sorted(costs, reverse=True))

    def test_iteration_limit(self):
        """Kiểm tra nhãn đi cùng tâm cuối khi hết số vòng cho phép.
        Dùng ba điểm một chiều và hai tâm đề cho.
        Giới hạn một vòng làm nhãn đổi sau khi cập nhật tâm.
        Tính lại khoảng cách để đối chiếu nhãn và chi phí trả về.
        Với giới hạn 0, giữ nguyên tâm ban đầu và lịch sử rỗng.
        """
        X = np.array([[0.], [2.], [10.]])
        labels, centers, costs = kmeans(X, 2, [[0], [2]], max_iter=1)
        distances = np.sum((X[:, None] - np.array(centers))**2, axis=-1)
        np.testing.assert_array_equal(labels, np.argmin(distances, axis=1))
        self.assertEqual(costs, [float(np.sum(np.min(distances, axis=1)))])
        self.assertEqual(kmeans(X, 2, [[0], [2]], max_iter=0), ([0, 1, 1], [[0.], [2.]], []))
