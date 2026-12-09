"""Một khung K-Means. Đổi đúng hai dòng có ghi chú để thành K-Medians."""

import numpy as np


def dist(a, b):
    """Tính khoảng cách bình phương từ các điểm a tới tâm b.
    a và b là mảng NumPy có cùng số đặc trưng.
    axis=-1 cộng theo tọa độ của từng điểm.
    K-Means dùng bình phương hiệu, K-Medians dùng trị tuyệt đối.
    Đổi dòng return theo ghi chú khi làm bài K-Medians.
    """
    return np.sum((a - b) ** 2, axis=-1)  # K-Medians: np.sum(np.abs(a - b), axis=-1)


def kmeans(X, k, centers, max_iter=100):
    """Gán cụm, cập nhật tâm rồi lặp đến khi nhãn không đổi.
    X là bảng điểm khác rỗng, centers chứa đúng k tâm cùng số chiều.
    Chép centers sang mảng float để cập nhật mà giữ nguyên dữ liệu gốc.
    Cụm rỗng giữ tâm cũ, khi hòa khoảng cách chọn tâm đầu tiên.
    Trả nhãn, tâm cuối và tổng chi phí sau mỗi vòng cập nhật.
    """
    X = np.asarray(X, dtype=float)
    C = np.asarray(centers, dtype=float).copy()

    # 1. Gán cụm ban đầu theo tâm C.
    labels = np.argmin([dist(X, c) for c in C], axis=0)
    history = []
    for _ in range(max_iter):
        # 2. Cập nhật tâm.
        for j in range(k):
            group = X[labels == j]
            if len(group):  # Cụm rỗng giữ tâm cũ.
                C[j] = np.mean(group, axis=0)  # K-Medians: np.median(group, axis=0)

        # 3. Gán lại cụm, tính chi phí và kiểm tra dừng.
        costs = np.array([dist(X, c) for c in C])  # Dạng (k, số điểm).
        new_labels = np.argmin(costs, axis=0)
        history.append(float(np.sum(np.min(costs, axis=0))))
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels.tolist(), C.tolist(), history


# VÍ DỤ ÁP DỤNG — chạy python kmeans.py.
if __name__ == "__main__":
    X = np.array([[0, 1], [0, 3], [5, 0], [5, 2]])
    centers = [[0, 1], [5, 0]]  # Đề cho k=2 và hai tâm ban đầu.
    labels, centers, history = kmeans(X, 2, centers)
    print("Labels:", labels)
    print("Centers:", centers)
    print("Cost per iteration:", history)
    # Muốn K-Medians, đổi hai dòng có ghi chú trong dist và kmeans rồi chạy lại.
