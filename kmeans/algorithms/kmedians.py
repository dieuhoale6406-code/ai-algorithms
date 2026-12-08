from statistics import median

from kmeans.algorithms.kmeans import partition


def manhattan(a, b):
    """Tính khoảng cách Manhattan giữa hai vectơ cùng chiều.

    Ghép từng tọa độ của a với tọa độ tương ứng của b.
    Lấy trị tuyệt đối của từng hiệu để tránh triệt tiêu các chiều.
    Cộng các độ lệch thành khoảng cách L1 của hai điểm.
    Ví dụ, chênh lệch 3 và 4 theo hai trục cho khoảng cách 7.
    """
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def kmedians(X, k, **options):
    """Chia X thành k cụm để giảm tổng khoảng cách Manhattan.

    Dùng mỗi hàng của X như một điểm trong không gian đặc trưng.
    Gán điểm cho tâm có khoảng cách L1 nhỏ nhất.
    Dùng trung vị của từng cột làm tọa độ tâm ở vòng kế tiếp.
    Trả nhãn, tâm và lịch sử tổng khoảng cách L1 qua các vòng.
    """
    return partition(X, k, manhattan, median, **options)
