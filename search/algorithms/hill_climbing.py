"""Leo đồi: giữ trạng thái lân cận có điểm cao nhất nếu tốt hơn hiện tại."""


def hill_climb(start, neighbors, score):
    """Leo đồi từ start bằng cách cải thiện điểm của trạng thái.

    neighbors sinh các trạng thái có thể đi tới trong một bước.
    Chọn hàng xóm có score lớn nhất ở mỗi vòng.
    Chỉ di chuyển khi điểm tăng nghiêm ngặt, dừng khi hết cách tăng.
    Trả đường đã đi đến điểm dừng; kết quả có thể là cực đại cục bộ.
    """
    path = [start]
    while True:
        current = path[-1]
        best = max(neighbors(current), key=score, default=current)
        if score(best) <= score(current):
            return path
        path.append(best)
