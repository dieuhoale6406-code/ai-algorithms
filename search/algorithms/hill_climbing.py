"""Leo đồi: giữ trạng thái lân cận có điểm cao nhất nếu tốt hơn hiện tại."""


def hill_climb(start, neighbors, score):
    path = [start]
    while True:
        current = path[-1]
        best = max(neighbors(current), key=score, default=current)
        if score(best) <= score(current):
            return path
        path.append(best)
