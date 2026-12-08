"""Best-first cho đồ thị có chi phí cạnh không âm."""

from heapq import heappop, heappush
from math import inf, isfinite

from search.algorithms.bfs_dfs import path_to


def best_first(start, goal, neighbors, heuristic, mode="astar"):
    """Lấy đỉnh có độ ưu tiên nhỏ nhất trong hàng đợi.
    UCS ưu tiên g, Greedy ưu tiên h, A* ưu tiên g + h.
    Khi có đường rẻ hơn, cập nhật chi phí và cha của đỉnh.
    Nếu hòa ưu tiên, ticket cho đỉnh vào trước được xét trước.
    Trả đường, chi phí và thứ tự duyệt. Hết đường thì chi phí bằng vô cực.
    """
    if mode not in ("ucs", "greedy", "astar"):
        raise ValueError("Chọn ucs, greedy hoặc astar")
    ticket = 0
    queue = [(0, ticket, 0, start)]
    cost, parent, order = {start: 0}, {start: start}, []
    while queue:
        _, _, g, u = heappop(queue)
        if g != cost[u]:
            continue
        order.append(u)
        if goal(u):
            return path_to(parent, u), g, order
        for v, w in neighbors(u):
            if not isfinite(w) or w < 0:
                raise ValueError("Chi phí cạnh phải hữu hạn và không âm")
            new = g + w
            if new < cost.get(v, inf):
                cost[v], parent[v] = new, u
                priority = new
                if mode == "greedy":
                    priority = heuristic(v)
                elif mode == "astar":
                    priority = new + heuristic(v)
                ticket += 1
                heappush(queue, (priority, ticket, new, v))
    return [], inf, order


def ucs(start, goal, neighbors):
    """Tìm đường rẻ nhất bằng UCS.
    g là tổng chi phí từ start.
    Xét đỉnh có g nhỏ nhất.
    Các cạnh phải có chi phí không âm.
    Trả đường, chi phí và thứ tự duyệt.
    """
    return best_first(start, goal, neighbors, lambda u: 0, "ucs")


def greedy(start, goal, neighbors, heuristic):
    """Greedy lấy trạng thái có h nhỏ nhất.
    h ước lượng mức gần đích của mỗi trạng thái.
    Thuật toán vẫn cộng chi phí g dọc đường đi.
    Đường đến đích đầu tiên có thể chưa tối ưu.
    Trả đường, chi phí và thứ tự duyệt.
    """
    return best_first(start, goal, neighbors, heuristic, "greedy")


def astar(start, goal, neighbors, heuristic):
    """A* ưu tiên g + h.
    g là chi phí đã đi, h ước lượng chi phí còn lại.
    h là cận dưới và bằng 0 ở đích để bảo đảm tối ưu.
    Dùng cùng vòng lặp và bảng cha của best_first.
    Trả đường, chi phí và thứ tự duyệt.
    """
    return best_first(start, goal, neighbors, heuristic, "astar")
