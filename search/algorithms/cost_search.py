"""UCS, Greedy và A* dùng chung hàng đợi. neighbors(s) sinh (trạng thái, chi phí)."""

from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite

from search.algorithms.bfs_dfs import path_to


def best_first(start, goal, neighbors, heuristic, mode="astar"):
    """Tìm đường bằng hàng đợi ưu tiên với chế độ UCS, Greedy hoặc A*.

    neighbors sinh từng cặp (trạng thái kế, chi phí cạnh không âm).
    Lưu chi phí tốt nhất đã biết và cha tương ứng của mỗi trạng thái.
    Khi có đường rẻ hơn, cập nhật cha và đưa trạng thái vào hàng đợi lại.
    Bỏ các mục có chi phí đã lỗi thời trước khi kiểm tra đích.
    Trả (đường đi, chi phí, thứ tự duyệt), với chi phí vô cực nếu hết đường.
    """
    def priority(g, state):
        """Tính khóa ưu tiên cho trạng thái chuẩn bị vào hàng đợi.

        g là chi phí thực đã trả để đi từ start đến state.
        UCS dùng g, còn Greedy dùng ước lượng heuristic(state).
        A* cộng hai đại lượng để ước lượng tổng chi phí qua state.
        Khóa nhỏ hơn được lấy ra trước trong heap.
        """
        if mode == "ucs":
            return g
        if mode == "greedy":
            return heuristic(state)
        return g + heuristic(state)

    if mode not in ("ucs", "greedy", "astar"):
        raise ValueError("Chọn ucs, greedy hoặc astar")
    ticket = count()
    queue = [(priority(0, start), next(ticket), 0, start)]
    cost = {start: 0}
    parent = {start: start}
    order = []
    while queue:
        _, _, g, state = heappop(queue)
        if g != cost[state]:
            continue
        order.append(state)
        if goal(state):
            return path_to(parent, state), g, order
        for nxt, step in neighbors(state):
            if not isfinite(step) or step < 0:
                raise ValueError("Chi phí cạnh phải hữu hạn và không âm")
            new_g = g + step
            if new_g < cost.get(nxt, inf):
                cost[nxt] = new_g
                parent[nxt] = state
                heappush(queue, (priority(new_g, nxt), next(ticket), new_g, nxt))
    return [], inf, order


def ucs(start, goal, neighbors):
    """Tìm đường có tổng chi phí nhỏ nhất với chi phí cạnh không âm.

    Trạng thái xuất phát có chi phí bằng 0.
    neighbors cung cấp cả trạng thái kế lẫn chi phí của bước đi.
    Dùng best_first ở chế độ chỉ ưu tiên chi phí tích lũy g.
    Trả đường đi, tổng chi phí và thứ tự duyệt theo quy ước dùng chung.
    """
    return best_first(start, goal, neighbors, lambda _: 0, "ucs")


def greedy(start, goal, neighbors, heuristic):
    """Tìm đường bằng Greedy Best-First Search.

    heuristic ước lượng mức gần đích của từng trạng thái.
    Hàng đợi ưu tiên trạng thái có giá trị heuristic nhỏ hơn.
    Chi phí cạnh vẫn được cộng để báo chi phí thực của đường tìm được.
    Trả đường, chi phí và thứ tự duyệt; đường đầu tiên có thể chưa tối ưu.
    """
    return best_first(start, goal, neighbors, heuristic, "greedy")


def astar(start, goal, neighbors, heuristic):
    """Tìm đường bằng A* trên không gian trạng thái do người gọi cung cấp.

    neighbors sinh trạng thái kế tiếp và chi phí thực của bước đi.
    Xếp ưu tiên theo f = g + h, với h lấy từ heuristic.
    Với chi phí không âm, h là cận dưới và bằng 0 ở đích, nghiệm tìm được tối ưu.
    Trả đường từ start, chi phí của đường và thứ tự các trạng thái được xét.
    """
    return best_first(start, goal, neighbors, heuristic)
