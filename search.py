"""Các thuật toán tìm kiếm."""

from heapq import heappop, heappush
from math import inf, isfinite


def path_to(parent, state):
    """Khôi phục đường đi kết thúc tại state từ bảng cha.

    Bắt đầu ở trạng thái đích rồi lần lượt truy ngược các cha.
    Trạng thái xuất phát có quy ước cha là chính nó.
    Dừng tại gốc và đảo thứ tự các trạng thái vừa thu thập.
    Trả danh sách có cả điểm đầu lẫn điểm cuối của đường đi.
    """
    path = [state]
    while state != parent[state]:
        state = parent[state]
        path.append(state)
    return path[::-1]


def bfs(start, goal, neighbors):
    """Tìm đường có ít cạnh nhất bằng tìm kiếm theo chiều rộng.

    queue là danh sách FIFO. Vòng for đi từ trái sang phải, kể cả các đỉnh vừa thêm.
    Ghi cha ngay khi thêm đỉnh để mỗi trạng thái vào hàng đúng một lần.
    Khi gặp đích ở vị trí i, queue[:i+1] là tất cả các đỉnh đã xét.
    Trả (đường đi, thứ tự duyệt), đường đi rỗng nếu không gặp đích.
    """
    queue, parent = [start], {start: start}
    for i, u in enumerate(queue):
        if goal(u):
            return path_to(parent, u), queue[:i + 1]
        for v in neighbors(u):
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return [], queue


def best_first(start, goal, neighbors, heuristic, mode="astar"):
    """Lấy đỉnh có độ ưu tiên nhỏ nhất trong hàng đợi.
    UCS ưu tiên g, Greedy ưu tiên h, A* ưu tiên g + h.
    heuristic(u) là hàm ước lượng còn lại. Manhattan là một cách tính hàm này.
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
    Ví dụ lưới bốn hướng, đích (2,0), mỗi bước tốn 1:
        h = lambda pos: abs(pos[0]-2) + abs(pos[1]-0)
        path, cost, order = astar((0,0), lambda pos: pos==(2,0), edges, h)
    edges(pos) trả danh sách (ô kề đi được, 1). Bài đầy đủ ở cuối examples/search/maze.py.
    """
    return best_first(start, goal, neighbors, heuristic, "astar")


def dfs(start, goal, neighbors):
    """Tìm đường bằng ngăn xếp theo chiều sâu.
    Mỗi mục giữ đỉnh và cha đã đưa đỉnh đó vào ngăn xếp.
    Ghi cha khi lấy đỉnh ra lần đầu để chặn chu trình.
    Đẩy con theo thứ tự ngược để xét hàng xóm đầu tiên trước.
    Trả đường và thứ tự duyệt, đường có thể dài hơn BFS.
    """
    stack, parent, order = [(start, start)], {}, []
    while stack:
        u, previous = stack.pop()
        if u in parent:
            continue
        parent[u] = previous
        order.append(u)
        if goal(u):
            return path_to(parent, u), order
        for v in reversed(list(neighbors(u))):
            if v not in parent:
                stack.append((v, u))
    return [], order
