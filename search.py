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


# VÍ DỤ ÁP DỤNG — chạy python search.py.
if __name__ == "__main__":
    grid = [[1, 1, 1], [1, 0, 1], [1, 1, 1]]  # 1 là đường, 0 là tường.
    start, target = (0, 0), (2, 0)
    goal = lambda pos: pos == target

    def neighbors(pos):
        """Trả các ô đi được kề pos để dùng cho BFS và DFS.
        Mỗi vị trí là (hàng, cột).
        Xét lên, phải, xuống, trái.
        Bỏ ô ngoài biên và ô có giá trị 0.
        Trả danh sách tọa độ theo thứ tự vừa xét.
        """
        r, c = pos
        cells = []
        for i, j in ((r-1, c), (r, c+1), (r+1, c), (r, c-1)):
            if 0 <= i < len(grid) and 0 <= j < len(grid[0]) and grid[i][j] == 1:
                cells.append((i, j))
        return cells

    def manhattan(pos):
        """Ước lượng số bước còn lại từ pos đến target.
        Cộng độ lệch hàng và độ lệch cột.
        Hợp với lưới đi bốn hướng, mỗi bước có chi phí 1.
        Hàm này đóng vai trò heuristic khi truyền vào Greedy hoặc A*.
        Ví dụ h(0,0)=2 khi đích ở (2,0).
        """
        return abs(pos[0]-target[0]) + abs(pos[1]-target[1])

    edges = lambda pos: [(q, 1) for q in neighbors(pos)]  # Mỗi bước tốn 1.

    # BFS/DFS trả (path, order). UCS/Greedy/A* trả (path, cost, order).
    print("BFS:", bfs(start, goal, neighbors))
    print("DFS:", dfs(start, goal, neighbors))
    print("UCS:", ucs(start, goal, edges))
    print("Greedy:", greedy(start, goal, edges, manhattan))
    print("A*:", astar(start, goal, edges, manhattan))
    # astar ở trên gọi best_first(start, goal, edges, manhattan, mode="astar").
