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


def dfs(start, goal, neighbors, *, limit=None):
    """Duyệt đồ thị theo chiều sâu với một ngăn xếp.

    Mỗi mục trong stack lưu trạng thái và độ sâu để quay lui trên path.
    DFS thường dùng seen chung. Khi giới hạn độ sâu, chỉ chặn chu trình trên path.
    Đẩy hàng xóm theo thứ tự ngược để xét hàng xóm đầu tiên trước.
    Trả đường đi tìm được và thứ tự duyệt; đường này có thể dài hơn BFS.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit phải >= 0")
    stack, path, order, seen = [(start, 0)], [], [], set()
    while stack:
        state, depth = stack.pop()
        del path[depth:]  # Quay lại đúng cha của state.
        if state in (seen if limit is None else path):
            continue
        path.append(state)
        order.append(state)
        if goal(state):
            return path, order
        if limit is None:
            seen.add(state)
        if depth != limit:
            for nxt in reversed(list(neighbors(state))):
                stack.append((nxt, depth + 1))
    return [], order


def depth_limited(start, goal, neighbors, limit):
    """Tìm theo chiều sâu với số cạnh tối đa trên mỗi nhánh.

    limit bằng 0 chỉ cho phép kiểm tra trạng thái xuất phát.
    Ngăn xếp giữ đỉnh và độ sâu, path giữ nhánh hiện tại.
    Một trạng thái vẫn có thể được xét lại từ nhánh khác ngắn hơn.
    Trả đường đi tới đích trong giới hạn và thứ tự các lượt thăm.
    """
    return dfs(start, goal, neighbors, limit=limit)


def iterative_deepening(start, goal, neighbors, max_depth):
    """Tìm kiếm sâu dần bằng nhiều lần chạy DFS giới hạn.

    Bắt đầu ở độ sâu 0 rồi tăng thêm 1 đến max_depth.
    Mỗi lần chạy lại từ start để xét các nhánh với giới hạn mới.
    Cộng dồn thứ tự thăm nên một trạng thái có thể xuất hiện nhiều lần.
    Trả ngay đường đi ở giới hạn đầu tiên có nghiệm và toàn bộ thứ tự thăm.
    """
    if max_depth < 0:
        raise ValueError("max_depth phải >= 0")
    order = []
    for limit in range(max_depth + 1):
        path, visited = depth_limited(start, goal, neighbors, limit)
        order.extend(visited)
        if path:
            return path, order
    return [], order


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


def minimax(state, children, evaluate, depth, maximizing=True, prune=True, *, bounds=(-inf, inf)):
    """Chọn nước đi trên cây trò chơi hai người theo Minimax.

    children sinh cặp (nước đi, trạng thái con) của bên đang chơi.
    evaluate chấm điểm theo góc nhìn MAX khi gặp lá hoặc hết độ sâu.
    maximizing xác định lượt đầu, prune bật hoặc tắt cắt tỉa Alpha–Beta.
    Trả (điểm, nước đi tốt nhất), với nước đi None tại nút được chấm trực tiếp.
    """
    if depth < 0:
        raise ValueError("depth phải >= 0")
    moves = list(children(state)) if depth else []
    if not moves:
        return evaluate(state), None
    alpha, beta = bounds
    best, action = (-inf if maximizing else inf), None
    for move, child in moves:
        score, _ = minimax(child, children, evaluate, depth - 1, not maximizing, prune, bounds=(alpha, beta))
        if (maximizing and score > best) or (not maximizing and score < best):
            best, action = score, move
        if maximizing:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if prune and alpha >= beta:
            break
    return best, action
