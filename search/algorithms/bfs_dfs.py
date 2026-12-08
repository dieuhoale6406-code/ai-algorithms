"""Trạng thái phải dùng được làm khóa dict. neighbors(s) trả các trạng thái kế."""

from collections import deque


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

    queue chứa các trạng thái chờ xét theo thứ tự vào trước ra trước.
    Đánh dấu trạng thái khi đưa vào hàng đợi và ghi lại cha của nó.
    Kiểm tra goal khi lấy trạng thái ra, đồng thời ghi thứ tự duyệt.
    Trả (đường đi, thứ tự duyệt), đường đi rỗng nếu không gặp đích.
    """
    queue = deque([start])
    parent = {start: start}
    order = []
    while queue:
        state = queue.popleft()
        order.append(state)
        if goal(state):
            return path_to(parent, state), order
        for nxt in neighbors(state):
            if nxt not in parent:
                parent[nxt] = state
                queue.append(nxt)
    return [], order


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
