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


def dfs(start, goal, neighbors):
    """Duyệt đồ thị theo chiều sâu với một ngăn xếp.

    Mỗi mục đang chờ lưu trạng thái và cha đã dẫn tới nó.
    Khi lấy ra lần đầu, ghi cha, ghi thứ tự duyệt và kiểm tra đích.
    Đẩy hàng xóm theo thứ tự ngược để xét hàng xóm đầu tiên trước.
    Trả đường đi tìm được và thứ tự duyệt; đường này có thể dài hơn BFS.
    """
    stack = [(start, start)]
    parent = {}
    order = []
    while stack:
        state, previous = stack.pop()
        if state in parent:
            continue
        parent[state] = previous
        order.append(state)
        if goal(state):
            return path_to(parent, state), order
        for nxt in reversed(list(neighbors(state))):
            if nxt not in parent:
                stack.append((nxt, state))
    return [], order


def depth_limited(start, goal, neighbors, limit):
    """Tìm theo chiều sâu với số cạnh tối đa trên mỗi nhánh.

    limit bằng 0 chỉ cho phép kiểm tra trạng thái xuất phát.
    Lưu đường đi hiện tại và bỏ qua các bước quay lại chính nhánh đó.
    Một trạng thái vẫn có thể được xét lại từ nhánh khác ngắn hơn.
    Trả đường đi tới đích trong giới hạn và thứ tự các lượt thăm.
    """
    if limit < 0:
        raise ValueError("limit phải >= 0")
    order = []
    path = [start]

    def visit(remaining):
        """Duyệt tiếp từ trạng thái cuối của đường đi hiện tại.

        remaining cho biết còn được phép đi thêm bao nhiêu cạnh.
        Ghi nhận lượt thăm và sao chép đường đi ngay khi gặp đích.
        Trước mỗi lần gọi sâu hơn thêm hàng xóm, sau đó bỏ nó khi quay lui.
        Trả đường đi đầu tiên tìm được hoặc danh sách rỗng nếu nhánh thất bại.
        """
        state = path[-1]
        order.append(state)
        if goal(state):
            return path.copy()
        if remaining:
            for nxt in neighbors(state):
                if nxt not in path:
                    path.append(nxt)
                    answer = visit(remaining - 1)
                    path.pop()
                    if answer:
                        return answer
        return []

    return visit(limit), order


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
