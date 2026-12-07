"""Trạng thái phải dùng được làm khóa dict. neighbors(s) trả các trạng thái kế."""

from collections import deque


def path_to(parent, state):
    path = [state]
    while state != parent[state]:
        state = parent[state]
        path.append(state)
    return path[::-1]


def bfs(start, goal, neighbors):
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
    """Chặn chu trình trên đường hiện tại để vẫn xét được đường ngắn hơn."""
    if limit < 0:
        raise ValueError("limit phải >= 0")
    order = []
    path = [start]

    def visit(remaining):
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
    if max_depth < 0:
        raise ValueError("max_depth phải >= 0")
    order = []
    for limit in range(max_depth + 1):
        path, visited = depth_limited(start, goal, neighbors, limit)
        order.extend(visited)
        if path:
            return path, order
    return [], order
