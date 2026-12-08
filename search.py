"""Tìm kiếm. Chạy thử bằng python search.py."""


import csv
from collections import Counter
from heapq import heappop, heappush
from itertools import pairwise
from math import ceil, dist, inf, isfinite, isqrt

import numpy as np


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


def around(grid, pos):
    """Sinh các ô đi được sát cạnh vị trí hiện tại trong lưới.

    pos là cặp (hàng, cột) theo chỉ số bắt đầu từ 0.
    Thử bốn hướng theo thứ tự lên, phải, xuống, trái.
    Loại ô ngoài biên và ô có giá trị bằng 0 trong grid.
    Trả danh sách tọa độ còn lại theo đúng thứ tự bốn hướng.
    """
    r, c = pos
    cells = []
    for i, j in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
        if 0 <= i < len(grid) and 0 <= j < len(grid[0]) and grid[i][j]:
            cells.append((i, j))
    return cells


def solve_maze(grid, start, goals, algorithm=astar, metric="manhattan", walls=()):
    """Tìm đường từ start tới một trong các ô thuộc goals.

    grid cho biết các ô đi được; walls có thể chặn cạnh giữa hai ô.
    Dùng khoảng cách tới đích gần nhất làm heuristic cho thuật toán đã chọn.
    Từng cạnh hợp lệ có chi phí 1 khi bước sang ô liền kề.
    Trả đường đi, chi phí và thứ tự duyệt theo giao diện của Greedy hoặc A*.
    """
    goals = set(goals)
    blocked = {frozenset(edge) for edge in walls}
    if not goals or not grid[start[0]][start[1]]:
        return [], float("inf"), []

    def heuristic(pos):
        """Ước lượng chi phí còn lại từ pos đến một đích của mê cung.

        Lấy khoảng cách giữa pos và từng ô thuộc tập goals.
        Nếu metric là euclid, dùng khoảng cách đường thẳng.
        Trường hợp còn lại dùng tổng độ lệch hàng và cột, tức Manhattan.
        Trả khoảng cách nhỏ nhất vì chỉ cần tới một trong các đích.
        """
        if metric == "euclid":
            return min(dist(pos, g) for g in goals)
        return min(abs(pos[0] - r) + abs(pos[1] - c) for r, c in goals)

    def neighbors(pos):
        """Sinh cạnh hợp lệ từ vị trí pos trong bài toán mê cung.

        Bắt đầu từ các ô liền kề được phép đi do around cung cấp.
        Ghép hai đầu cạnh thành tập để kiểm tra vách theo cả hai chiều.
        Bỏ qua bước đi khi cạnh giữa pos và ô kế nằm trong blocked.
        Mỗi bước còn lại sinh (tọa độ kế, 1) cho hàng đợi tìm kiếm.
        """
        edges = []
        for q in around(grid, pos):
            if frozenset((pos, q)) not in blocked:
                edges.append((q, 1))
        return edges

    return algorithm(start, goals.__contains__, neighbors, heuristic)


def visit_all(grid, start, goals):
    """Tìm đường ít bước nhất đi qua toàn bộ mục tiêu trong lưới.

    Mỗi trạng thái gồm vị trí hiện tại và tập mục tiêu chưa ghé.
    Loại start khỏi tập còn lại nếu nó cũng là một mục tiêu.
    Dùng A* và dừng khi tập mục tiêu chưa ghé trở thành rỗng.
    Trả đường trạng thái, chi phí và thứ tự duyệt để đối chiếu.
    """

    def neighbors(state):
        """Mở rộng một trạng thái có nhiều mục tiêu cần thăm.

        Tách vị trí hiện tại và tập remaining ra khỏi state.
        Thử lần lượt từng ô liền kề đi được do around sinh ra.
        Sau khi tới ô q, bỏ q khỏi tập còn lại nếu nó là mục tiêu.
        Sinh trạng thái mới kèm chi phí 1 cho bước di chuyển đó.
        """
        pos, remaining = state
        return [((q, remaining - {q}), 1) for q in around(grid, pos)]

    def heuristic(state):
        """Ước lượng số bước còn cần để thăm hết các mục tiêu.

        Tính khoảng cách Manhattan từ vị trí hiện tại tới từng mục tiêu còn lại.
        Mọi đường hoàn tất đều phải đến cả mục tiêu xa nhất.
        Lấy khoảng cách lớn nhất làm cận dưới cho số bước còn lại.
        Trả 0 khi mọi mục tiêu đã được thăm.
        """
        (r, c), remaining = state
        return max((abs(r - i) + abs(c - j) for i, j in remaining), default=0)

    return astar(
        (start, frozenset(goals) - {start}), lambda s: not s[1], neighbors, heuristic
    )


def castle(input_path, output_path, base=1):
    """Đọc lâu đài từ CSV rồi ghi đường thoát ngắn nhất ra biên.

    Dòng đầu chứa n, hàng và cột xuất phát, sau đó là ma trận n × n.
    Đổi tọa độ theo base và thu thập các ô biên thực sự đi được.
    Chạy tìm đường, ghi số ô trên đường rồi ghi tọa độ theo base ban đầu.
    Nếu không thoát được, ghi -1; hàm trả đường ở hệ chỉ số bắt đầu từ 0.
    """
    with open(input_path, encoding="utf-8-sig", newline="") as stream:
        header, *grid = [list(map(int, row)) for row in csv.reader(stream) if row]
    n, r, c = header
    if len(grid) != n or any(len(row) != n for row in grid):
        raise ValueError("Ma trận phải là n × n")
    start = r - base, c - base
    if not all(0 <= v < n for v in start):
        raise ValueError("Tọa độ ngoài ma trận. Kiểm tra --base")
    exits = [
        (i, j)
        for i in range(n)
        for j in range(n)
        if grid[i][j] and (i in (0, n - 1) or j in (0, n - 1))
    ]
    path, _, _ = solve_maze(grid, start, exits, metric="euclid")
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([len(path) if path else -1])
        writer.writerows((i + base, j + base) for i, j in path)
    return path


def solve_jugs(capacities, target):
    """Tìm cách múc đúng target lít vào bể với ít thao tác nhất.

    capacities chứa dung tích dương của các gáo, ban đầu gáo và bể đều rỗng.
    Theo dõi cả lượng nước trong từng gáo lẫn lượng đã vào bể.
    Dùng A* với cận dưới dựa trên lượng còn thiếu và sức chứa gáo lớn nhất.
    Trả chuỗi trạng thái, số thao tác và thứ tự duyệt.
    """
    if not capacities or min(capacities) <= 0 or target < 0:
        raise ValueError("Cần dung tích dương và mục tiêu không âm")

    def moves(state):
        """Sinh một thao tác có chi phí 1 từ trạng thái (các gáo, bể).
        Có thể lấy đầy gáo, vứt hết nước hoặc đổ hết gáo vào bể.
        Khi đổ vào bể, lượng nước mới phải không vượt target.
        Khi rót sang gáo j, lấy lượng nhỏ hơn giữa nguồn và chỗ còn trống.
        Chỉ sinh trạng thái có thay đổi, giữ nguyên tuple gáo ban đầu.
        """
        cups, tank = state
        choices = []
        for i, amount in enumerate(cups):
            for level, total in ((capacities[i], tank), (0, tank), (0, tank + amount)):
                if total <= target and (level != amount or total != tank):
                    new_cups = cups[:i] + (level,) + cups[i + 1 :]
                    choices.append(((new_cups, total), 1))
            for j, other in enumerate(cups):
                poured = min(amount, capacities[j] - other)
                if i != j and poured:
                    row = list(cups)
                    row[i] -= poured
                    row[j] += poured
                    choices.append(((tuple(row), tank), 1))
        return choices

    return astar(
        ((0,) * len(capacities), 0),
        lambda s: s[1] == target,
        moves,
        lambda s: ceil((target - s[1]) / max(capacities)),
    )


def solve_puzzle(tiles):
    """Tìm chuỗi bước trượt ít nhất để sắp xếp bảng về trạng thái đích.

    tiles là thứ tự các số theo hàng, trong đó số 0 biểu thị ô trống.
    Kiểm tra kích thước vuông và tính chẵn lẻ để nhận biết bảng vô nghiệm.
    Chạy A* với tổng khoảng cách Manhattan của các quân khác 0.
    Trả đường đi, số bước và thứ tự duyệt, hoặc đường rỗng khi vô nghiệm.
    """
    board = tuple(tiles)
    n = isqrt(len(board))
    if n < 2 or n * n != len(board) or sorted(board) != list(range(n * n)):
        raise ValueError("Cần một hoán vị 0..n²-1 trên bảng vuông")
    target = tuple(range(1, n * n)) + (0,)
    numbered = [i for i in board if i]
    inversions = sum(a > b for i, a in enumerate(numbered) for b in numbered[i + 1 :])
    blank_from_bottom = n - board.index(0) // n
    if (n % 2 and inversions % 2) or (
        n % 2 == 0 and (inversions + blank_from_bottom) % 2 == 0
    ):
        return [], float("inf"), []

    def neighbors(state):
        """Sinh các bảng có thể đạt được trong đúng một lần trượt.

        Tìm vị trí ô 0 trong bộ số mô tả bảng hiện tại.
        Liệt kê những ô sát trên, dưới, trái, phải còn trong biên.
        Với mỗi ô, chép bảng và đổi chỗ quân ở đó với ô trống.
        Sinh bảng mới dạng tuple và chi phí 1 cho lần trượt.
        """
        hole = state.index(0)
        r, c = divmod(hole, n)
        moves = []
        for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= y < n and 0 <= x < n:
                other = y * n + x
                result = list(state)
                result[hole], result[other] = result[other], result[hole]
                moves.append((tuple(result), 1))
        return moves

    def heuristic(state):
        """Ước lượng số lần trượt còn lại từ bảng hiện tại.

        Duyệt từng quân có số và bỏ qua ô trống mang giá trị 0.
        Từ giá trị quân suy ra hàng và cột đích trong bảng đã sắp.
        Cộng khoảng cách Manhattan từ vị trí hiện tại đến vị trí đích của mỗi quân.
        Mỗi lần chỉ trượt một quân một ô nên tổng này là một cận dưới.
        """
        total = 0
        for i, tile in enumerate(state):
            if tile:
                r, c = divmod(i, n)
                y, x = divmod(tile - 1, n)
                total += abs(r - y) + abs(c - x)
        return total

    return astar(board, lambda s: s == target, neighbors, heuristic)


def score(board):
    """Đếm số cặp ô kề cạnh có cùng giá trị trên ma trận vuông.

    Xét từng vị trí theo chỉ số hàng và cột.
    So với ô ngay dưới nếu còn trong biên của bảng.
    So thêm với ô ngay bên phải để mỗi cặp chỉ được đếm một lần.
    Trả tổng số cặp, dùng làm điểm cần tối đa hóa.
    """
    right = sum(a == b for row in board for a, b in pairwise(row))
    down = sum(a == b for top, bottom in pairwise(board) for a, b in zip(top, bottom))
    return right + down


def rotations(board):
    """Sinh các trạng thái thu được sau đúng một lần xoay khối vuông.

    Duyệt mọi kích thước khối từ 2 đến cạnh của bảng.
    Với mỗi vị trí góc trái hợp lệ, thử cả hai chiều xoay 90 độ.
    Chép bảng và thay các dòng thuộc khối để giữ nguyên trạng thái nguồn.
    Sinh (bảng mới, mô tả nước đi) với góc trái, kích thước và chiều xoay.
    """
    n = len(board)
    cells = np.empty((n, n), dtype=object)
    moves = []
    for i, row in enumerate(board):
        cells[i] = row
    for size in range(2, n + 1):
        for i in range(n - size + 1):
            for j in range(n - size + 1):
                block = cells[i : i + size, j : j + size]
                for clockwise in (True, False):
                    rows = cells.copy()
                    rows[i : i + size, j : j + size] = np.rot90(
                        block, -1 if clockwise else 1
                    )
                    new_board = tuple(map(tuple, rows.tolist()))
                    moves.append((new_board, (i, j, size, clockwise)))
    return moves


def solve_rotation(matrix):
    """Tìm chuỗi xoay tối đa hóa số cặp rồi tối thiểu hóa số bước.

    Kiểm tra kích thước vuông chẵn và mỗi giá trị xuất hiện đúng hai lần.
    Dùng A* để tìm đường ngắn nhất tới mức điểm ghép được mọi cặp.
    Ước lượng số bước từ số cặp còn thiếu và giới hạn cạnh biên thay đổi.
    Nếu mục tiêu đó bất khả đạt, dùng điểm tốt nhất đã thấy làm đích cho BFS.
    Trả chuỗi trạng thái từ bảng ban đầu tới một bảng đạt điểm tốt nhất.
    """
    board = tuple(map(tuple, matrix))
    n = len(board)
    if not n or n % 2 or any(len(row) != n for row in board):
        raise ValueError("Cần bảng vuông kích thước chẵn")
    if any(count != 2 for count in Counter(x for row in board for x in row).values()):
        raise ValueError("Mỗi số phải xuất hiện đúng hai lần")
    target = n * n // 2
    # Xoay bảo toàn cặp bên trong khối, chỉ thay đổi tối đa 4*n cạnh biên.
    path, _, order = astar(
        board,
        lambda s: score(s) == target,
        lambda s: [(q, 1) for q, _ in rotations(s)],
        lambda s: ceil((target - score(s)) / (4 * n)),
    )
    if path:
        return path
    # Có thành phần liên thông không đạt đích (ví dụ bàn cờ chéo 2 × 2).
    # A* đã thăm mọi trạng thái đạt được. BFS chọn đường ngắn nhất tới điểm tốt nhất.
    best = max(map(score, order))
    path, _ = bfs(
        board, lambda s: score(s) == best, lambda s: [q for q, _ in rotations(s)]
    )
    return path


LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]


def game_value(board):
    """Chấm điểm bàn Tic-Tac-Toe theo góc nhìn người chơi X.

    board lưu chín ô theo thứ tự hàng, dùng dấu chấm cho ô trống.
    Duyệt các bộ ba chỉ số mô tả hàng, cột và đường chéo thắng.
    Nếu có ba quân giống nhau, trả 1 khi X thắng hoặc -1 khi O thắng.
    Trả 0 nếu chưa tìm được hàng thắng, bao gồm trường hợp hòa.
    """
    for a, b, c in LINES:
        if board[a] == board[b] == board[c] != ".":
            return 1 if board[a] == "X" else -1
    return 0


def game_moves(board):
    """Sinh các nước đi hợp lệ của lượt tiếp theo trên bàn mẫu.

    Xác định quân cần đặt từ số quân X và O đang có.
    Bàn đã có người thắng sẽ không sinh thêm nước đi.
    Với mỗi ô trống, tạo chuỗi bàn mới bằng cách thay riêng ô đó.
    Mỗi kết quả là (chỉ số ô, bàn sau nước đi) cho thuật toán Minimax.
    """
    mark = "X" if board.count("X") == board.count("O") else "O"
    choices = []
    if not game_value(board):
        for i, square in enumerate(board):
            if square == ".":
                choices.append((i, board[:i] + mark + board[i + 1 :]))
    return choices


if __name__ == "__main__":
    graph = {"S": ["A", "B"], "A": ["G"], "B": ["G"], "G": []}
    print("BFS:", bfs("S", lambda u: u == "G", graph.__getitem__))
    print("Maze:", solve_maze([[1,1],[0,1]], (0,0), [(1,1)])[:2])
