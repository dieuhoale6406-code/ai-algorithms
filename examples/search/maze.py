import csv
from math import dist

from search import astar, bfs, dfs, greedy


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
    BFS/DFS dùng các ô kề, Greedy/A* dùng thêm heuristic tới đích gần nhất.
    Từng cạnh hợp lệ có chi phí 1 khi bước sang ô liền kề.
    Cả bốn thuật toán trả (đường đi, số bước, thứ tự duyệt).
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

    if algorithm in (bfs, dfs):
        cells = lambda pos: [q for q, cost in neighbors(pos)]
        path, order = algorithm(start, goals.__contains__, cells)
        return path, len(path) - 1 if path else float("inf"), order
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



if __name__ == "__main__":
    # Ví dụ ngắn: 1 là đường, 0 là tường, mỗi bước đi bốn hướng tốn 1.
    grid = [[1,1,1],[1,0,1],[1,1,1]]
    start, target = (0,0), (2,0)

    def manhattan(pos):
        """Ước lượng số bước từ pos đến target bằng khoảng cách Manhattan.
        pos và target đều là (hàng, cột).
        Cộng độ lệch hàng với độ lệch cột.
        Ví dụ từ (0,0) tới (2,0) có h=2.
        Đây chính là hàm heuristic truyền vào A* hoặc Greedy.
        """
        return abs(pos[0] - target[0]) + abs(pos[1] - target[1])

    goal = lambda pos: pos == target
    neighbors = lambda pos: [(q, 1) for q in around(grid, pos)]
    path, cost, order = astar(start, goal, neighbors, manhattan)
    print("Manhattan at start:", manhattan(start))
    print("Direct A*:", path, "| steps:", cost, "| order:", order)

    # So sánh thêm bốn thuật toán qua hàm giải mê cung.
    for algorithm in (bfs, dfs, greedy, astar):
        path, cost, order = solve_maze(grid, start, [target], algorithm=algorithm)
        print(algorithm.__name__, "| path:", path, "| steps:", cost, "| order:", order)
    print("All goals:", visit_all(grid, (0,0), [(0,2),(2,2)])[1])
