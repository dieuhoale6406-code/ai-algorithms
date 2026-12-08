"""Tìm đích, thoát ra biên hoặc đi qua nhiều mục tiêu như Pacman."""

import argparse
import csv
from math import dist

from search.algorithms.cost_search import astar, greedy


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


def solve(grid, start, goals, algorithm=astar, metric="manhattan", walls=()):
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
    path, _, _ = solve(grid, start, exits, metric="euclid")
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([len(path) if path else -1])
        writer.writerows((i + base, j + base) for i, j in path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--castle", nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--base", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    if args.castle:
        source, destination = args.castle
        print(castle(source, destination, args.base))
    else:
        grid = [[1, 1, 1], [0, 1, 0], [1, 1, 1]]
        for search in (greedy, astar):
            print(search.__name__, solve(grid, (0, 0), [(2, 2)], search))
        print("Qua hết mục tiêu:", visit_all(grid, (0, 0), {(0, 2), (2, 2)})[1])
