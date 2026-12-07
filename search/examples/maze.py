"""Tìm đích, thoát ra biên hoặc đi qua nhiều mục tiêu như Pacman."""

import argparse
import csv
from math import dist

from search.algorithms.cost_search import astar, greedy


def around(grid, pos):
    r, c = pos
    for i, j in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
        if 0 <= i < len(grid) and 0 <= j < len(grid[0]) and grid[i][j]:
            yield (i, j)


def solve(grid, start, goals, algorithm=astar, metric="manhattan", walls=()):
    goals = set(goals)
    blocked = {frozenset(edge) for edge in walls}
    if not goals or not grid[start[0]][start[1]]:
        return [], float("inf"), []

    def heuristic(pos):
        if metric == "euclid":
            return min(dist(pos, g) for g in goals)
        return min(abs(pos[0] - r) + abs(pos[1] - c) for r, c in goals)

    def neighbors(pos):
        for q in around(grid, pos):
            if frozenset((pos, q)) not in blocked:
                yield q, 1

    return algorithm(start, goals.__contains__, neighbors, heuristic)


def visit_all(grid, start, goals):
    """Trạng thái có cả vị trí và tập thức ăn/góc chưa ghé."""

    def neighbors(state):
        pos, remaining = state
        for q in around(grid, pos):
            yield (q, remaining - {q}), 1

    def heuristic(state):
        (r, c), remaining = state
        return max((abs(r - i) + abs(c - j) for i, j in remaining), default=0)

    return astar(
        (start, frozenset(goals) - {start}), lambda s: not s[1], neighbors, heuristic
    )


def castle(input_path, output_path, base=1):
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
