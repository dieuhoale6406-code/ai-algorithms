"""Bảng nhỏ: tối đa điểm cặp kề nhau, sau đó tối thiểu bước xoay."""

from collections import Counter
from itertools import pairwise
from math import ceil

import numpy as np

from search.algorithms.bfs_dfs import bfs
from search.algorithms.cost_search import astar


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


def solve(matrix):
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


if __name__ == "__main__":
    board = ((1, 2, 1, 2), (3, 3, 4, 4), (5, 5, 6, 6), (7, 7, 8, 8))
    path = solve(board)
    print("Điểm:", score(path[-1]), "Số lần xoay:", len(path) - 1)
    for old, new in pairwise(path):
        for result, move in rotations(old):
            if result == new:
                print(move, new)
                break
