"""A* cho bảng trượt n × n. Số 0 là ô trống."""

from math import isqrt

from search.algorithms.cost_search import astar


def solve(tiles):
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
        hole = state.index(0)
        r, c = divmod(hole, n)
        for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= y < n and 0 <= x < n:
                other = y * n + x
                result = list(state)
                result[hole], result[other] = result[other], result[hole]
                yield tuple(result), 1

    def heuristic(state):
        total = 0
        for i, tile in enumerate(state):
            if tile:
                r, c = divmod(i, n)
                y, x = divmod(tile - 1, n)
                total += abs(r - y) + abs(c - x)
        return total

    return astar(board, lambda s: s == target, neighbors, heuristic)


if __name__ == "__main__":
    print(solve([1, 2, 3, 4, 5, 6, 0, 7, 8])[:2])
