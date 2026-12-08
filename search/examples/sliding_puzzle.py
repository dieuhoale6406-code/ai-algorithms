"""A* cho bảng trượt n × n. Số 0 là ô trống."""

from math import isqrt

from search.algorithms.cost_search import astar


def solve(tiles):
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


if __name__ == "__main__":
    print(solve([1, 2, 3, 4, 5, 6, 0, 7, 8])[:2])
