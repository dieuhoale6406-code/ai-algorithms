"""Múc đúng M lít vào bể. Một lần đổ vào bể phải đổ hết lượng trong gáo."""

import sys
from math import ceil

from search.algorithms.cost_search import astar


def solve(capacities, target):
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


if __name__ == "__main__":
    target, *capacities = map(int, sys.argv[1:] or ["4", "9", "7"])
    path, cost, _ = solve(capacities, target)
    print("Số bước:", cost, "| (lượng trong các gáo, lượng trong bể):", path)
