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
        """Sinh các thao tác hợp lệ từ một trạng thái của bài múc nước.

        Thử đổ đầy từng gáo, vứt hết nước hoặc đổ hết gáo vào bể.
        Chỉ đổ vào bể khi thao tác đó không làm vượt target.
        Khi chuyển giữa hai gáo, dừng lúc gáo nguồn cạn hoặc gáo đích đầy.
        Mỗi kết quả gồm trạng thái mới và chi phí một thao tác.
        """
        cups, tank = state
        for i, amount in enumerate(cups):

            def changed(value, index=i):
                """Tạo bản sao lượng nước trong các gáo sau khi thay một gáo.

                index là gáo đang được xét, mặc định lấy từ vòng lặp hiện tại.
                Chép tuple cups sang danh sách để có thể gán một phần tử.
                Thay lượng nước ở index bằng value và giữ nguyên các gáo khác.
                Trả tuple mới để dùng làm một phần của trạng thái trong A*.
                """
                row = list(cups)
                row[index] = value
                return tuple(row)

            if amount < capacities[i]:
                yield (changed(capacities[i]), tank), 1
            if amount:
                yield (changed(0), tank), 1
                if tank + amount <= target:
                    yield (changed(0), tank + amount), 1
            for j, other in enumerate(cups):
                poured = min(amount, capacities[j] - other)
                if i != j and poured:
                    row = list(cups)
                    row[i] -= poured
                    row[j] += poured
                    yield (tuple(row), tank), 1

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
