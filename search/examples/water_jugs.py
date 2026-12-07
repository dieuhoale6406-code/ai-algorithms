"""Múc đúng M lít vào bể. Một lần đổ vào bể phải đổ hết lượng trong gáo."""

import sys
from math import ceil

from search.algorithms.cost_search import astar


def solve(capacities, target):
    if not capacities or min(capacities) <= 0 or target < 0:
        raise ValueError("Cần dung tích dương và mục tiêu không âm")

    def moves(state):
        cups, tank = state
        for i, amount in enumerate(cups):

            def changed(value, index=i):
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
