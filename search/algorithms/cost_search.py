"""UCS, Greedy và A* dùng chung hàng đợi. neighbors(s) sinh (trạng thái, chi phí)."""

from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite

from search.algorithms.bfs_dfs import path_to


def best_first(start, goal, neighbors, heuristic, mode="astar"):
    def priority(g, state):
        if mode == "ucs":
            return g
        if mode == "greedy":
            return heuristic(state)
        return g + heuristic(state)

    if mode not in ("ucs", "greedy", "astar"):
        raise ValueError("Chọn ucs, greedy hoặc astar")
    ticket = count()
    queue = [(priority(0, start), next(ticket), 0, start)]
    cost = {start: 0}
    parent = {start: start}
    order = []
    while queue:
        _, _, g, state = heappop(queue)
        if g != cost[state]:
            continue
        order.append(state)
        if goal(state):
            return path_to(parent, state), g, order
        for nxt, step in neighbors(state):
            if not isfinite(step) or step < 0:
                raise ValueError("Chi phí cạnh phải hữu hạn và không âm")
            new_g = g + step
            if new_g < cost.get(nxt, inf):
                cost[nxt] = new_g
                parent[nxt] = state
                heappush(queue, (priority(new_g, nxt), next(ticket), new_g, nxt))
    return [], inf, order


def ucs(start, goal, neighbors):
    return best_first(start, goal, neighbors, lambda _: 0, "ucs")


def greedy(start, goal, neighbors, heuristic):
    return best_first(start, goal, neighbors, heuristic, "greedy")


def astar(start, goal, neighbors, heuristic):
    return best_first(start, goal, neighbors, heuristic)
