from search.algorithms.bfs_dfs import bfs, dfs, iterative_deepening
from search.algorithms.cost_search import astar, greedy, ucs

if __name__ == "__main__":
    edges = {"S": [("A", 4), ("B", 1)], "B": [("A", 1)], "A": [("G", 2)], "G": []}
    h = {"S": 3, "A": 1, "B": 2, "G": 0}

    def neighbors(s):
        return [nxt for nxt, cost in edges[s]]

    def goal(s):
        return s == "G"

    print("BFS:", bfs("S", goal, neighbors))
    print("DFS:", dfs("S", goal, neighbors))
    print("IDS:", iterative_deepening("S", goal, neighbors, 3))
    print("UCS:", ucs("S", goal, edges.__getitem__))
    for algorithm in (greedy, astar):
        print(
            algorithm.__name__, algorithm("S", goal, edges.__getitem__, h.__getitem__)
        )
