from search import astar, bfs, dfs, greedy, ucs

if __name__ == "__main__":
    graph = {"S": [("A", 3), ("B", 1)], "B": [("A", 1)], "A": [("G", 2)], "G": []}
    h = {"S": 0, "B": 3, "A": 0, "G": 0}
    goal = lambda u: u == "G"
    neighbors = lambda u: [v for v, cost in graph[u]]
    for method in (bfs, dfs):
        print(method.__name__, method("S", goal, neighbors))
    print("UCS:", ucs("S", goal, graph.__getitem__))
    print("Greedy:", greedy("S", goal, graph.__getitem__, h.__getitem__))
    print("A*:", astar("S", goal, graph.__getitem__, h.__getitem__))
