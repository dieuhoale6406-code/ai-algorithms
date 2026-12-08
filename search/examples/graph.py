from search.algorithms.bfs_dfs import bfs, dfs, iterative_deepening
from search.algorithms.cost_search import astar, greedy, ucs

if __name__ == "__main__":
    edges = {"S": [("A", 4), ("B", 1)], "B": [("A", 1)], "A": [("G", 2)], "G": []}
    h = {"S": 3, "A": 1, "B": 2, "G": 0}

    def neighbors(s):
        """Lấy các đỉnh kề của s trong đồ thị minh họa.

        Mỗi cạnh trong edges chứa một đỉnh đích và một trọng số.
        BFS, DFS và IDS ở ví dụ này chỉ cần tên đỉnh kế tiếp.
        Giữ nguyên thứ tự khai báo cạnh để có thể so thứ tự duyệt.
        Trả danh sách đỉnh kề, có thể rỗng nếu s là đỉnh lá.
        """
        return [nxt for nxt, cost in edges[s]]

    def goal(s):
        """Kiểm tra điều kiện kết thúc cho ví dụ đồ thị.

        Đầu vào s là tên đỉnh đang được xét.
        Ví dụ chọn đỉnh có tên G làm mục tiêu duy nhất.
        Các thuật toán dùng chung phép kiểm tra để kết quả có thể đối chiếu.
        Trả True khi s trùng đỉnh G và False ở mọi đỉnh khác.
        """
        return s == "G"

    print("BFS:", bfs("S", goal, neighbors))
    print("DFS:", dfs("S", goal, neighbors))
    print("IDS:", iterative_deepening("S", goal, neighbors, 3))
    print("UCS:", ucs("S", goal, edges.__getitem__))
    for algorithm in (greedy, astar):
        print(
            algorithm.__name__, algorithm("S", goal, edges.__getitem__, h.__getitem__)
        )
