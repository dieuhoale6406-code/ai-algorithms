import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.search.game_tree import game_moves as moves
from examples.search.game_tree import game_value as value
from examples.search.matrix_rotation import rotations, score
from examples.search.matrix_rotation import solve_rotation as solve
from examples.search.maze import castle, solve_maze, visit_all
from examples.search.sliding_puzzle import solve_puzzle as puzzle
from examples.search.water_jugs import solve_jugs as jugs
from search import (
    astar,
    bfs,
    depth_limited,
    dfs,
    greedy,
    hill_climb,
    iterative_deepening,
    minimax,
    ucs,
)


class SearchTests(unittest.TestCase):
    def test_maze_algorithms(self):
        """Đối chiếu bốn cách tìm đường trên cùng mê cung.
        Lưới vòng cho DFS đi theo nhánh dài hơn BFS và A*.
        Kiểm tra chi phí bằng số cạnh của đường và lượt cuối là đích.
        Dùng vách chặn để thử cả BFS/DFS với cạnh bị loại.
        Khi đã ở đích cần 0 bước, khi đích bị chặn trả đường rỗng.
        """
        grid = [[1,1,1],[1,0,1],[1,1,1]]
        for method in (bfs, dfs, greedy, astar):
            path, cost, order = solve_maze(grid, (0,0), [(2,0)], algorithm=method)
            self.assertEqual(cost, 6 if method is dfs else 2)
            self.assertEqual(cost, len(path)-1)
            self.assertEqual(order[-1], (2,0))
            self.assertEqual(solve_maze(grid, (0,0), [(0,0)], algorithm=method), ([(0,0)], 0, [(0,0)]))
            path, cost, _ = solve_maze(grid, (0,0), [(2,0)], algorithm=method, walls=[((0,0),(1,0))])
            self.assertEqual(cost, 6)
            self.assertEqual(len(path), 7)
            self.assertEqual(solve_maze([[1,0,1]], (0,0), [(0,2)], algorithm=method)[0:2], ([], float("inf")))

    def test_depth_and_cycles(self):
        """Kiểm tra các chiến lược tìm kiếm trên đồ thị nhỏ có chu trình.

        Ấn định thứ tự cạnh để so đường đi theo chiều rộng và chiều sâu.
        BFS phải lấy đường ngắn hơn, DFS đi theo nhánh được duyệt trước.
        Giới hạn một cạnh chưa đủ để tới đích nên DLS trả đường rỗng.
        IDS tăng đến hai cạnh phải tìm lại được đường ngắn.
        """
        graph = {"S": ["A", "B"], "A": ["B"], "B": ["S", "G"], "G": []}
        args = ("S", lambda x: x == "G", graph.__getitem__)
        self.assertEqual(bfs(*args)[0], ["S", "B", "G"])
        self.assertEqual(dfs(*args)[0], ["S", "A", "B", "G"])
        self.assertEqual(depth_limited(*args, 1)[0], [])
        self.assertEqual(iterative_deepening(*args, 2)[0], ["S", "B", "G"])
        # B hết độ sâu khi tới qua A, nhưng vẫn đi tiếp được khi tới từ S.
        self.assertEqual(
            depth_limited(*args, 2),
            (["S", "B", "G"], ["S", "A", "B", "B", "G"]),
        )
        self.assertEqual(dfs("S", lambda _: False, graph.__getitem__)[1], ["S", "A", "B", "G"])

    def test_astar_reopens_for_inconsistent_admissible_h(self):
        """Kiểm tra A* khi heuristic là cận dưới nhưng thiếu tính nhất quán.

        Đồ thị cho phép tới A trực tiếp hoặc qua B với chi phí thấp hơn.
        Lần xét A đầu tiên có thể chưa dùng đường rẻ nhất.
        A* phải xét lại khi có đường tốt hơn và trả đường S–B–A–G.
        So chi phí cuối bằng 4 với kết quả UCS trên cùng đồ thị.
        """
        graph = {"S": [("A", 3), ("B", 1)], "B": [("A", 1)], "A": [("G", 2)], "G": []}
        h = {"S": 0, "B": 3, "A": 0, "G": 0}
        args = ("S", lambda s: s == "G", graph.__getitem__)
        self.assertEqual(astar(*args, h.__getitem__)[:2], (["S", "B", "A", "G"], 4))
        self.assertEqual(ucs(*args)[1], 4)

    def test_unreachable_and_origin(self):
        """Kiểm tra ba tình huống biên của tìm kiếm đồ thị.

        BFS ở nút cô lập phải trả đường rỗng cùng thứ tự thăm đúng một nút.
        Khi xuất phát đã là đích, UCS phải trả đường chỉ có một phần tử.
        Dùng None làm trạng thái trong trường hợp đó để kiểm tra truy vết.
        Thử thêm cạnh âm và yêu cầu UCS từ chối chi phí không hợp lệ.
        """
        self.assertEqual(bfs(0, lambda n: n == 1, lambda _: []), ([], [0]))
        self.assertEqual(ucs(None, lambda n: n is None, lambda _: [])[:2], ([None], 0))
        with self.assertRaises(ValueError):
            ucs(0, lambda n: n == 1, lambda _: [(1, -1)])

    def test_castle_csv(self):
        """Kiểm tra quy ước xuất tệp của bài thoát khỏi lâu đài.

        Chạy mẫu có đường ra và kiểm tra đường gồm ba ô.
        Đối chiếu từng dòng CSV, gồm cả tọa độ đầu và ô cửa ra.
        Tạo thêm lâu đài có phòng giữa bị bịt kín trong thư mục tạm.
        Khi không thoát được, kết quả phải là đường rỗng và tệp chứa -1.
        """
        with TemporaryDirectory() as folder:
            out = Path(folder) / "out.csv"
            path = castle(Path(__file__).parents[1] / "data/castle.csv", out)
            self.assertEqual(len(path), 3)
            self.assertEqual(out.read_text().splitlines(), ["3", "3,3", "3,4", "3,5"])
            inp = Path(folder) / "wall.csv"
            inp.write_text("3,2,2\n0,0,0\n0,1,0\n0,0,0\n")
            self.assertEqual(castle(inp, out), [])
            self.assertEqual(out.read_text().strip(), "-1")

    def test_domains(self):
        """Kiểm tra tìm kiếm trên ba cách biểu diễn trạng thái.

        Trong lưới một hàng, đi qua cả hai đầu cần đúng ba bước từ giữa.
        Đối chiếu bài múc nước có nghiệm và mục tiêu bất khả đạt.
        Cho bảng trượt gần đích để kiểm tra số bước tối ưu bằng hai.
        Đổi vị trí hai quân để kiểm tra phát hiện bảng trượt vô nghiệm.
        """
        self.assertEqual(visit_all([[1, 1, 1]], (0, 1), [(0, 0), (0, 2)])[1], 3)
        self.assertEqual(jugs([9, 7], 4)[1], 7)
        self.assertEqual(jugs([2, 4], 1)[0], [])
        self.assertEqual(puzzle([1, 2, 3, 4, 5, 6, 0, 7, 8])[1], 2)
        self.assertEqual(puzzle([2, 1, 3, 4, 5, 6, 7, 8, 0])[0], [])

    def test_rotation_and_fallback(self):
        """Kiểm tra thứ tự ưu tiên điểm số rồi đến số lần xoay.

        Tạo một bảng cách bảng đủ tám cặp đúng một lần xoay.
        Lời giải phải khôi phục mức điểm tám bằng đúng một bước.
        Ở bảng chéo 2 × 2, mọi phép xoay toàn bảng vẫn giữ điểm 0.
        Kết quả tốt nhất lúc đó phải là bảng ban đầu với số lần xoay bằng 0.
        """
        solved = ((1, 1, 2, 2), (3, 3, 4, 4), (5, 5, 6, 6), (7, 7, 8, 8))
        board = next(b for b, _ in rotations(solved) if score(b) < 8)
        path = solve(board)
        self.assertEqual((len(path) - 1, score(path[-1])), (1, 8))
        diagonal = ((1, 2), (2, 1))
        self.assertEqual(solve(diagonal), [diagonal])

    def test_games(self):
        """Kiểm tra kết quả tìm kiếm đối kháng và leo đồi.

        Với bàn Tic-Tac-Toe đã cho, X thắng ngay khi chọn ô số 2.
        Đối chiếu cùng điểm và cùng nước đi khi bật hoặc tắt cắt tỉa.
        Với leo đồi, thử hàm điểm có cực đại tại số nguyên 3.
        Xuất phát ở 1 và xét hai hàng xóm phải cho đường đi 1, 2, 3.
        """
        for prune in [False, True]:
            self.assertEqual(minimax("XX.OO....", moves, value, 5, prune=prune), (1, 2))
        self.assertEqual(
            hill_climb(1, lambda x: [x - 1, x + 1], lambda x: -((x - 3) ** 2)),
            [1, 2, 3],
        )
