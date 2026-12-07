import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from search.algorithms.bfs_dfs import bfs, depth_limited, dfs, iterative_deepening
from search.algorithms.cost_search import astar, ucs
from search.algorithms.hill_climbing import hill_climb
from search.algorithms.minimax import minimax
from search.examples.game_tree import moves, value
from search.examples.matrix_rotation import rotations, score, solve
from search.examples.maze import castle, visit_all
from search.examples.sliding_puzzle import solve as puzzle
from search.examples.water_jugs import solve as jugs


class SearchTests(unittest.TestCase):
    def test_depth_and_cycles(self):
        graph = {"S": ["A", "B"], "A": ["B"], "B": ["S", "G"], "G": []}
        args = ("S", lambda x: x == "G", graph.__getitem__)
        self.assertEqual(bfs(*args)[0], ["S", "B", "G"])
        self.assertEqual(dfs(*args)[0], ["S", "A", "B", "G"])
        self.assertEqual(depth_limited(*args, 1)[0], [])
        self.assertEqual(iterative_deepening(*args, 2)[0], ["S", "B", "G"])

    def test_astar_reopens_for_inconsistent_admissible_h(self):
        graph = {"S": [("A", 3), ("B", 1)], "B": [("A", 1)], "A": [("G", 2)], "G": []}
        h = {"S": 0, "B": 3, "A": 0, "G": 0}
        args = ("S", lambda s: s == "G", graph.__getitem__)
        self.assertEqual(astar(*args, h.__getitem__)[:2], (["S", "B", "A", "G"], 4))
        self.assertEqual(ucs(*args)[1], 4)

    def test_unreachable_and_origin(self):
        self.assertEqual(bfs(0, lambda n: n == 1, lambda _: []), ([], [0]))
        self.assertEqual(ucs(None, lambda n: n is None, lambda _: [])[:2], ([None], 0))
        with self.assertRaises(ValueError):
            ucs(0, lambda n: n == 1, lambda _: [(1, -1)])

    def test_castle_csv(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "out.csv"
            path = castle(Path(__file__).parents[1] / "examples/castle.csv", out)
            self.assertEqual(len(path), 3)
            self.assertEqual(out.read_text().splitlines(), ["3", "3,3", "3,4", "3,5"])
            inp = Path(folder) / "wall.csv"
            inp.write_text("3,2,2\n0,0,0\n0,1,0\n0,0,0\n")
            self.assertEqual(castle(inp, out), [])
            self.assertEqual(out.read_text().strip(), "-1")

    def test_domains(self):
        self.assertEqual(visit_all([[1, 1, 1]], (0, 1), [(0, 0), (0, 2)])[1], 3)
        self.assertEqual(jugs([9, 7], 4)[1], 7)
        self.assertEqual(jugs([2, 4], 1)[0], [])
        self.assertEqual(puzzle([1, 2, 3, 4, 5, 6, 0, 7, 8])[1], 2)
        self.assertEqual(puzzle([2, 1, 3, 4, 5, 6, 7, 8, 0])[0], [])

    def test_rotation_and_fallback(self):
        solved = ((1, 1, 2, 2), (3, 3, 4, 4), (5, 5, 6, 6), (7, 7, 8, 8))
        board = next(b for b, _ in rotations(solved) if score(b) < 8)
        path = solve(board)
        self.assertEqual((len(path) - 1, score(path[-1])), (1, 8))
        diagonal = ((1, 2), (2, 1))
        self.assertEqual(solve(diagonal), [diagonal])

    def test_games(self):
        for prune in [False, True]:
            self.assertEqual(minimax("XX.OO....", moves, value, 5, prune=prune), (1, 2))
        self.assertEqual(
            hill_climb(1, lambda x: [x - 1, x + 1], lambda x: -((x - 3) ** 2)),
            [1, 2, 3],
        )
