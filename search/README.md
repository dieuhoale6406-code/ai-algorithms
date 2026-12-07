# Tìm kiếm

**Học theo thứ tự**: BFS → UCS → A* → Minimax. Sau khi chạy ví dụ đồ thị, thử đổi một trọng số cạnh và quan sát đường đi của BFS so với UCS. Ví dụ ban đầu, BFS chọn S–A–G có hai cạnh; UCS chọn S–B–A–G có chi phí 4.

| Dấu hiệu trong đề | Mở mã | Ví dụ |
|---|---|---|
| Cần ít bước, duyệt sâu hoặc giới hạn độ sâu | [BFS, DFS, DLS, IDS](algorithms/bfs_dfs.py) | [Đồ thị](examples/graph.py) |
| Có chi phí cạnh hoặc hàm h | [UCS, Greedy, A*](algorithms/cost_search.py) | [Mê cung, lâu đài, nhiều đích](examples/maze.py), [gáo nước](examples/water_jugs.py), [xoay ma trận](examples/matrix_rotation.py), [bảng trượt](examples/sliding_puzzle.py) |
| Chọn hàng xóm làm điểm tăng | [Leo đồi](algorithms/hill_climbing.py) | Thử score(x) = −(x−3)² với hai hàng xóm x−1 và x+1 |
| MAX và MIN đi luân phiên | [Minimax và Alpha–Beta](algorithms/minimax.py) | [Tic-Tac-Toe](examples/game_tree.py) |

Chạy từ thư mục gốc:

```shell
python -m search.examples.graph
python -m search.examples.maze --castle search/examples/castle.csv A_out.csv
python -m unittest discover -s search/tests -v
```

BFS/DFS trả `(path, order)`. UCS, Greedy và A* trả `(path, cost, order)`. Để đổi bài, viết lại hàm sinh hàng xóm và kiểm tra đích. Trạng thái đưa vào dict/set phải hash được, ví dụ tuple cho ma trận và frozenset cho tập mục tiêu còn lại.
