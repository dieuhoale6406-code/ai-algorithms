from search.algorithms.minimax import minimax

LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]


def value(board):
    for a, b, c in LINES:
        if board[a] == board[b] == board[c] != ".":
            return 1 if board[a] == "X" else -1
    return 0


def moves(board):
    mark = "X" if board.count("X") == board.count("O") else "O"
    if not value(board):
        for i, square in enumerate(board):
            if square == ".":
                yield i, board[:i] + mark + board[i + 1 :]


if __name__ == "__main__":
    board = "XX.OO...."
    for prune in (False, True):
        print(
            "Cắt tỉa:",
            prune,
            "| điểm, ô chọn:",
            minimax(board, moves, value, 5, prune=prune),
        )
