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
    """Chấm điểm bàn Tic-Tac-Toe theo góc nhìn người chơi X.

    board lưu chín ô theo thứ tự hàng, dùng dấu chấm cho ô trống.
    Duyệt các bộ ba chỉ số mô tả hàng, cột và đường chéo thắng.
    Nếu có ba quân giống nhau, trả 1 khi X thắng hoặc -1 khi O thắng.
    Trả 0 nếu chưa tìm được hàng thắng, bao gồm trường hợp hòa.
    """
    for a, b, c in LINES:
        if board[a] == board[b] == board[c] != ".":
            return 1 if board[a] == "X" else -1
    return 0


def moves(board):
    """Sinh các nước đi hợp lệ của lượt tiếp theo trên bàn mẫu.

    Xác định quân cần đặt từ số quân X và O đang có.
    Bàn đã có người thắng sẽ không sinh thêm nước đi.
    Với mỗi ô trống, tạo chuỗi bàn mới bằng cách thay riêng ô đó.
    Mỗi kết quả là (chỉ số ô, bàn sau nước đi) cho thuật toán Minimax.
    """
    mark = "X" if board.count("X") == board.count("O") else "O"
    choices = []
    if not value(board):
        for i, square in enumerate(board):
            if square == ".":
                choices.append((i, board[:i] + mark + board[i + 1 :]))
    return choices


if __name__ == "__main__":
    board = "XX.OO...."
    for prune in (False, True):
        print(
            "Cắt tỉa:",
            prune,
            "| điểm, ô chọn:",
            minimax(board, moves, value, 5, prune=prune),
        )
