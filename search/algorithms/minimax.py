"""Cây hai người chơi. evaluate luôn cho điểm theo góc nhìn của MAX."""

from math import inf


def minimax(state, children, evaluate, depth, maximizing=True, prune=True):
    """Chọn nước đi trên cây trò chơi hai người theo Minimax.

    children sinh cặp (nước đi, trạng thái con) của bên đang chơi.
    evaluate chấm điểm theo góc nhìn MAX khi gặp lá hoặc hết độ sâu.
    maximizing xác định lượt đầu, prune bật hoặc tắt cắt tỉa Alpha–Beta.
    Trả (điểm, nước đi tốt nhất), với nước đi None tại nút được chấm trực tiếp.
    """
    if depth < 0:
        raise ValueError("depth phải >= 0")

    def visit(node, left, is_max, alpha, beta):
        """Tính giá trị của một nút và nước đi tương ứng bằng đệ quy.

        left là độ sâu còn lại, is_max xác định lấy điểm lớn nhất hay nhỏ nhất.
        Nút hết độ sâu hoặc không có nước đi được chấm bằng evaluate.
        Sau mỗi con, cập nhật điểm tốt nhất và cận alpha hoặc beta.
        Nếu bật cắt tỉa, dừng xét các con còn lại khi alpha đạt hoặc vượt beta.
        """
        moves = list(children(node)) if left else []
        if not moves:
            return evaluate(node), None
        best = -inf if is_max else inf
        action = None
        for move, child in moves:
            score, _ = visit(child, left - 1, not is_max, alpha, beta)
            if (is_max and score > best) or (not is_max and score < best):
                best, action = score, move
            if is_max:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if prune and alpha >= beta:
                break
        return best, action

    return visit(state, depth, maximizing, -inf, inf)
