"""Cây hai người chơi. evaluate luôn cho điểm theo góc nhìn của MAX."""

from math import inf


def minimax(state, children, evaluate, depth, maximizing=True, prune=True, *, bounds=(-inf, inf)):
    """Chọn nước đi trên cây trò chơi hai người theo Minimax.

    children sinh cặp (nước đi, trạng thái con) của bên đang chơi.
    evaluate chấm điểm theo góc nhìn MAX khi gặp lá hoặc hết độ sâu.
    maximizing xác định lượt đầu, prune bật hoặc tắt cắt tỉa Alpha–Beta.
    Trả (điểm, nước đi tốt nhất), với nước đi None tại nút được chấm trực tiếp.
    """
    if depth < 0:
        raise ValueError("depth phải >= 0")
    moves = list(children(state)) if depth else []
    if not moves:
        return evaluate(state), None
    alpha, beta = bounds
    best, action = (-inf if maximizing else inf), None
    for move, child in moves:
        score, _ = minimax(child, children, evaluate, depth - 1, not maximizing, prune, bounds=(alpha, beta))
        if (maximizing and score > best) or (not maximizing and score < best):
            best, action = score, move
        if maximizing:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if prune and alpha >= beta:
            break
    return best, action
