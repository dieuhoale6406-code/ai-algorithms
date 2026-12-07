"""Cây hai người chơi. evaluate luôn cho điểm theo góc nhìn của MAX."""

from math import inf


def minimax(state, children, evaluate, depth, maximizing=True, prune=True):
    """children sinh (nước đi, trạng thái). Lá sinh danh sách rỗng."""
    if depth < 0:
        raise ValueError("depth phải >= 0")

    def visit(node, left, is_max, alpha, beta):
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
