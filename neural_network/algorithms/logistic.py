"""Một neuron sigmoid. dot + bias → output → delta → cập nhật."""

from math import exp, log1p

from data_tools import numeric_rows


def sigmoid(z):
    small = exp(-abs(z))
    return 1 / (1 + small) if z >= 0 else small / (1 + small)


def linear(x, weights, bias):
    return sum(v * w for v, w in zip(x, weights, strict=True)) + bias


def softmax(scores):
    peak = max(scores)
    values = [exp(z - peak) for z in scores]
    total = sum(values)
    return [v / total for v in values]


def binary_loss(z, y):
    """Binary cross-entropy tính từ logit, ổn định cả khi |z| lớn."""
    return max(z, 0) - y * z + log1p(exp(-abs(z)))


def neuron_step(x, y, weights, bias, rate, loss="squared"):
    z = linear(x, weights, bias)
    o = sigmoid(z)
    if loss == "squared":
        delta = 2 * (o - y) * o * (1 - o)
    elif loss == "bce":
        delta = o - y
    else:
        raise ValueError("loss phải là squared hoặc bce")
    updated = [w - rate * delta * v for w, v in zip(weights, x)]
    return updated, bias - rate * delta


def train_binary(X, y, epochs=200, rate=0.1, loss="bce"):
    X = numeric_rows(X)
    if len(y) != len(X) or any(v not in (0, 1) for v in y):
        raise ValueError("Cần một nhãn 0/1 cho mỗi dòng")
    weights = [0.0] * len(X[0])
    bias = 0.0
    for _ in range(epochs):
        for row, target in zip(X, y):
            weights, bias = neuron_step(row, target, weights, bias, rate, loss)
    return weights, bias


def one_vs_rest(X, labels, **options):
    return {
        c: train_binary(X, [int(y == c) for y in labels], **options)
        for c in dict.fromkeys(labels)
    }


def predict_ovr(row, models):
    return max(models, key=lambda c: linear(row, *models[c]))
