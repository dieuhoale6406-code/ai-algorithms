"""Mạng phân loại nhiều lớp. Lớp ẩn tanh, đầu ra softmax, loss cross-entropy."""

from itertools import pairwise
from math import exp, log, sqrt, tanh
from random import Random

from data_tools import numeric_rows
from neural_network.algorithms.logistic import linear, softmax


def initialize(sizes, seed=0):
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("Cần kích thước dương cho mỗi lớp")
    rng = Random(seed)
    layers = []
    for inputs, outputs in pairwise(sizes):
        limit = sqrt(6 / (inputs + outputs))
        weights = [
            [rng.uniform(-limit, limit) for _ in range(inputs)] for _ in range(outputs)
        ]
        layers.append((weights, [0.0] * outputs))
    return layers


def forward(layers, row):
    activations = [row]
    for i, (weights, biases) in enumerate(layers):
        logits = [linear(activations[-1], w, b) for w, b in zip(weights, biases)]
        if i == len(layers) - 1:
            activations.append(softmax(logits))
        else:
            activations.append([tanh(z) for z in logits])
    return activations, logits


def backward(layers, activations, target):
    """Tính hết gradient bằng trọng số cũ trước khi cập nhật."""
    delta = activations[-1].copy()
    delta[target] -= 1
    gradients = []
    for i in reversed(range(len(layers))):
        prev = activations[i]
        dw = [[d * x for x in prev] for d in delta]
        gradients.append((dw, delta))
        if i:
            weights, _ = layers[i]
            delta = [
                (1 - a * a) * sum(w[j] * d for w, d in zip(weights, delta))
                for j, a in enumerate(prev)
            ]
    return gradients[::-1]


def cross_entropy(logits, target):
    top = max(logits)
    return (top - logits[target]) + log(sum(exp(z - top) for z in logits))


def fit(X, y, hidden=(8,), epochs=150, rate=0.05, seed=0, batch_size=1, momentum=0.0):
    """batch_size=1 cho SGD, bằng số mẫu cho batch GD. Nhãn có thể là chuỗi."""
    X = numeric_rows(X)
    if len(y) != len(X) or epochs < 1 or batch_size < 1 or rate <= 0:
        raise ValueError("Kiểm tra X, y, epochs, batch_size và rate")
    if not 0 <= momentum < 1:
        raise ValueError("momentum phải nằm trong [0, 1)")
    classes = list(dict.fromkeys(y))
    if len(classes) < 2:
        raise ValueError("Train cần ít nhất hai lớp")
    index = {label: i for i, label in enumerate(classes)}
    layers = initialize([len(X[0]), *hidden, len(classes)], seed)

    def zeros():
        return [
            ([[0.0] * len(w) for w in weights], [0.0] * len(b)) for weights, b in layers
        ]

    velocity = zeros()
    order = list(range(len(X)))
    rng = Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(X), batch_size):
            batch = order[start : start + batch_size]
            sums = zeros()
            for idx in batch:
                activations, _ = forward(layers, X[idx])
                grads = backward(layers, activations, index[y[idx]])
                for (sw, sb), (dw, db) in zip(sums, grads):
                    for j in range(len(db)):
                        sb[j] += db[j]
                        for k, g in enumerate(dw[j]):
                            sw[j][k] += g
            for (w, b), (sw, sb), (vw, vb) in zip(layers, sums, velocity):
                for j in range(len(b)):
                    vb[j] = momentum * vb[j] - rate * sb[j] / len(batch)
                    b[j] += vb[j]
                    for k in range(len(w[j])):
                        vw[j][k] = momentum * vw[j][k] - rate * sw[j][k] / len(batch)
                        w[j][k] += vw[j][k]
    return layers, classes


def predict(model, X):
    layers, classes = model
    result = []
    for row in X:
        activations, _ = forward(layers, row)
        probabilities = activations[-1]
        result.append(classes[max(range(len(classes)), key=probabilities.__getitem__)])
    return result
