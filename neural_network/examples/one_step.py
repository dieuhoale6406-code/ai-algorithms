"""In toàn bộ số của một bước backprop để đối chiếu bài tính tay."""

import numpy as np

from neural_network.algorithms.mlp import backward, cross_entropy, forward

if __name__ == "__main__":
    layers = [
        (np.array([[0.2, -0.1]]), np.zeros(1)),
        (np.array([[0.3], [-0.4]]), np.zeros(2)),
    ]
    x, target, rate = [1.0, 2.0], 1, 0.1
    activations, logits = forward(layers, x)
    print("Các lớp:", activations, "loss:", cross_entropy(logits, target))
    for (w, b), (dw, db) in zip(layers, backward(layers, activations, target)):
        print("dW:", dw, "db:", db)
        w -= rate * dw
        b -= rate * db
    print("Loss mới:", cross_entropy(forward(layers, x)[1], target))
