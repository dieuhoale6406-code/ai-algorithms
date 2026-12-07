"""In toàn bộ số của một bước backprop để đối chiếu bài tính tay."""

from neural_network.algorithms.mlp import backward, cross_entropy, forward

if __name__ == "__main__":
    layers = [([[0.2, -0.1]], [0.0]), ([[0.3], [-0.4]], [0.0, 0.0])]
    x, target, rate = [1.0, 2.0], 1, 0.1
    activations, logits = forward(layers, x)
    print("Các lớp:", activations, "loss:", cross_entropy(logits, target))
    for (w, b), (dw, db) in zip(layers, backward(layers, activations, target)):
        print("dW:", dw, "db:", db)
        for j in range(len(b)):
            b[j] -= rate * db[j]
            for k in range(len(w[j])):
                w[j][k] -= rate * dw[j][k]
    print("Loss mới:", cross_entropy(forward(layers, x)[1], target))
