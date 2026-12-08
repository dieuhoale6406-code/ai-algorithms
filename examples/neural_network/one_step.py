import numpy as np

from neural_network import NeuralNetwork, cross_entropy

if __name__ == "__main__":
    model = NeuralNetwork([2, 2, 2], lr=.1, seed=1)
    X, Y = [[1., 2.]], np.array([[0., 1.]])
    p = model.forward(X)
    print("Activations:", model.A)
    print("Loss before:", cross_entropy(Y, p))
    old_W, old_b = [w.copy() for w in model.W], [b.copy() for b in model.b]
    model.backward(Y)
    for w, b, new_w, new_b in zip(old_W, old_b, model.W, model.b):
        print("dW:", (w-new_w)/model.lr, "db:", (b-new_b)/model.lr)
    print("Loss after:", cross_entropy(Y, model.forward(X)))
