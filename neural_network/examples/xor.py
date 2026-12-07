from neural_network.algorithms.logistic import linear, sigmoid, train_binary
from neural_network.algorithms.mlp import fit, predict
from neural_network.algorithms.perceptron import train

if __name__ == "__main__":
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y_and = [0, 0, 0, 1]
    for adaline in (False, True):
        w, b = train(X, [2 * y - 1 for y in y_and], adaline=adaline)
        print("ADALINE" if adaline else "PLA", [int(linear(x, w, b) >= 0) for x in X])
    w, b = train_binary(X, y_and, epochs=600)
    print("Logistic AND:", [round(sigmoid(linear(x, w, b))) for x in X])
    xor = [0, 1, 1, 0]
    net = fit(X, xor, hidden=(4,), epochs=500, seed=1)
    print("MLP XOR:", predict(net, X))
