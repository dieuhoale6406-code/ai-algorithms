import numpy as np

from neural_network import NeuralNetwork

if __name__ == "__main__":
    X = np.array([[0,0], [0,1], [1,0], [1,1]])
    Y_and = np.eye(2)[[0,0,0,1]]
    Y_xor = np.eye(2)[[0,1,1,0]]
    and_model = NeuralNetwork([2,2], lr=1).fit(X, Y_and, epochs=1000)
    xor_model = NeuralNetwork([2,4,2], lr=1, seed=1).fit(X, Y_xor, epochs=10000)
    print("AND without hidden layer:", and_model.predict(X))
    print("XOR with hidden layer:", xor_model.predict(X))
