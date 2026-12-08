from neural_network import NeuralNetwork, linear, sigmoid, train_binary

if __name__ == "__main__":
    X = [[0,0], [0,1], [1,0], [1,1]]
    w, b = train_binary(X, [0,0,0,1])
    print("Logistic AND:", [int(sigmoid(linear(x,w,b))>=.5) for x in X])
    model = NeuralNetwork([2,4,2], lr=1, seed=1).fit(X, [0,1,1,0], epochs=10000)
    print("MLP XOR:", model.predict(X))
