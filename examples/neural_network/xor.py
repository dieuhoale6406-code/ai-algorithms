from neural_network import NeuralNetwork, linear, perceptron, sigmoid, train_binary

if __name__ == "__main__":
    X = [[0,0], [0,1], [1,0], [1,1]]
    for adaline in (False, True):
        w, b = perceptron(X, [-1,-1,-1,1], adaline=adaline)
        print("ADALINE" if adaline else "Perceptron", [int(linear(x,w,b)>=0) for x in X])
    w, b = train_binary(X, [0,0,0,1])
    print("Logistic AND:", [int(sigmoid(linear(x,w,b))>=.5) for x in X])
    model = NeuralNetwork([2,4,2], lr=1, seed=1).fit(X, [0,1,1,0], epochs=10000)
    print("MLP XOR:", model.predict(X))
