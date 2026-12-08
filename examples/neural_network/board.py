from neural_network import sigmoid

if __name__ == "__main__":
    x, y, w, b, lr = 2, 1, 0, 0, .1
    o = sigmoid(w*x + b)
    delta = 2*(o-y)*o*(1-o)
    print("Output:", o, "Loss:", (o-y)**2)
    print("Gradient [w,b]:", [delta*x, delta])
    w -= lr * delta * x
    b -= lr * delta
    print("New [w,b]:", [w, b])
