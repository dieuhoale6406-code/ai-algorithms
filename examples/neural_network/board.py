from neural_network import gradient, neuron_step, sigmoid, sigmoid_deriv

if __name__ == "__main__":
    x, y, w, b, lr = 2, 1, 0, 0, .1
    o = sigmoid(w*x+b)
    delta = 2*(o-y)*sigmoid_deriv(o)
    print("Output:", o, "Loss:", (o-y)**2)
    print("Gradient [w,b]:", [delta*x, delta])
    print("Finite difference:", gradient(lambda p: (sigmoid(p[0]*x+p[1])-y)**2, [w,b]))
    print("New [w,b]:", neuron_step([x], y, [w], b, lr))
