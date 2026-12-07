import unittest
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

from data_tools import fit_scaler, read_xy, transform
from inspect_data import inspect
from neural_network.algorithms.logistic import (
    binary_loss,
    neuron_step,
    one_vs_rest,
    predict_ovr,
    sigmoid,
)
from neural_network.algorithms.mlp import (
    backward,
    cross_entropy,
    fit,
    forward,
    initialize,
    predict,
)
from neural_network.calculus.derivatives import derivative, gradient
from neural_network.calculus.examples.exam import df, f
from neural_network.calculus.gradient_descent import minimize_1d


class LearningTests(unittest.TestCase):
    def test_board(self):
        grad = gradient(lambda p: (sigmoid(2 * p[0] + p[1]) - 1) ** 2, [0, 0])
        self.assertAlmostEqual(grad[0], -0.5)
        self.assertAlmostEqual(grad[1], -0.25)
        self.assertEqual(neuron_step([2], 1, [0], 0, 0.1), ([0.05], 0.025))
        self.assertEqual(neuron_step([2], 1, [0], 0, 0.1, "bce"), ([0.1], 0.05))
        self.assertEqual(binary_loss(-1000, 1), 1000)

    def test_backprop_all_weights_and_biases(self):
        layers = initialize([2, 3, 2], seed=3)
        x, target = [0.3, -0.6], 1

        def loss():
            return cross_entropy(forward(layers, x)[1], target)

        grads = backward(layers, forward(layers, x)[0], target)
        for (w, b), (dw, db) in zip(layers, grads):
            for vec, analytic in [*zip(w, dw), (b, db)]:
                for j, g in enumerate(analytic):
                    original = vec[j]
                    vec[j] = original + 1e-5
                    plus = loss()
                    vec[j] = original - 1e-5
                    minus = loss()
                    vec[j] = original
                    self.assertAlmostEqual((plus - minus) / 2e-5, g, places=7)

    def test_classifiers(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        model = fit(X, [0, 1, 1, 0], hidden=(4,), epochs=500, seed=1)
        self.assertEqual(predict(model, X), [0, 1, 1, 0])
        X = [[0, 0], [5, 5], [-5, 5]]
        labels = ["a", "b", "c"]
        ovr = one_vs_rest(X, labels)
        self.assertEqual([predict_ovr(x, ovr) for x in X], labels)
        model = fit(X, labels, hidden=(), batch_size=3, momentum=0.5)
        self.assertEqual(predict(model, X), labels)

    def test_descent(self):
        self.assertAlmostEqual(derivative(f, 0), df(0))
        self.assertAlmostEqual(minimize_1d(df, 0, rate=0.005), log(4) / 3)

    def test_data(self):
        self.assertEqual(inspect([["", "1"], ["abc", "2"]])[0], ({"chữ": 1}, 1, 1))
        self.assertEqual(transform([[4, 2]], fit_scaler([[1, 2], [3, 2]])), [[2, 0]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.txt"
            path.write_text("X=[(1,2),\n(3,4)]\nY=['a','b']")
            self.assertEqual(read_xy(path), ([[1, 2], [3, 4]], ["a", "b"]))
