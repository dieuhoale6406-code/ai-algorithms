import unittest
from importlib.util import find_spec

from neural_network.calculus.symbolic import differentiate


@unittest.skipUnless(find_spec("sympy"), "SymPy là phần cài thêm")
class SymbolicTests(unittest.TestCase):
    def test_two_variables(self):
        import sympy as sp

        x, y = sp.symbols("x y", real=True)
        grads = differentiate("x^2*y + sin(y)", ["x", "y"])
        self.assertEqual(sp.simplify(grads["x"] - 2 * x * y), 0)
        self.assertEqual(sp.simplify(grads["y"] - x**2 - sp.cos(y)), 0)

    def test_exam(self):
        import sympy as sp

        x = sp.Symbol("x", real=True)
        expected = (
            2 * (sp.exp(2 * x) - 4 * sp.exp(-x)) * (2 * sp.exp(2 * x) + 4 * sp.exp(-x))
        )
        result = differentiate("(exp(2*x)-4*exp(-x))**2", ["x"])
        self.assertEqual(sp.simplify(result["x"] - expected), 0)
