"""Đạo hàm ký hiệu tùy chọn bằng SymPy. Ví dụ: python -m neural_network.calculus.symbolic "sin(x)**2" x"""

import argparse
import ast
import operator


def differentiate(formula, variables):
    """Tính công thức đạo hàm riêng của biểu thức theo từng biến.

    formula có thể chứa phép toán số học và các hàm toán được hỗ trợ.
    Chấp nhận cả dấu mũ ^ và ** rồi phân tích thành cây cú pháp.
    Chuyển cây sang biểu thức SymPy và lấy đạo hàm theo từng tên biến.
    Trả từ điển ghép tên biến với biểu thức đạo hàm đã phân tích nhân tử.
    """
    import sympy as sp

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    functions = {
        name: getattr(sp, name)
        for name in ("exp", "log", "sin", "cos", "tan", "sqrt", "tanh")
    }

    def convert(node):
        """Dịch một nút của cây cú pháp thành biểu thức SymPy.

        Nút số và nút tên cho hằng số hoặc ký hiệu biến thực.
        Với phép toán, dịch các toán hạng con rồi áp dụng toán tử tương ứng.
        Lời gọi hàm phải có tên được hỗ trợ và đúng một đối số vị trí.
        Trả biểu thức đã dựng hoặc báo ValueError khi gặp cú pháp ngoài phạm vi.
        """
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name):
            return sp.pi if node.id == "pi" else sp.Symbol(node.id, real=True)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = convert(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](convert(node.left), convert(node.right))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and len(node.args) == 1
            and not node.keywords
        ):
            return functions[node.func.id](convert(node.args[0]))
        raise ValueError("Dùng biến, số, + - * / ** và hàm toán một đối số")

    expression = convert(ast.parse(formula.replace("^", "**"), mode="eval").body)
    return {
        name: sp.factor(sp.diff(expression, sp.Symbol(name, real=True)))
        for name in variables
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formula")
    parser.add_argument("variables", nargs="+")
    args = parser.parse_args()
    try:
        for name, result in differentiate(args.formula, args.variables).items():
            print(f"d/d{name} =", result)
    except ImportError:
        parser.exit(1, "Cài tùy chọn bằng: python -m pip install sympy\n")
