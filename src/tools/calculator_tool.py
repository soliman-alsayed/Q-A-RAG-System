import ast
import operator

from langchain_core.tools import tool

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    """
    Recursively evaluates a parsed arithmetic expression, allowing only
    numbers and the basic operators listed above. This avoids using
    Python's built-in eval(), which could execute arbitrary code if the
    model ever passed something unexpected.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))

    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@tool
def calculate(expression: str) -> str:
    """
    Evaluates a basic arithmetic expression and returns the numeric result.
    Use this tool for any question that requires a calculation (addition,
    subtraction, multiplication, division, or exponentiation), such as
    computing a total, a percentage, or a numeric comparison. Do not use
    this tool for retrieving information from the course material.

    Args:
        expression: A basic arithmetic expression, e.g. "12 * (4 + 3)".

    Returns:
        The numeric result as a string, or an error message if the
        expression could not be evaluated.
    """
    try:
        parsed = ast.parse(expression, mode="eval").body
        result = _safe_eval(parsed)
        return str(result)
    except Exception as e:
        return f"Could not evaluate expression '{expression}': {e}"