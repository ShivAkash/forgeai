"""Restricted arithmetic evaluator; never executes Python code."""

from __future__ import annotations

import ast
import math
import operator

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalculatorError(ValueError):
    """Raised when an expression is unsafe or cannot be evaluated."""


def calculate(expression: str) -> int | float:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree.body, depth=0)
    except (SyntaxError, ArithmeticError, OverflowError, ValueError) as exc:
        raise CalculatorError(f"Invalid arithmetic expression: {exc}") from exc
    if not math.isfinite(float(result)) or abs(result) > 1e100:
        raise CalculatorError("Calculation result is outside the supported range")
    return int(result) if isinstance(result, float) and result.is_integer() else result


def _evaluate(node: ast.AST, *, depth: int) -> int | float:
    if depth > 20:
        raise CalculatorError("Expression is too deeply nested")
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        if abs(node.value) > 1e100:
            raise CalculatorError("Numeric literal is outside the supported range")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left, depth=depth + 1)
        right = _evaluate(node.right, depth=depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalculatorError("Exponent magnitude must not exceed 100")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
        if type(value) not in {int, float}:
            raise CalculatorError("Complex results are not supported")
        if abs(value) > 1e100:
            raise CalculatorError("Intermediate result is outside the supported range")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, depth=depth + 1))
    raise CalculatorError(f"Unsupported expression element: {type(node).__name__}")
