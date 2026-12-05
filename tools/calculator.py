import ast
import operator
import re
from typing import Any, Callable, Dict, List

_BINARY_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def pct_change(old_val: float, new_val: float) -> float:
    """Percentage change from old_val to new_val."""
    if old_val == 0:
        raise ValueError("Cannot compute percentage change when base value is 0.")
    return ((new_val - old_val) / abs(old_val)) * 100.0


def margin(part: float, total: float) -> float:
    """Margin percentage: (part / total) * 100."""
    if total == 0:
        raise ValueError("Cannot compute margin when total is 0.")
    return (part / total) * 100.0


_ALLOWED_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pct_change": pct_change,
    "margin": margin,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent out of safe bounds.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCS:
            raise ValueError(f"Function '{func_name}' is not allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in calculator expressions.")
        args = [_eval_node(arg) for arg in node.args]
        return float(_ALLOWED_FUNCS[func_name](*args))
    raise ValueError(f"Unsupported syntax in expression: {ast.dump(node)}")


def safe_calculate(expression: str) -> float:
    """Safely evaluate a financial arithmetic expression using Python AST (no eval)."""
    raw = expression.strip()
    try:
        tree = ast.parse(raw, mode="eval")
        return round(_eval_node(tree), 4)
    except Exception as first_exc:
        cleaned = re.sub(r"(?<=\d),(?=(?:\d{2},)*\d{3}(?!\d))", "", raw)
        if cleaned == raw:
            raise first_exc
        try:
            tree = ast.parse(cleaned, mode="eval")
            return round(_eval_node(tree), 4)
        except Exception:
            raise first_exc


def run_calculations(requests: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Evaluate a list of {'label': ..., 'expression': ...} requests.
    Returns results with either 'value' or 'error'.
    """
    outputs: List[Dict[str, Any]] = []
    for req in requests:
        label = req.get("label", "Calculation")
        expr = req.get("expression", "")
        try:
            val = safe_calculate(expr)
            outputs.append({"label": label, "expression": expr, "value": val})
        except Exception as exc:
            outputs.append({"label": label, "expression": expr, "error": str(exc)})
    return outputs
