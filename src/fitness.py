import numpy as np
import re

_EVAL_NS = {
    "div": lambda a, b: np.where(b == 0, 1.0, a / np.where(b == 0, 1.0, b)),
    "abs": np.abs,
    "neg": np.negative,
    "__builtins__": {},
}

_NT_PATTERN = re.compile(r"<[^<>]+>")


def _expression_complexity(expr: str) -> int:
    ops = len(re.findall(r'[\+\-\*]', expr))
    fns = len(re.findall(r'(?:abs|neg|div)\(', expr))
    return ops + fns


class Fitness:

    def compile_expression(self, expr: str):
        return eval(f"lambda x: {expr}", _EVAL_NS)

    def evaluate_fitness(
        self,
        expr: str,
        X: np.ndarray,
        y: np.ndarray,
        parsimony_coefficient: float = 0.000001,
    ) -> float:
        try:
            # reject incomplete expressions
            if _NT_PATTERN.search(expr):
                return float("inf")

            fn = self.compile_expression(expr)

            pred = fn(X.T)
            pred = np.asarray(pred, dtype=float)

            if pred.shape != y.shape:
                return float("inf")

            if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
                return float("inf")

            mse = np.mean((pred - y) ** 2)

            if np.isnan(mse) or np.isinf(mse):
                return float("inf")

            complexity = _expression_complexity(expr)
            return float(mse) + parsimony_coefficient * complexity

        except Exception:
            return float("inf")
