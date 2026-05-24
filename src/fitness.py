import numpy as np
import re

_EVAL_NS = {
    "div": lambda a, b: np.where(b == 0, 1.0, a / np.where(b == 0, 1.0, b)),
    "abs": np.abs,
    "neg": np.negative,
    "__builtins__": {},
}

_NT_PATTERN = re.compile(r"<[^<>]+>")


class Fitness:

    def compile_expression(self, expr: str):
        return eval(f"lambda x: {expr}", _EVAL_NS)

    def evaluate_fitness(self, expr: str, X: np.ndarray, y: np.ndarray) -> float:
        try:
            if _NT_PATTERN.search(expr):
                return float("inf")

            fn   = self.compile_expression(expr)
            pred = np.asarray(fn(X.T), dtype=float)

            if pred.shape != y.shape:
                return float("inf")
            if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
                return float("inf")

            mse = float(np.mean((pred - y) ** 2))
            return float("inf") if np.isnan(mse) or np.isinf(mse) else mse

        except Exception:
            return float("inf")
