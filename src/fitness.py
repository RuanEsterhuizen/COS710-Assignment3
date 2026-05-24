import numpy as np


_EVAL_NS = {
    "div": lambda a, b: np.where(b == 0, 1.0, a / np.where(b == 0, 1.0, b)),
    "abs": np.abs,
    "neg": np.negative,
    "__builtins__": {},
}


class Fitness:

    def compile_expression(self, expr: str):
        return eval(f"lambda x: {expr}", _EVAL_NS)

    def evaluate_fitness(self, expr: str, X: np.ndarray, y: np.ndarray) -> float:
        try:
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

            return float(mse)

        except Exception:
            return float("inf")