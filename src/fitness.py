import re
import numpy as np

class Fitness:
    def div(self, a: float, b: float) -> float:
        return 1.0 if b == 0 else a / b

    def evaluate_expression(self, expr: str, x: list[float]) -> float:
        # uses the eval() method to parse and evaluate, with a the div function from the grammar implemented as protected division

        expression = expr 
        
        for i in range(10):
            expression = expression.replace(f"x[{i}]", str(x[i]))

        expression = re.sub(r'(\S+)\s*div\s*(\S+)', r'div(\1,\2)', expression)

        return eval(expression, {"div": self.div, "__builtins__": {}}) 
    
    def evaluate_fitness(self, expr: str, X: np.ndarray, y: np.ndarray) -> float:
        predictions = np.array([self.evaluate_expression(expr, row) for row in X])
        return np.mean((predictions - y) ** 2)