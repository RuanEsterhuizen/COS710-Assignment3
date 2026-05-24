import re
import random


class Mapper:
    def __init__(self, max_wraps: int, max_expansions: int):
        self.grammar = self.load_bnf()
        self.max_wraps = max_wraps
        self.max_expansions = max_expansions
        self.nt_pattern = re.compile(r"<[^<>]+>")

    def load_bnf(self):
        grammar = {}
        with open("grammar.bnf", "r") as f:
            for line in f:
                line = line.strip()
                if not line or "::=" not in line:
                    continue
                lhs, rhs = line.split("::=", 1)
                lhs = lhs.strip()
                productions = [p.strip() for p in rhs.split("|")]
                grammar[lhs] = productions
        return grammar

    def map_codons(self, genome: list[int], constants: list[float] | None = None) -> str:
        expr  = "<expr>"
        index = 0
        wraps = 0

        for _ in range(self.max_expansions):
            non_terms = self.nt_pattern.findall(expr)
            if not non_terms:
                break

            nt          = non_terms[0]
            productions = self.grammar.get(nt)
            if not productions:
                raise ValueError(f"Unknown non-terminal: {nt}")

            choice = genome[index] % len(productions)
            chosen = productions[choice]
            expr   = expr.replace(nt, chosen, 1)

            index += 1
            if index >= len(genome):
                index  = 0
                wraps += 1
                if wraps > self.max_wraps:
                    break

        if constants is not None:
            for i, val in enumerate(constants):
                expr = expr.replace(f"C[{i}]", f"{val:.6g}")

        return expr

    def valid_expression(self, expr: str) -> bool:
        if self.nt_pattern.search(expr):
            return False
        if re.search(r'C\[\d+\]', expr):
            return False
        try:
            safe = re.sub(r'x\[\d+\]', '1.0', expr)
            compile(safe, "<string>", "eval")
            return True
        except Exception:
            return False

    def generate_genome(self, target_ops, method, codon_length=100, codon_size=256):
        EXPR_RECURSIVE = ["(<expr><op><expr>)", "<func>"]
        EXPR_TERMINAL  = ["<var>", "<const>"]

        expression = "<expr>"
        choices    = []
        ops_used   = 0

        for _ in range(self.max_expansions):
            non_terms = self.nt_pattern.findall(expression)
            if not non_terms:
                break

            nt          = non_terms[0]
            productions = self.grammar.get(nt)
            if not productions:
                raise ValueError(f"Unknown non-terminal: {nt}")

            if nt == "<expr>":
                remaining_slots = expression.count("<expr>") - 1
                budget_left     = target_ops - ops_used
                must_terminate  = budget_left <= 0 or budget_left <= remaining_slots

                if must_terminate:
                    chosen = random.choice(EXPR_TERMINAL)
                elif method == "full":
                    chosen = random.choice(EXPR_RECURSIVE)
                else:
                    p_rec  = budget_left / (budget_left + 1)
                    chosen = random.choice(EXPR_RECURSIVE if random.random() < p_rec
                                           else EXPR_TERMINAL)

                if chosen in EXPR_RECURSIVE:
                    ops_used += 1
            else:
                chosen = random.choice(productions)

            k = productions.index(chosen)
            choices.append((k, len(productions)))
            expression = expression.replace(nt, chosen, 1)

        codons = []
        for k, n in choices:
            max_multiple = (codon_size - 1 - k) // n
            offset = random.randint(0, max_multiple) * n
            codons.append(k + offset)

        while len(codons) < codon_length:
            codons.append(random.randint(0, codon_size - 1))

        return codons[:codon_length]
