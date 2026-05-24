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

    def map_codons(self, genome: list[int]) -> str:
        expr = "<expr>"
        index = 0
        wraps = 0

        for _ in range(self.max_expansions):

            non_terms = self.nt_pattern.findall(expr)
            if not non_terms:
                break

            nt = non_terms[0]
            productions = self.grammar.get(nt)
            if not productions:
                raise ValueError(f"Unknown non-terminal: {nt}")

            choice = genome[index] % len(productions)

            chosen = productions[choice]

            # IMPORTANT FIX: replace ONLY FIRST occurrence safely
            expr = expr.replace(nt, chosen, 1)

            index += 1
            if index >= len(genome):
                index = 0
                wraps += 1
                if wraps > self.max_wraps:
                    break

        return expr

    def valid_expression(self, expr: str) -> bool:
        try:
            safe = re.sub(r'x\[\d+\]', '1.0', expr)
            compile(safe, "<string>", "eval")
            return True
        except Exception:
            return False

    def generate_genome(self, depth, method, codon_length=100, codon_size=256):

        NON_TERMINAL_PATTERN = re.compile(r"<[^<>]+>")

        expression = "<expr>"
        choices = []

        for _ in range(self.max_expansions):

            non_terminals = NON_TERMINAL_PATTERN.findall(expression)
            if not non_terminals:
                break

            nt = non_terminals[0]
            productions = self.grammar[nt]

            n = len(productions)

            terminal_only = [p for p in productions if not NON_TERMINAL_PATTERN.search(p)]
            must_terminate = depth <= 0 and len(terminal_only) > 0

            if must_terminate:
                chosen = random.choice(terminal_only)

            elif method == "full":
                recursive = [p for p in productions if NON_TERMINAL_PATTERN.search(p)]
                chosen = random.choice(recursive if recursive else productions)

            else:
                chosen = random.choice(productions)

            k = productions.index(chosen)
            choices.append((k, n))

            expression = expression.replace(nt, chosen, 1)
            depth -= 1

        codons = []
        for k, n in choices:
            max_multiple = (codon_size - 1 - k) // n
            offset = random.randint(0, max_multiple) * n
            codons.append(k + offset)

        while len(codons) < codon_length:
            codons.append(random.randint(0, codon_size - 1))

        return codons
